import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange
from torchvision.transforms.functional import rgb_to_grayscale

from timm.models.layers import trunc_normal_
import math


def gauss_kernel(channels=3, device=None, dtype=None):
    """Create the fixed 5x5 Gaussian kernel used by MEGANet."""
    kernel = torch.tensor(
        [
            [1.0, 4.0, 6.0, 4.0, 1.0],
            [4.0, 16.0, 24.0, 16.0, 4.0],
            [6.0, 24.0, 36.0, 24.0, 6.0],
            [4.0, 16.0, 24.0, 16.0, 4.0],
            [1.0, 4.0, 6.0, 4.0, 1.0],
        ],
        device=device,
        dtype=dtype,
    )
    kernel /= 256.0
    return kernel.repeat(channels, 1, 1, 1)


def conv_gauss(img, kernel):
    img = F.pad(img, (2, 2, 2, 2), mode="reflect")
    return F.conv2d(img, kernel, groups=img.shape[1])


def downsample(x):
    return x[:, :, ::2, ::2]


def upsample(x, channels):
    cc = torch.cat([x, torch.zeros_like(x)], dim=3)
    cc = cc.view(x.shape[0], x.shape[1], x.shape[2] * 2, x.shape[3])
    cc = cc.permute(0, 1, 3, 2)
    cc = torch.cat([cc, torch.zeros_like(cc)], dim=3)
    cc = cc.view(x.shape[0], x.shape[1], x.shape[3] * 2, x.shape[2] * 2)
    x_up = cc.permute(0, 1, 3, 2)
    kernel = gauss_kernel(channels, device=x.device, dtype=x.dtype)
    return conv_gauss(x_up, 4 * kernel)


def make_laplace(img, channels):
    kernel = gauss_kernel(channels, device=img.device, dtype=img.dtype)
    filtered = conv_gauss(img, kernel)
    down = downsample(filtered)
    up = upsample(down, channels)
    if up.shape[2:] != img.shape[2:]:
        up = F.interpolate(up, size=img.shape[2:])
    return img - up


def make_laplace_pyramid(img, level, channels):
    current = img
    pyramid = []
    for _ in range(level):
        kernel = gauss_kernel(channels, device=current.device, dtype=current.dtype)
        filtered = conv_gauss(current, kernel)
        down = downsample(filtered)
        up = upsample(down, channels)
        if up.shape[2:] != current.shape[2:]:
            up = F.interpolate(up, size=current.shape[2:])
        pyramid.append(current - up)
        current = down
    pyramid.append(current)
    return pyramid


class EGALite(nn.Module):
    """Add a learned edge-boundary residual to an encoder feature."""

    def __init__(self, channels, eps=1e-6):
        super().__init__()
        if channels <= 0:
            raise ValueError("EGALite channels must be positive")
        if eps <= 0:
            raise ValueError("EGALite eps must be positive")
        self.eps = eps
        # Scale the complete edge-guided residual with one learnable scalar.
        # Alpha starts at one because the fusion below is zero-initialized;
        # initializing both to zero would block gradients to both parameters.
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.fusion = nn.Conv2d(
            channels * 2,
            channels,
            kernel_size=1,
            groups=1,
            bias=True,
        )
        # Begin as an exact identity mapping. The linear fusion then learns a
        # signed correction without perturbing the baseline at initialization.
        nn.init.zeros_(self.fusion.weight)
        nn.init.zeros_(self.fusion.bias)

    def _normalize_spatial(self, x):
        x_min = x.amin(dim=(2, 3), keepdim=True)
        x_max = x.amax(dim=(2, 3), keepdim=True)
        return (x - x_min) / (x_max - x_min + self.eps)

    def forward(self, x, edge_feature, pred):
        tensors = {"x": x, "edge_feature": edge_feature, "pred": pred}
        for name, tensor in tensors.items():
            if tensor.ndim != 4:
                raise ValueError(f"EGALite expects {name} to be 4D, got {tensor.ndim}D")
        if x.shape[0] != edge_feature.shape[0] or x.shape[0] != pred.shape[0]:
            raise ValueError("EGALite inputs must have the same batch size")
        if x.shape[1] != self.fusion.out_channels:
            raise ValueError(
                f"EGALite was configured for {self.fusion.out_channels} x channels, "
                f"but received {x.shape[1]}"
            )
        if x.shape[2] < 3 or x.shape[3] < 3:
            raise ValueError(
                "EGALite requires encoder feature height and width to be at least "
                "3 for Laplacian reflection padding"
            )
        if edge_feature.shape[2] == 0 or edge_feature.shape[3] == 0:
            raise ValueError("EGALite requires a non-empty image edge feature")
        if edge_feature.shape[1] != 1:
            raise ValueError("EGALite expects a single-channel image edge feature")
        if pred.shape[1] != 1:
            raise ValueError("EGALite expects a single-channel prediction logit")
        if pred.shape[2:] != x.shape[2:]:
            raise ValueError("Prediction and encoder feature sizes must match")
        if x.device != edge_feature.device or x.device != pred.device:
            raise ValueError("EGALite inputs must be on the same device")
        if x.dtype != edge_feature.dtype or x.dtype != pred.dtype:
            raise ValueError("EGALite inputs must have the same dtype")

        # Prediction heads are already trained by deep supervision. Detaching
        # here avoids an extra feedback path through a still-uncertain gate.
        pred_prob = torch.sigmoid(pred.detach())

        edge_map = F.interpolate(
            edge_feature, size=x.shape[2:], mode="bilinear", align_corners=False
        )
        boundary_map = make_laplace(pred_prob, 1)

        edge_att = self._normalize_spatial(torch.abs(edge_map))
        boundary_att = self._normalize_spatial(torch.abs(boundary_map))

        guided = torch.cat((x * edge_att, x * boundary_att), dim=1)
        delta = self.fusion(guided)
        return x + self.alpha * delta


class DepthWiseConv2d(nn.Module):
    def __init__(self, dim_in, dim_out, kernel_size=3, padding=1, stride=1, dilation=1):
        super().__init__()

        self.conv1 = nn.Conv2d(
            dim_in,
            dim_in,
            kernel_size=kernel_size,
            padding=padding,
            stride=stride,
            dilation=dilation,
            groups=dim_in,
        )
        self.norm_layer = nn.GroupNorm(4, dim_in)
        self.conv2 = nn.Conv2d(dim_in, dim_out, kernel_size=1)

    def forward(self, x):
        return self.conv2(self.norm_layer(self.conv1(x)))


class LayerNorm(nn.Module):
    r"""From ConvNeXt (https://arxiv.org/pdf/2201.03545.pdf)"""

    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(
                x, self.normalized_shape, self.weight, self.bias, self.eps
            )
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


class group_aggregation_bridge(nn.Module):
    def __init__(self, dim_xh, dim_xl, k_size=3, d_list=[1, 2, 5, 7]):
        super().__init__()
        self.pre_project = nn.Conv2d(dim_xh, dim_xl, 1)
        group_size = dim_xl // 2
        self.g0 = nn.Sequential(
            LayerNorm(normalized_shape=group_size + 1, data_format="channels_first"),
            nn.Conv2d(
                group_size + 1,
                group_size + 1,
                kernel_size=3,
                stride=1,
                padding=(k_size + (k_size - 1) * (d_list[0] - 1)) // 2,
                dilation=d_list[0],
                groups=group_size + 1,
            ),
        )
        self.g1 = nn.Sequential(
            LayerNorm(normalized_shape=group_size + 1, data_format="channels_first"),
            nn.Conv2d(
                group_size + 1,
                group_size + 1,
                kernel_size=3,
                stride=1,
                padding=(k_size + (k_size - 1) * (d_list[1] - 1)) // 2,
                dilation=d_list[1],
                groups=group_size + 1,
            ),
        )
        self.g2 = nn.Sequential(
            LayerNorm(normalized_shape=group_size + 1, data_format="channels_first"),
            nn.Conv2d(
                group_size + 1,
                group_size + 1,
                kernel_size=3,
                stride=1,
                padding=(k_size + (k_size - 1) * (d_list[2] - 1)) // 2,
                dilation=d_list[2],
                groups=group_size + 1,
            ),
        )
        self.g3 = nn.Sequential(
            LayerNorm(normalized_shape=group_size + 1, data_format="channels_first"),
            nn.Conv2d(
                group_size + 1,
                group_size + 1,
                kernel_size=3,
                stride=1,
                padding=(k_size + (k_size - 1) * (d_list[3] - 1)) // 2,
                dilation=d_list[3],
                groups=group_size + 1,
            ),
        )
        self.tail_conv = nn.Sequential(
            LayerNorm(normalized_shape=dim_xl * 2 + 4, data_format="channels_first"),
            nn.Conv2d(dim_xl * 2 + 4, dim_xl, 1),
        )

    def forward(self, xh, xl, mask):
        xh = self.pre_project(xh)
        xh = F.interpolate(
            xh, size=[xl.size(2), xl.size(3)], mode="bilinear", align_corners=True
        )
        xh = torch.chunk(xh, 4, dim=1)
        xl = torch.chunk(xl, 4, dim=1)
        x0 = self.g0(torch.cat((xh[0], xl[0], mask), dim=1))
        x1 = self.g1(torch.cat((xh[1], xl[1], mask), dim=1))
        x2 = self.g2(torch.cat((xh[2], xl[2], mask), dim=1))
        x3 = self.g3(torch.cat((xh[3], xl[3], mask), dim=1))
        x = torch.cat((x0, x1, x2, x3), dim=1)
        x = self.tail_conv(x)
        return x


class Grouped_multi_axis_Hadamard_Product_Attention(nn.Module):
    def __init__(self, dim_in, dim_out, x=8, y=8):
        super().__init__()

        c_dim_in = dim_in // 4
        k_size = 3
        pad = (k_size - 1) // 2

        self.params_xy = nn.Parameter(
            torch.Tensor(1, c_dim_in, x, y), requires_grad=True
        )
        nn.init.ones_(self.params_xy)
        self.conv_xy = nn.Sequential(
            nn.Conv2d(
                c_dim_in, c_dim_in, kernel_size=k_size, padding=pad, groups=c_dim_in
            ),
            nn.GELU(),
            nn.Conv2d(c_dim_in, c_dim_in, 1),
        )

        self.params_zx = nn.Parameter(
            torch.Tensor(1, 1, c_dim_in, x), requires_grad=True
        )
        nn.init.ones_(self.params_zx)
        self.conv_zx = nn.Sequential(
            nn.Conv1d(
                c_dim_in, c_dim_in, kernel_size=k_size, padding=pad, groups=c_dim_in
            ),
            nn.GELU(),
            nn.Conv1d(c_dim_in, c_dim_in, 1),
        )

        self.params_zy = nn.Parameter(
            torch.Tensor(1, 1, c_dim_in, y), requires_grad=True
        )
        nn.init.ones_(self.params_zy)
        self.conv_zy = nn.Sequential(
            nn.Conv1d(
                c_dim_in, c_dim_in, kernel_size=k_size, padding=pad, groups=c_dim_in
            ),
            nn.GELU(),
            nn.Conv1d(c_dim_in, c_dim_in, 1),
        )

        self.dw = nn.Sequential(
            nn.Conv2d(c_dim_in, c_dim_in, 1),
            nn.GELU(),
            nn.Conv2d(c_dim_in, c_dim_in, kernel_size=3, padding=1, groups=c_dim_in),
        )

        self.norm1 = LayerNorm(dim_in, eps=1e-6, data_format="channels_first")
        self.norm2 = LayerNorm(dim_in, eps=1e-6, data_format="channels_first")

        self.ldw = nn.Sequential(
            nn.Conv2d(dim_in, dim_in, kernel_size=3, padding=1, groups=dim_in),
            nn.GELU(),
            nn.Conv2d(dim_in, dim_out, 1),
        )

    def forward(self, x):
        x = self.norm1(x)
        x1, x2, x3, x4 = torch.chunk(x, 4, dim=1)
        B, C, H, W = x1.size()
        # ----------xy----------#
        params_xy = self.params_xy
        x1 = x1 * self.conv_xy(
            F.interpolate(
                params_xy, size=x1.shape[2:4], mode="bilinear", align_corners=True
            )
        )
        # ----------zx----------#
        x2 = x2.permute(0, 3, 1, 2)
        params_zx = self.params_zx
        x2 = x2 * self.conv_zx(
            F.interpolate(
                params_zx, size=x2.shape[2:4], mode="bilinear", align_corners=True
            ).squeeze(0)
        ).unsqueeze(0)
        x2 = x2.permute(0, 2, 3, 1)
        # ----------zy----------#
        x3 = x3.permute(0, 2, 1, 3)
        params_zy = self.params_zy
        x3 = x3 * self.conv_zy(
            F.interpolate(
                params_zy, size=x3.shape[2:4], mode="bilinear", align_corners=True
            ).squeeze(0)
        ).unsqueeze(0)
        x3 = x3.permute(0, 2, 1, 3)
        # ----------dw----------#
        x4 = self.dw(x4)
        # ----------concat----------#
        x = torch.cat([x1, x2, x3, x4], dim=1)
        # ----------ldw----------#
        x = self.norm2(x)
        x = self.ldw(x)
        return x


class EGEUNet(nn.Module):

    _EGA_STAGE_SPECS = {
        "e1": ("ega_lite1", 0, 1),
        "e2": ("ega_lite2", 1, 2),
        "e3": ("ega_lite3", 2, 3),
        "e4": ("ega_lite4", 3, 4),
        "d3": ("ega_lite_d3", 2, 3),
    }

    def __init__(
        self,
        num_classes=1,
        input_channels=3,
        c_list=[8, 16, 24, 32, 48, 64],
        bridge=True,
        gt_ds=True,
        use_ega_lite=False,
        ega_stage=None,
    ):
        super().__init__()

        self.bridge = bridge
        self.gt_ds = gt_ds
        self.use_ega_lite = use_ega_lite
        if ega_stage is not None:
            if not isinstance(ega_stage, str):
                raise ValueError("ega_stage must be a string or None")
            ega_stage = ega_stage.lower()
            if ega_stage not in self._EGA_STAGE_SPECS:
                choices = ", ".join(self._EGA_STAGE_SPECS)
                raise ValueError(
                    f"Unsupported ega_stage '{ega_stage}'. Choose one of: {choices}"
                )
            if not use_ega_lite:
                raise ValueError("ega_stage requires use_ega_lite=True")
        # None preserves the original EGA-Lite experiment at E1 + E2. An
        # explicit stage enables exactly one gate for stage-wise ablation.
        self.ega_stage = ega_stage
        self.ega_stages = (
            ("e1", "e2")
            if use_ega_lite and ega_stage is None
            else ((ega_stage,) if use_ega_lite else ())
        )
        if use_ega_lite:
            if not bridge:
                raise ValueError("use_ega_lite=True requires bridge=True")
            if not gt_ds:
                raise ValueError(
                    "use_ega_lite=True requires gt_ds=True to provide prediction logits"
                )
            if input_channels not in (1, 3):
                raise ValueError(
                    "use_ega_lite=True requires input_channels to be 1 or 3"
                )
        self.encoder1 = nn.Sequential(
            nn.Conv2d(input_channels, c_list[0], 3, stride=1, padding=1),
        )
        self.encoder2 = nn.Sequential(
            nn.Conv2d(c_list[0], c_list[1], 3, stride=1, padding=1),
        )
        self.encoder3 = nn.Sequential(
            nn.Conv2d(c_list[1], c_list[2], 3, stride=1, padding=1),
        )
        self.encoder4 = nn.Sequential(
            Grouped_multi_axis_Hadamard_Product_Attention(c_list[2], c_list[3]),
        )
        self.encoder5 = nn.Sequential(
            Grouped_multi_axis_Hadamard_Product_Attention(c_list[3], c_list[4]),
        )
        self.encoder6 = nn.Sequential(
            Grouped_multi_axis_Hadamard_Product_Attention(c_list[4], c_list[5]),
        )

        if bridge:
            self.GAB1 = group_aggregation_bridge(c_list[1], c_list[0])
            self.GAB2 = group_aggregation_bridge(c_list[2], c_list[1])
            self.GAB3 = group_aggregation_bridge(c_list[3], c_list[2])
            self.GAB4 = group_aggregation_bridge(c_list[4], c_list[3])
            self.GAB5 = group_aggregation_bridge(c_list[5], c_list[4])
            print("group_aggregation_bridge was used")
        if gt_ds:
            self.gt_conv1 = nn.Sequential(nn.Conv2d(c_list[4], 1, 1))
            self.gt_conv2 = nn.Sequential(nn.Conv2d(c_list[3], 1, 1))
            self.gt_conv3 = nn.Sequential(nn.Conv2d(c_list[2], 1, 1))
            self.gt_conv4 = nn.Sequential(nn.Conv2d(c_list[1], 1, 1))
            self.gt_conv5 = nn.Sequential(nn.Conv2d(c_list[0], 1, 1))
            print("gt deep supervision was used")

        self.decoder1 = nn.Sequential(
            Grouped_multi_axis_Hadamard_Product_Attention(c_list[5], c_list[4]),
        )
        self.decoder2 = nn.Sequential(
            Grouped_multi_axis_Hadamard_Product_Attention(c_list[4], c_list[3]),
        )
        self.decoder3 = nn.Sequential(
            Grouped_multi_axis_Hadamard_Product_Attention(c_list[3], c_list[2]),
        )
        self.decoder4 = nn.Sequential(
            nn.Conv2d(c_list[2], c_list[1], 3, stride=1, padding=1),
        )
        self.decoder5 = nn.Sequential(
            nn.Conv2d(c_list[1], c_list[0], 3, stride=1, padding=1),
        )
        self.ebn1 = nn.GroupNorm(4, c_list[0])
        self.ebn2 = nn.GroupNorm(4, c_list[1])
        self.ebn3 = nn.GroupNorm(4, c_list[2])
        self.ebn4 = nn.GroupNorm(4, c_list[3])
        self.ebn5 = nn.GroupNorm(4, c_list[4])
        self.dbn1 = nn.GroupNorm(4, c_list[4])
        self.dbn2 = nn.GroupNorm(4, c_list[3])
        self.dbn3 = nn.GroupNorm(4, c_list[2])
        self.dbn4 = nn.GroupNorm(4, c_list[1])
        self.dbn5 = nn.GroupNorm(4, c_list[0])

        self.final = nn.Conv2d(c_list[0], num_classes, kernel_size=1)

        self.apply(self._init_weights)

        # Build EGA-Lite only after initializing the original architecture so
        # common weights stay identical to the baseline for a fixed seed.
        for stage in self.ega_stages:
            module_name, channel_index, _ = self._EGA_STAGE_SPECS[stage]
            setattr(self, module_name, EGALite(c_list[channel_index]))
        self.ega_pyramid_level = max(
            (self._EGA_STAGE_SPECS[stage][2] + 1 for stage in self.ega_stages),
            default=0,
        )

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Conv1d):
            n = m.kernel_size[0] * m.out_channels
            m.weight.data.normal_(0, math.sqrt(2.0 / n))
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def _validate_ega_lite_input(self, x):
        if x.ndim != 4:
            raise ValueError(f"EGEUNet expects a 4D input tensor, got {x.ndim}D")
        expected_channels = self.encoder1[0].in_channels
        if x.shape[1] != expected_channels:
            raise ValueError(
                f"EGEUNet was configured for {expected_channels} input channels, "
                f"but received {x.shape[1]}"
            )
        height, width = x.shape[2:]
        if height < 64 or width < 64 or height % 32 != 0 or width % 32 != 0:
            raise ValueError(
                "use_ega_lite=True requires input height and width to be "
                f"multiples of 32 and at least 64, got {height}x{width}"
            )

    def forward(self, x):
        if self.use_ega_lite:
            self._validate_ega_lite_input(x)
            grayscale_img = rgb_to_grayscale(x)
            # Build only as deep as the selected stage requires. The extra
            # level ensures the selected index is a Laplacian band rather than
            # the final low-pass image returned by make_laplace_pyramid.
            edge_pyramid = make_laplace_pyramid(
                grayscale_img, self.ega_pyramid_level, 1
            )

        out = F.gelu(F.max_pool2d(self.ebn1(self.encoder1(x)), 2, 2))
        t1 = out  # b, c0, H/2, W/2

        out = F.gelu(F.max_pool2d(self.ebn2(self.encoder2(out)), 2, 2))
        t2 = out  # b, c1, H/4, W/4

        out = F.gelu(F.max_pool2d(self.ebn3(self.encoder3(out)), 2, 2))
        t3 = out  # b, c2, H/8, W/8

        out = F.gelu(F.max_pool2d(self.ebn4(self.encoder4(out)), 2, 2))
        t4 = out  # b, c3, H/16, W/16

        out = F.gelu(F.max_pool2d(self.ebn5(self.encoder5(out)), 2, 2))
        t5 = out  # b, c4, H/32, W/32

        out = F.gelu(self.encoder6(out))  # b, c5, H/32, W/32
        t6 = out

        out5 = F.gelu(self.dbn1(self.decoder1(out)))  # b, c4, H/32, W/32
        if self.gt_ds:
            gt_pre5 = self.gt_conv1(out5)
            t5 = self.GAB5(t6, t5, gt_pre5)
            gt_pre5 = F.interpolate(
                gt_pre5, scale_factor=32, mode="bilinear", align_corners=True
            )
        else:
            t5 = self.GAB5(t6, t5)
        out5 = torch.add(out5, t5)  # b, c4, H/32, W/32

        out4 = F.gelu(
            F.interpolate(
                self.dbn2(self.decoder2(out5)),
                scale_factor=(2, 2),
                mode="bilinear",
                align_corners=True,
            )
        )  # b, c3, H/16, W/16
        if self.gt_ds:
            gt_pre4 = self.gt_conv2(out4)
            if "e4" in self.ega_stages:
                t4 = self.ega_lite4(t4, edge_pyramid[4], gt_pre4)
            t4 = self.GAB4(t5, t4, gt_pre4)
            gt_pre4 = F.interpolate(
                gt_pre4, scale_factor=16, mode="bilinear", align_corners=True
            )
        else:
            t4 = self.GAB4(t5, t4)
        out4 = torch.add(out4, t4)  # b, c3, H/16, W/16

        out3 = F.gelu(
            F.interpolate(
                self.dbn3(self.decoder3(out4)),
                scale_factor=(2, 2),
                mode="bilinear",
                align_corners=True,
            )
        )  # b, c2, H/8, W/8
        if self.gt_ds:
            gt_pre3 = self.gt_conv3(out3)
            if "d3" in self.ega_stages:
                out3 = self.ega_lite_d3(out3, edge_pyramid[3], gt_pre3)
            if "e3" in self.ega_stages:
                t3 = self.ega_lite3(t3, edge_pyramid[3], gt_pre3)
            t3 = self.GAB3(t4, t3, gt_pre3)
            gt_pre3 = F.interpolate(
                gt_pre3, scale_factor=8, mode="bilinear", align_corners=True
            )
        else:
            t3 = self.GAB3(t4, t3)
        out3 = torch.add(out3, t3)  # b, c2, H/8, W/8

        out2 = F.gelu(
            F.interpolate(
                self.dbn4(self.decoder4(out3)),
                scale_factor=(2, 2),
                mode="bilinear",
                align_corners=True,
            )
        )  # b, c1, H/4, W/4
        if self.gt_ds:
            gt_pre2 = self.gt_conv4(out2)
            if "e2" in self.ega_stages:
                t2 = self.ega_lite2(t2, edge_pyramid[2], gt_pre2)
            t2 = self.GAB2(t3, t2, gt_pre2)
            gt_pre2 = F.interpolate(
                gt_pre2, scale_factor=4, mode="bilinear", align_corners=True
            )
        else:
            t2 = self.GAB2(t3, t2)
        out2 = torch.add(out2, t2)  # b, c1, H/4, W/4

        out1 = F.gelu(
            F.interpolate(
                self.dbn5(self.decoder5(out2)),
                scale_factor=(2, 2),
                mode="bilinear",
                align_corners=True,
            )
        )  # b, c0, H/2, W/2
        if self.gt_ds:
            gt_pre1 = self.gt_conv5(out1)
            if "e1" in self.ega_stages:
                t1 = self.ega_lite1(t1, edge_pyramid[1], gt_pre1)
            t1 = self.GAB1(t2, t1, gt_pre1)
            gt_pre1 = F.interpolate(
                gt_pre1, scale_factor=2, mode="bilinear", align_corners=True
            )
        else:
            t1 = self.GAB1(t2, t1)
        out1 = torch.add(out1, t1)  # b, c0, H/2, W/2

        out0 = F.interpolate(
            self.final(out1), scale_factor=(2, 2), mode="bilinear", align_corners=True
        )  # b, num_class, H, W

        if self.gt_ds:
            return (
                torch.sigmoid(gt_pre5),
                torch.sigmoid(gt_pre4),
                torch.sigmoid(gt_pre3),
                torch.sigmoid(gt_pre2),
                torch.sigmoid(gt_pre1),
            ), torch.sigmoid(out0)
        else:
            return torch.sigmoid(out0)
