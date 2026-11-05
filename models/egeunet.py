import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange
from torchvision.transforms.functional import rgb_to_grayscale

from timm.layers import trunc_normal_
import math


def gauss_kernel(channels=3, device=None, dtype=None):
    """Create the fixed 5x5 Gaussian kernel used for Laplacian edges."""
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
    img = F.pad(img, (2, 2, 2, 2), mode='reflect')
    return F.conv2d(img, kernel, groups=img.shape[1])


def _laplace_upsample(x, channels):
    """Upsample by two with the Gaussian reconstruction filter."""
    doubled_width = torch.cat([x, torch.zeros_like(x)], dim=3)
    doubled_width = doubled_width.view(
        x.shape[0], x.shape[1], x.shape[2] * 2, x.shape[3]
    ).permute(0, 1, 3, 2)
    doubled_height = torch.cat(
        [doubled_width, torch.zeros_like(doubled_width)], dim=3
    )
    doubled_height = doubled_height.view(
        x.shape[0], x.shape[1], x.shape[3] * 2, x.shape[2] * 2
    ).permute(0, 1, 3, 2)
    return conv_gauss(
        doubled_height, 4 * gauss_kernel(channels, x.device, x.dtype)
    )


def make_laplace(img, channels):
    """Extract the high-frequency Laplacian band of an image tensor."""
    filtered = conv_gauss(img, gauss_kernel(channels, img.device, img.dtype))
    down = filtered[:, :, ::2, ::2]
    up = _laplace_upsample(down, channels)
    if up.shape[2:] != img.shape[2:]:
        up = F.interpolate(up, size=img.shape[2:])
    return img - up


def make_laplace_pyramid(img, level, channels):
    """Build the per-scale Laplacian bands used by EGA v2.

    Unlike ``make_base_laplace_pyramid`` (the EGA v4 formulation), each
    level here is the Laplacian residual of the progressively low-pass image.
    """
    if level < 0:
        raise ValueError('level must be non-negative')
    current = img
    pyramid = []
    for _ in range(level):
        filtered = conv_gauss(
            current, gauss_kernel(channels, current.device, current.dtype)
        )
        down = filtered[:, :, ::2, ::2]
        up = _laplace_upsample(down, channels)
        if up.shape[2:] != current.shape[2:]:
            up = F.interpolate(up, size=current.shape[2:])
        pyramid.append(current - up)
        current = down
    pyramid.append(current)
    return pyramid


def make_base_laplace_pyramid(img, level, channels):
    """Downsample one input-image edge band for every EGA v4 scale."""
    if level < 0:
        raise ValueError('level must be non-negative')
    current = make_laplace(img, channels)
    pyramid = [current]
    for _ in range(level):
        current = F.avg_pool2d(current, kernel_size=2, stride=2)
        pyramid.append(current)
    return pyramid


class EGALite(nn.Module):
    """EGA v2: learn an edge-and-boundary residual for an encoder skip."""

    def __init__(self, channels, eps=1e-6):
        super().__init__()
        if channels <= 0:
            raise ValueError('EGALite channels must be positive')
        if eps <= 0:
            raise ValueError('EGALite eps must be positive')
        self.eps = eps
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.fusion = nn.Conv2d(
            2 * channels, channels, kernel_size=1, groups=1, bias=True
        )
        # EGA v2 starts as an exact identity so its checkpoints can be
        # compared fairly with the baseline model.
        nn.init.zeros_(self.fusion.weight)
        nn.init.zeros_(self.fusion.bias)

    def _normalize_spatial(self, x):
        x_min = x.amin(dim=(2, 3), keepdim=True)
        x_max = x.amax(dim=(2, 3), keepdim=True)
        return (x - x_min) / (x_max - x_min + self.eps)

    def forward(self, x, edge_feature, pred):
        tensors = {'x': x, 'edge_feature': edge_feature, 'pred': pred}
        for name, tensor in tensors.items():
            if tensor.ndim != 4:
                raise ValueError(
                    f'EGALite expects {name} to be 4D, got {tensor.ndim}D'
                )
        if x.shape[0] != edge_feature.shape[0] or x.shape[0] != pred.shape[0]:
            raise ValueError('EGALite inputs must have the same batch size')
        if x.shape[1] != self.fusion.out_channels:
            raise ValueError(
                f'EGALite was configured for {self.fusion.out_channels} x channels, '
                f'but received {x.shape[1]}'
            )
        if x.shape[2] < 3 or x.shape[3] < 3:
            raise ValueError(
                'EGALite requires encoder feature height and width to be at least '
                '3 for Laplacian reflection padding'
            )
        if edge_feature.shape[2] == 0 or edge_feature.shape[3] == 0:
            raise ValueError('EGALite requires a non-empty image edge feature')
        if edge_feature.shape[1] != 1:
            raise ValueError('EGALite expects a single-channel image edge feature')
        if pred.shape[1] != 1:
            raise ValueError('EGALite expects a single-channel prediction logit')
        if pred.shape[2:] != x.shape[2:]:
            raise ValueError('Prediction and encoder feature sizes must match')
        if x.device != edge_feature.device or x.device != pred.device:
            raise ValueError('EGALite inputs must be on the same device')
        if x.dtype != edge_feature.dtype or x.dtype != pred.dtype:
            raise ValueError('EGALite inputs must have the same dtype')

        # The deep-supervision logits supply guidance only; EGA v2 must not
        # add a second gradient path through its prediction heads.
        pred_prob = torch.sigmoid(pred.detach())
        edge_map = F.interpolate(
            edge_feature, size=x.shape[2:], mode='bilinear', align_corners=False
        )
        boundary_map = make_laplace(pred_prob, 1)
        edge_attention = self._normalize_spatial(torch.abs(edge_map))
        boundary_attention = self._normalize_spatial(torch.abs(boundary_map))
        guided = torch.cat(
            (x * edge_attention, x * boundary_attention), dim=1
        )
        return x + self.alpha * self.fusion(guided)


class DepthWiseConv2d(nn.Module):
    def __init__(self, dim_in, dim_out, kernel_size=3, padding=1, stride=1, dilation=1):
        super().__init__()
        
        self.conv1 = nn.Conv2d(dim_in, dim_in, kernel_size=kernel_size, padding=padding, 
                      stride=stride, dilation=dilation, groups=dim_in)
        self.norm_layer = nn.GroupNorm(4, dim_in)
        self.conv2 = nn.Conv2d(dim_in, dim_out, kernel_size=1)

    def forward(self, x):
        return self.conv2(self.norm_layer(self.conv1(x)))


class LocalImportancePooling2d(nn.Module):
    """Local Importance-based Pooling (LIP) for stride-two downsampling.

    A 3x3 logit module estimates one importance value per channel and spatial
    position. Locally normalized positive weights then form a weighted average
    over each pooling window. A zero logit module gives equal weights, making
    the initial operation a uniform average over valid window positions, as
    in the LIP paper.
    """

    def __init__(
            self, channels, kernel_size=3, stride=2, padding=1,
            logit_scale=12.0):
        super().__init__()
        if channels <= 0:
            raise ValueError('LocalImportancePooling2d channels must be positive')
        if kernel_size <= 0 or stride <= 0 or padding < 0:
            raise ValueError(
                'LocalImportancePooling2d requires positive kernel/stride '
                'and non-negative padding'
            )
        if logit_scale <= 0:
            raise ValueError('LocalImportancePooling2d logit_scale must be positive')

        self.channels = channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.logit_scale = logit_scale
        # The paper uses a single spatial convolution as the logit module
        # when replacing an early max-pool layer.
        self.logit_conv = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, bias=True
        )
        self.logit_norm = nn.InstanceNorm2d(channels, affine=True)
        self.reset_to_average_pooling()

    def reset_to_average_pooling(self):
        """Initialize all local importance weights to the same value."""
        nn.init.zeros_(self.logit_conv.weight)
        nn.init.zeros_(self.logit_conv.bias)
        nn.init.ones_(self.logit_norm.weight)
        nn.init.zeros_(self.logit_norm.bias)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(
                'LocalImportancePooling2d expected '
                f'[B, {self.channels}, H, W], got {tuple(x.shape)}'
            )
        logits = self.logit_scale * torch.sigmoid(
            self.logit_norm(self.logit_conv(x))
        )
        weights = torch.exp(logits)
        numerator = F.avg_pool2d(
            x * weights, self.kernel_size, self.stride, self.padding
        )
        denominator = F.avg_pool2d(
            weights, self.kernel_size, self.stride, self.padding
        )
        return numerator / denominator


class TwoBranchDilatedResidualMixer(nn.Module):
    """RegSeg-inspired local/global dilation mixer for one encoder stage.

    The channels are split into two equal parts after a pointwise projection.
    One part uses a local 3x3 depth-wise convolution and the other a 3x3
    dilated depth-wise convolution. A final pointwise layer mixes both views,
    and the residual preserves the original GHPA feature.

    EGE-UNet already applies GroupNorm and GELU immediately after each
    encoder stage, so this module deliberately leaves normalization to that
    existing stage path rather than introducing a second normalization path.
    """

    def __init__(self, channels, dilations):
        super().__init__()
        if channels <= 0 or channels % 2 != 0:
            raise ValueError(
                'TwoBranchDilatedResidualMixer channels must be a positive even integer'
            )
        if len(dilations) != 2 or any(
                not isinstance(rate, int) or rate <= 0 for rate in dilations):
            raise ValueError(
                'TwoBranchDilatedResidualMixer dilations must contain two '
                'positive integers'
            )

        r_local, r_context = dilations
        half_channels = channels // 2
        self.channels = channels
        self.dilations = (r_local, r_context)
        self.pre_project = nn.Conv2d(channels, channels, kernel_size=1)
        self.local_conv = nn.Conv2d(
            half_channels, half_channels, kernel_size=3,
            padding=r_local, dilation=r_local, groups=half_channels,
        )
        self.context_conv = nn.Conv2d(
            half_channels, half_channels, kernel_size=3,
            padding=r_context, dilation=r_context, groups=half_channels,
        )
        self.post_project = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(
                'TwoBranchDilatedResidualMixer expects a four-dimensional input'
            )
        if x.shape[1] != self.channels:
            raise ValueError(
                'TwoBranchDilatedResidualMixer received an unexpected channel count'
            )

        local, context = torch.chunk(self.pre_project(x), 2, dim=1)
        local = F.gelu(self.local_conv(local))
        context = F.gelu(self.context_conv(context))
        return x + self.post_project(torch.cat((local, context), dim=1))


class LayerNorm(nn.Module):
    r""" From ConvNeXt (https://arxiv.org/pdf/2201.03545.pdf)
    """
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError 
        self.normalized_shape = (normalized_shape, )
    
    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


class DualPoolResidualDownsampling(nn.Module):
    """Identity-initialized dual-pool replacement for encoder MaxPool + GELU.

    The ordinary downsampling path remains ``GELU(MaxPool2d(x))``.  In
    parallel, average- and max-pooled features are concatenated, normalized,
    locally refined, and pointwise reduced back to the original width.  A
    zero-initialized channel-wise residual scale lets the model start exactly
    from the original EGE-UNet downsampling behavior.
    """

    def __init__(self, channels):
        super().__init__()
        if channels <= 0:
            raise ValueError('DualPoolResidualDownsampling requires channels > 0')
        self.channels = channels
        fused_channels = 2 * channels
        self.fusion_norm = LayerNorm(
            fused_channels, eps=1e-6, data_format='channels_first'
        )
        self.fusion_depthwise = nn.Conv2d(
            fused_channels, fused_channels, kernel_size=3, padding=1,
            groups=fused_channels,
        )
        self.fusion_project = nn.Conv2d(
            fused_channels, channels, kernel_size=1,
        )
        self.alpha = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(
                'DualPoolResidualDownsampling expected '
                f'[B, {self.channels}, H, W], got {tuple(x.shape)}'
            )
        average = F.avg_pool2d(x, kernel_size=2, stride=2)
        maximum = F.max_pool2d(x, kernel_size=2, stride=2)
        baseline = F.gelu(maximum)
        dual_pool_feature = torch.cat((average, maximum), dim=1)
        residual = self.fusion_project(F.gelu(
            self.fusion_depthwise(self.fusion_norm(dual_pool_feature))
        ))
        return baseline + self.alpha * residual
    

class group_aggregation_bridge(nn.Module):
    def __init__(self, dim_xh, dim_xl, k_size=3, d_list=[1,2,5,7],
                 pooled_pyramid=False, gab_mode='independent'):
        super().__init__()
        if gab_mode not in ('independent', 'gridding_gab', 'sequential_concat'):
            raise ValueError(
                "gab_mode must be 'independent', 'gridding_gab', or "
                "'sequential_concat', "
                f"got {gab_mode!r}"
            )
        if len(d_list) != 4:
            raise ValueError(f"d_list must contain four dilations, got {d_list}")
        if pooled_pyramid and gab_mode != 'independent':
            raise ValueError(
                'pooled_pyramid and non-independent GAB modes are distinct '
                'GAB ablations '
                'and cannot be enabled together'
            )
        self.pooled_pyramid = pooled_pyramid
        self.gab_mode = gab_mode
        self.pool_scales = (1, 2, 4, 8)
        dilations = (1, 1, 1, 1) if pooled_pyramid else d_list
        self.pre_project = nn.Conv2d(dim_xh, dim_xl, 1)
        group_size = dim_xl // 2
        branch_channels = group_size + 1
        if self.gab_mode == 'sequential_concat':
            # y1 = DW_1(GELU(PW(u1))). Every later block receives the
            # accumulated preceding output and one new raw group, normalizes
            # their complete concatenation, preserves its width through the
            # pointwise mixer, then applies the scheduled DW dilation.
            # y4 therefore has 2 * dim_xl + 4 channels, exactly the input
            # width expected by the original tail_conv.
            self.sequential_concat_blocks = nn.ModuleList()
            for index, dilation in enumerate(dilations):
                channels = branch_channels * (index + 1)
                layers = []
                if index:
                    layers.append(LayerNorm(
                        normalized_shape=channels, data_format='channels_first'
                    ))
                layers.extend((
                    nn.Conv2d(channels, channels, kernel_size=1),
                    nn.GELU(),
                    nn.Conv2d(
                        channels, channels, kernel_size=3, stride=1,
                        padding=(k_size + (k_size - 1) * (dilation - 1)) // 2,
                        dilation=dilation, groups=channels,
                    ),
                ))
                self.sequential_concat_blocks.append(nn.Sequential(*layers))
        else:
            self.g0 = nn.Sequential(
                LayerNorm(normalized_shape=branch_channels, data_format='channels_first'),
                nn.Conv2d(branch_channels, branch_channels, kernel_size=3, stride=1,
                          padding=(k_size+(k_size-1)*(dilations[0]-1))//2,
                          dilation=dilations[0], groups=branch_channels)
            )
            self.g1 = nn.Sequential(
                LayerNorm(normalized_shape=branch_channels, data_format='channels_first'),
                nn.Conv2d(branch_channels, branch_channels, kernel_size=3, stride=1,
                          padding=(k_size+(k_size-1)*(dilations[1]-1))//2,
                          dilation=dilations[1], groups=branch_channels)
            )
            self.g2 = nn.Sequential(
                LayerNorm(normalized_shape=branch_channels, data_format='channels_first'),
                nn.Conv2d(branch_channels, branch_channels, kernel_size=3, stride=1,
                          padding=(k_size+(k_size-1)*(dilations[2]-1))//2,
                          dilation=dilations[2], groups=branch_channels)
            )
            self.g3 = nn.Sequential(
                LayerNorm(normalized_shape=branch_channels, data_format='channels_first'),
                nn.Conv2d(branch_channels, branch_channels, kernel_size=3, stride=1,
                          padding=(k_size+(k_size-1)*(dilations[3]-1))//2,
                          dilation=dilations[3], groups=branch_channels)
            )
        if self.gab_mode == 'gridding_gab':
            # Normalize the sum before each later receptive-field branch.
            # The first LayerNorm in g0..g3 normalizes its raw group input.
            self.fuse_norm1 = LayerNorm(
                normalized_shape=group_size + 1, data_format='channels_first'
            )
            self.fuse_norm2 = LayerNorm(
                normalized_shape=group_size + 1, data_format='channels_first'
            )
            self.fuse_norm3 = LayerNorm(
                normalized_shape=group_size + 1, data_format='channels_first'
            )
        self.tail_conv = nn.Sequential(
            LayerNorm(normalized_shape=dim_xl * 2 + 4, data_format='channels_first'),
            nn.Conv2d(dim_xl * 2 + 4, dim_xl, 1)
        )

    def _pyramid_branch(self, branch, x, scale):
        """Process one GAB channel group at a pooled spatial scale."""
        if scale == 1:
            return branch(x)
        spatial_size = x.shape[2:]
        x = F.avg_pool2d(x, kernel_size=scale, stride=scale)
        x = branch(x)
        return F.interpolate(
            x, size=spatial_size, mode='bilinear', align_corners=True,
        )

    def forward(self, xh, xl, mask):
        xh = self.pre_project(xh)
        xh = F.interpolate(xh, size=[xl.size(2), xl.size(3)], mode ='bilinear', align_corners=True)
        xh = torch.chunk(xh, 4, dim=1)
        xl = torch.chunk(xl, 4, dim=1)
        group_inputs = tuple(
            torch.cat((high, low, mask), dim=1)
            for high, low in zip(xh, xl)
        )
        if self.pooled_pyramid:
            x0, x1, x2, x3 = (
                self._pyramid_branch(branch, group_input, scale)
                for branch, group_input, scale in zip(
                    (self.g0, self.g1, self.g2, self.g3),
                    group_inputs,
                    self.pool_scales,
                )
            )
        elif self.gab_mode == 'gridding_gab':
            # Each raw group has its own LN.  The result of the smaller
            # dilation branch is then injected into the next group, followed
            # by a second LN before that group's depth-wise convolution.
            z0 = self.g0[0](group_inputs[0])
            z1 = self.g1[0](group_inputs[1])
            z2 = self.g2[0](group_inputs[2])
            z3 = self.g3[0](group_inputs[3])
            x0 = self.g0[1](z0)
            x1 = self.g1[1](self.fuse_norm1(z1 + x0))
            x2 = self.g2[1](self.fuse_norm2(z2 + x1))
            x3 = self.g3[1](self.fuse_norm3(z3 + x2))
        elif self.gab_mode == 'sequential_concat':
            x = self.sequential_concat_blocks[0](group_inputs[0])
            for block, group_input in zip(
                    self.sequential_concat_blocks[1:], group_inputs[1:]):
                x = block(torch.cat((x, group_input), dim=1))
        else:
            x0, x1, x2, x3 = (
                branch(group_input)
                for branch, group_input in zip(
                    (self.g0, self.g1, self.g2, self.g3), group_inputs)
            )
        if self.gab_mode != 'sequential_concat':
            x = torch.cat((x0,x1,x2,x3), dim=1)
        x = self.tail_conv(x)
        return x


class SimpleXhXlFusion(nn.Module):
    """Mask-free decoder skip fusion used to ablate the complete GAB."""

    def __init__(self, dim_xh, dim_xl):
        super().__init__()
        self.pre_project = nn.Conv2d(dim_xh, dim_xl, kernel_size=1)
        self.norm = LayerNorm(
            normalized_shape=dim_xl * 2, data_format='channels_first'
        )
        self.dw = nn.Conv2d(
            dim_xl * 2, dim_xl * 2, kernel_size=3, stride=1,
            padding=1, groups=dim_xl * 2,
        )
        self.act = nn.GELU()
        self.out_project = nn.Conv2d(dim_xl * 2, dim_xl, kernel_size=1)

    def forward(self, xh, xl, mask=None):
        # Accepted solely so the existing decoder calls need not change.
        # This ablation deliberately does not use prediction-mask guidance.
        del mask
        xh = self.pre_project(xh)
        xh = F.interpolate(
            xh, size=xl.shape[-2:], mode='bilinear', align_corners=True
        )
        x = torch.cat((xh, xl), dim=1)
        return self.out_project(self.act(self.dw(self.norm(x))))


class DecoderContextGroupAggregationBridge(nn.Module):
    """GAB whose third group input is a deeper decoder feature, not a logit."""

    def __init__(self, dim_xh, dim_xl, dim_decoder, k_size=3,
                 d_list=(1, 2, 5, 7), pooled_pyramid=False):
        super().__init__()
        if dim_xl % 4:
            raise ValueError(
                'DecoderContextGroupAggregationBridge requires dim_xl to be '
                f'divisible by 4, got {dim_xl}'
            )
        if len(d_list) != 4:
            raise ValueError(f'd_list must contain four dilations, got {d_list}')
        self.pooled_pyramid = pooled_pyramid
        self.pool_scales = (1, 2, 4, 8)
        dilations = (1, 1, 1, 1) if pooled_pyramid else d_list
        self.pre_project = nn.Conv2d(dim_xh, dim_xl, kernel_size=1)
        self.decoder_project = nn.Conv2d(dim_decoder, dim_xl, kernel_size=1)
        branch_channels = 3 * (dim_xl // 4)

        def make_branch(dilation):
            return nn.Sequential(
                LayerNorm(
                    normalized_shape=branch_channels,
                    data_format='channels_first',
                ),
                nn.Conv2d(
                    branch_channels, branch_channels, kernel_size=3, stride=1,
                    padding=(k_size + (k_size - 1) * (dilation - 1)) // 2,
                    dilation=dilation, groups=branch_channels,
                ),
            )

        self.g0, self.g1, self.g2, self.g3 = (
            make_branch(dilation) for dilation in dilations
        )
        self.tail_conv = nn.Sequential(
            LayerNorm(
                normalized_shape=dim_xl * 3, data_format='channels_first'
            ),
            nn.Conv2d(dim_xl * 3, dim_xl, kernel_size=1),
        )

    def _pyramid_branch(self, branch, x, scale):
        if scale == 1:
            return branch(x)
        spatial_size = x.shape[-2:]
        x = F.avg_pool2d(x, kernel_size=scale, stride=scale)
        x = branch(x)
        return F.interpolate(
            x, size=spatial_size, mode='bilinear', align_corners=True,
        )

    def forward(self, xh, xl, decoder_context):
        spatial_size = xl.shape[-2:]
        xh = F.interpolate(
            self.pre_project(xh), size=spatial_size,
            mode='bilinear', align_corners=True,
        )
        decoder_context = F.interpolate(
            self.decoder_project(decoder_context), size=spatial_size,
            mode='bilinear', align_corners=True,
        )
        group_inputs = tuple(
            torch.cat(parts, dim=1)
            for parts in zip(
                torch.chunk(xh, 4, dim=1),
                torch.chunk(xl, 4, dim=1),
                torch.chunk(decoder_context, 4, dim=1),
            )
        )
        branches = (self.g0, self.g1, self.g2, self.g3)
        if self.pooled_pyramid:
            outputs = tuple(
                self._pyramid_branch(branch, group_input, scale)
                for branch, group_input, scale in zip(
                    branches, group_inputs, self.pool_scales,
                )
            )
        else:
            outputs = tuple(
                branch(group_input)
                for branch, group_input in zip(branches, group_inputs)
            )
        return self.tail_conv(torch.cat(outputs, dim=1))


class EGAAgreement(nn.Module):
    """Decoder-conditioned edge/boundary agreement gate used by EGA v4."""

    def __init__(
            self, channels, hidden_channels=None, eps=1e-6,
            channelwise_alpha=False, direct_decoder_context=False,
            direct_skip_value=False, high_encoder_context=False):
        super().__init__()
        if channels <= 0:
            raise ValueError('EGAAgreement channels must be positive')
        if eps <= 0:
            raise ValueError('EGAAgreement eps must be positive')
        if hidden_channels is None:
            hidden_channels = max(4, channels // 2)
        if hidden_channels <= 0:
            raise ValueError('EGAAgreement hidden_channels must be positive')

        self.channels = channels
        self.eps = eps
        self.direct_decoder_context = direct_decoder_context
        self.direct_skip_value = direct_skip_value
        self.high_encoder_context = high_encoder_context
        decoder_context_channels = (
            channels if direct_decoder_context else hidden_channels
        )
        if not direct_decoder_context:
            self.decoder_project = nn.Conv2d(
                channels, hidden_channels, kernel_size=1
            )
        if high_encoder_context:
            self.high_encoder_project = nn.Conv2d(
                channels, hidden_channels, kernel_size=1
            )
        self.mask_fusion = nn.Conv2d(
            decoder_context_channels + 2 + (
                hidden_channels if high_encoder_context else 0
            ),
            hidden_channels, kernel_size=1
        )
        self.mask_refine = nn.Conv2d(hidden_channels, 1, kernel_size=3, padding=1)
        if not direct_skip_value:
            self.value_project = nn.Conv2d(
                channels, channels, kernel_size=1
            )
        else:
            # Keep later EGA blocks seed-aligned with the projected-value
            # baseline.  This temporary layer is deliberately not registered
            # or used: the raw-skip ablation must remove the value projection
            # without changing the initialization of E2's shared mask path.
            nn.Conv2d(channels, channels, kernel_size=1)
        # The EGA residual begins as an exact identity on the encoder skip.
        # The default scalar preserves the original EGA v4.  The ablation
        # learns an independent residual scale for every encoder channel.
        alpha_shape = (1, channels, 1, 1) if channelwise_alpha else ()
        self.alpha = nn.Parameter(torch.zeros(alpha_shape))
        # Kept disabled for the ordinary EGA-v4 path.  It is attached only
        # by the MEGANet-style post-residual-CBAM ablation, after both E1/E2
        # EGA modules have been initialized, so their shared EGA weights stay
        # seed-aligned with the baseline.
        self.post_residual_cbam = None

    def add_post_residual_cbam(self):
        """Attach the pure CBAM used after the EGA residual sum in MEGANet."""
        self.post_residual_cbam = SafeCBAM(self.channels)

    def _normalize_spatial(self, x):
        x_min = x.amin(dim=(2, 3), keepdim=True)
        x_max = x.amax(dim=(2, 3), keepdim=True)
        return (x - x_min) / (x_max - x_min + self.eps)

    def _agreement_mask_and_value(self, x, edge_feature, pred, decoder_feature,
                                  high_encoder_feature=None):
        tensors = {
            'x': x,
            'edge_feature': edge_feature,
            'pred': pred,
            'decoder_feature': decoder_feature,
        }
        if any(tensor.ndim != 4 for tensor in tensors.values()):
            raise ValueError('EGAAgreement expects four-dimensional tensors')
        if self.high_encoder_context:
            if high_encoder_feature is None:
                raise ValueError(
                    'EGAAgreement with high_encoder_context=True requires '
                    'high_encoder_feature'
                )
            if high_encoder_feature.ndim != 4:
                raise ValueError(
                    'EGAAgreement high_encoder_feature must be four-dimensional'
                )
            if high_encoder_feature.shape != x.shape:
                raise ValueError(
                    'EGAAgreement high_encoder_feature must match encoder '
                    'feature shape'
                )
            if (high_encoder_feature.device != x.device
                    or high_encoder_feature.dtype != x.dtype):
                raise ValueError(
                    'EGAAgreement high_encoder_feature must share x device '
                    'and dtype'
                )
        elif high_encoder_feature is not None:
            raise ValueError(
                'EGAAgreement received high_encoder_feature without '
                'high_encoder_context=True'
            )
        if edge_feature.shape[0] != x.shape[0] or pred.shape[0] != x.shape[0]:
            raise ValueError('EGAAgreement inputs must have the same batch size')
        if edge_feature.shape[1] != 1 or pred.shape[1] != 1:
            raise ValueError(
                'EGAAgreement expects one-channel edge_feature and prediction'
            )
        if decoder_feature.shape != x.shape:
            raise ValueError(
                'EGAAgreement decoder_feature must match encoder feature shape'
            )
        if pred.shape[2:] != x.shape[2:]:
            raise ValueError('EGAAgreement prediction must match encoder feature size')
        if any(tensor.device != x.device for tensor in tensors.values()):
            raise ValueError('EGAAgreement inputs must be on the same device')
        if any(tensor.dtype != x.dtype for tensor in tensors.values()):
            raise ValueError('EGAAgreement inputs must have the same dtype')

        edge_map = F.interpolate(
            edge_feature, size=x.shape[2:], mode='bilinear', align_corners=False
        )
        pred_prob = torch.sigmoid(pred.detach())
        boundary_map = make_laplace(pred_prob, 1)
        edge_attention = self._normalize_spatial(torch.abs(edge_map))
        boundary_attention = self._normalize_spatial(torch.abs(boundary_map))
        decoder_context = (
            decoder_feature if self.direct_decoder_context
            else self.decoder_project(decoder_feature)
        )

        mask_cues = [edge_attention, boundary_attention, decoder_context]
        if self.high_encoder_context:
            mask_cues.append(self.high_encoder_project(high_encoder_feature))
        mask_input = torch.cat(mask_cues, dim=1)
        agreement_mask = torch.sigmoid(
            self.mask_refine(F.gelu(self.mask_fusion(mask_input)))
        )
        residual_value = x if self.direct_skip_value else self.value_project(x)
        return agreement_mask, residual_value

    def forward(self, x, edge_feature, pred, decoder_feature,
                high_encoder_feature=None):
        if high_encoder_feature is None:
            agreement_mask, residual_value = self._agreement_mask_and_value(
                x, edge_feature, pred, decoder_feature
            )
        else:
            agreement_mask, residual_value = self._agreement_mask_and_value(
                x, edge_feature, pred, decoder_feature, high_encoder_feature
            )
        output = x + self.alpha * agreement_mask * residual_value
        if self.post_residual_cbam is not None:
            output = self.post_residual_cbam(output)
        return output


class EGAHighEncoderDecoderLNDepthwiseMaskAgreement(EGAAgreement):
    """EGA-v4 with full-width, locally mixed encoder--decoder mask context.

    A resized deeper encoder feature and the same-resolution decoder feature
    are both ``C`` channels.  They are concatenated, channel-first normalized,
    locally refined with a depthwise 3x3 convolution, and pointwise mixed back
    from ``2C`` to ``C``.  This joint context is then concatenated with the
    image-edge and detached prediction-boundary cues.  The scalar mask head is
    full width (``C + 2 -> C -> 1``); the projected value path and the
    identity-initialized channel-wise residual alpha remain EGA-v4's.
    """

    def __init__(self, channels, eps=1e-6, channelwise_alpha=False):
        super().__init__(
            channels,
            eps=eps,
            channelwise_alpha=channelwise_alpha,
            high_encoder_context=True,
        )
        context_channels = channels * 2
        # This variant does not use EGA-v4's independent C -> C/2 cue
        # projections or its C/2-wide mask head.
        del self.decoder_project
        del self.high_encoder_project
        del self.mask_fusion
        del self.mask_refine
        self.context_norm = LayerNorm(
            context_channels, eps=eps, data_format='channels_first'
        )
        self.context_dwconv = nn.Conv2d(
            context_channels, context_channels, kernel_size=3, padding=1,
            groups=context_channels,
        )
        self.context_project = nn.Conv2d(
            context_channels, channels, kernel_size=1
        )
        self.mask_fusion = nn.Conv2d(channels + 2, channels, kernel_size=1)
        self.mask_refine = nn.Conv2d(channels, 1, kernel_size=3, padding=1)

    def forward(self, x, edge_feature, pred, decoder_feature,
                high_encoder_feature):
        tensors = {
            'x': x,
            'edge_feature': edge_feature,
            'pred': pred,
            'decoder_feature': decoder_feature,
            'high_encoder_feature': high_encoder_feature,
        }
        if any(tensor.ndim != 4 for tensor in tensors.values()):
            raise ValueError(
                'EGAHighEncoderDecoderLNDepthwiseMaskAgreement expects '
                'four-dimensional tensors'
            )
        if (decoder_feature.shape != x.shape
                or high_encoder_feature.shape != x.shape):
            raise ValueError(
                'Decoder and high-encoder features must match the encoder '
                'skip shape'
            )
        if edge_feature.shape[0] != x.shape[0] or pred.shape[0] != x.shape[0]:
            raise ValueError('EGA inputs must have the same batch size')
        if edge_feature.shape[1] != 1 or pred.shape[1] != 1:
            raise ValueError('EGA expects one-channel edge and prediction cues')
        if pred.shape[2:] != x.shape[2:]:
            raise ValueError('EGA prediction must match encoder feature size')
        if any(tensor.device != x.device for tensor in tensors.values()):
            raise ValueError('EGA inputs must be on the same device')
        if any(tensor.dtype != x.dtype for tensor in tensors.values()):
            raise ValueError('EGA inputs must have the same dtype')

        edge_map = F.interpolate(
            edge_feature, size=x.shape[2:], mode='bilinear', align_corners=False
        )
        boundary_map = make_laplace(torch.sigmoid(pred.detach()), 1)
        edge_attention = self._normalize_spatial(torch.abs(edge_map))
        boundary_attention = self._normalize_spatial(torch.abs(boundary_map))
        joint_context = self.context_project(F.gelu(self.context_dwconv(
            self.context_norm(torch.cat(
                [decoder_feature, high_encoder_feature], dim=1
            ))
        )))
        agreement_mask = torch.sigmoid(self.mask_refine(F.gelu(
            self.mask_fusion(torch.cat(
                [edge_attention, boundary_attention, joint_context], dim=1
            ))
        )))
        return x + self.alpha * agreement_mask * self.value_project(x)


class EGAFullWidthMaskAgreement(EGAAgreement):
    """EGA-v4 whose mask head keeps the concatenated cue width.

    The standard EGA-v4 head reduces ``[edge, boundary, PW(decoder)]`` from
    ``C_concat`` to the decoder hidden width before the spatial Conv3x3.  This
    variant changes only that head to ``C_concat -> C_concat -> 1``.  The
    decoder cue, scalar mask, value projection, and residual alpha are all
    inherited unchanged.
    """

    def __init__(self, channels, hidden_channels=None, eps=1e-6,
                 channelwise_alpha=False):
        super().__init__(
            channels,
            hidden_channels=hidden_channels,
            eps=eps,
            channelwise_alpha=channelwise_alpha,
        )
        mask_input_channels = self.mask_fusion.in_channels
        # ``super`` deliberately initializes the ordinary EGA-v4 tensors
        # first. Build the replacement head in a fork so its extra parameters
        # do not perturb E2 or later module initialization under a fixed seed.
        with torch.random.fork_rng(devices=[]):
            full_width_fusion = nn.Conv2d(
                mask_input_channels, mask_input_channels, kernel_size=1
            )
            full_width_refine = nn.Conv2d(
                mask_input_channels, 1, kernel_size=3, padding=1
            )
        self.mask_fusion = full_width_fusion
        self.mask_refine = full_width_refine


class EGAFullDecoderCueAgreement(EGAAgreement):
    """EGA-v4 with a full-width pointwise decoder cue.

    ``PW(decoder)`` keeps the skip-channel width before concatenation. The
    regular EGA-v4 mask head then reduces the resulting ``C + 2`` channels to
    the ordinary hidden width ``C / 2`` before the spatial scalar-mask Conv3x3.
    """

    def __init__(self, channels, hidden_channels=None, eps=1e-6,
                 channelwise_alpha=False):
        super().__init__(
            channels,
            hidden_channels=hidden_channels,
            eps=eps,
            channelwise_alpha=channelwise_alpha,
        )
        hidden_channels = self.mask_fusion.out_channels
        # Retain the usual EGA-v4 decoder/value initialization stream, then
        # build D's replacement cue and fusion layers without changing E2 or
        # later initialization under a fixed seed.
        with torch.random.fork_rng(devices=[]):
            full_decoder_project = nn.Conv2d(
                channels, channels, kernel_size=1
            )
            full_decoder_mask_fusion = nn.Conv2d(
                channels + 2, hidden_channels, kernel_size=1
            )
        self.decoder_project = full_decoder_project
        self.mask_fusion = full_decoder_mask_fusion


class EGAEncoderWidthDecoderCueAgreement(EGAAgreement):
    """Full-width decoder cue with an encoder-width scalar-mask head.

    The decoder cue is ``PW(C -> C)``. After it is concatenated with the two
    Laplacian cues, the mask head reduces ``C + 2`` to the current encoder
    stage width ``C`` before its Conv3x3 emits the one-channel mask.
    """

    def __init__(self, channels, hidden_channels=None, eps=1e-6,
                 channelwise_alpha=False):
        super().__init__(
            channels,
            hidden_channels=hidden_channels,
            eps=eps,
            channelwise_alpha=channelwise_alpha,
        )
        # Preserve normal EGA-v4 initialization outside this ablation while
        # replacing only the decoder cue and mask head with E's widths.
        with torch.random.fork_rng(devices=[]):
            full_decoder_project = nn.Conv2d(
                channels, channels, kernel_size=1
            )
            encoder_width_mask_fusion = nn.Conv2d(
                channels + 2, channels, kernel_size=1
            )
            encoder_width_mask_refine = nn.Conv2d(
                channels, 1, kernel_size=3, padding=1
            )
        self.decoder_project = full_decoder_project
        self.mask_fusion = encoder_width_mask_fusion
        self.mask_refine = encoder_width_mask_refine


class EGAConcatNorm(EGAAgreement):
    """EGA v4 with channel-first LN immediately after cue concatenation.

    This is deliberately a minimal EGA v4 ablation. The image-edge and
    detached prediction-boundary cues, decoder 1x1 projection, scalar-mask
    head (PWConv -> GELU -> Conv3x3 -> sigmoid), projected residual value,
    and residual alpha are all inherited unchanged. Only the concatenated
    ``[A_edge, A_boundary, D']`` tensor is normalized before ``mask_fusion``.
    """

    def __init__(self, channels, hidden_channels=None, eps=1e-6,
                 channelwise_alpha=False):
        super().__init__(
            channels,
            hidden_channels=hidden_channels,
            eps=eps,
            channelwise_alpha=channelwise_alpha,
        )
        mask_input_channels = self.decoder_project.out_channels + 2
        self.concat_norm = LayerNorm(
            mask_input_channels, eps=eps, data_format='channels_first'
        )

    def _agreement_mask_and_value(self, x, edge_feature, pred, decoder_feature):
        tensors = {
            'x': x,
            'edge_feature': edge_feature,
            'pred': pred,
            'decoder_feature': decoder_feature,
        }
        if any(tensor.ndim != 4 for tensor in tensors.values()):
            raise ValueError('EGAConcatNorm expects four-dimensional tensors')
        if edge_feature.shape[0] != x.shape[0] or pred.shape[0] != x.shape[0]:
            raise ValueError('EGAConcatNorm inputs must have the same batch size')
        if edge_feature.shape[1] != 1 or pred.shape[1] != 1:
            raise ValueError(
                'EGAConcatNorm expects one-channel edge_feature and prediction'
            )
        if decoder_feature.shape != x.shape:
            raise ValueError(
                'EGAConcatNorm decoder_feature must match encoder feature shape'
            )
        if pred.shape[2:] != x.shape[2:]:
            raise ValueError('EGAConcatNorm prediction must match encoder feature size')
        if any(tensor.device != x.device for tensor in tensors.values()):
            raise ValueError('EGAConcatNorm inputs must be on the same device')
        if any(tensor.dtype != x.dtype for tensor in tensors.values()):
            raise ValueError('EGAConcatNorm inputs must have the same dtype')

        edge_map = F.interpolate(
            edge_feature, size=x.shape[2:], mode='bilinear', align_corners=False
        )
        pred_prob = torch.sigmoid(pred.detach())
        boundary_map = make_laplace(pred_prob, 1)
        edge_attention = self._normalize_spatial(torch.abs(edge_map))
        boundary_attention = self._normalize_spatial(torch.abs(boundary_map))
        decoder_context = self.decoder_project(decoder_feature)
        mask_input = self.concat_norm(torch.cat(
            [edge_attention, boundary_attention, decoder_context], dim=1
        ))
        agreement_mask = torch.sigmoid(
            self.mask_refine(F.gelu(self.mask_fusion(mask_input)))
        )
        return agreement_mask, self.value_project(x)


class EGADecoderMaskContext(EGAAgreement):
    """EGA v4 with a DW-GELU-PW sigmoid decoder context before concat.

    The EGA v4 mask-fusion head remains unchanged: concat -> PWConv -> GELU
    -> dense Conv3x3 -> sigmoid. Only the decoder context entering that concat
    is changed from one pointwise projection to
    PWConv -> DWConv3x3 -> GELU -> PWConv -> sigmoid.
    """

    def __init__(self, channels, hidden_channels=None, eps=1e-6,
                 channelwise_alpha=False):
        super().__init__(
            channels,
            hidden_channels=hidden_channels,
            eps=eps,
            channelwise_alpha=channelwise_alpha,
        )
        decoder_channels = self.decoder_project.out_channels
        self.decoder_mask_dwconv = nn.Conv2d(
            decoder_channels, decoder_channels, kernel_size=3, padding=1,
            groups=decoder_channels,
        )
        self.decoder_mask_project = nn.Conv2d(
            decoder_channels, decoder_channels, kernel_size=1
        )

    def forward(self, x, edge_feature, pred, decoder_feature):
        tensors = {
            'x': x,
            'edge_feature': edge_feature,
            'pred': pred,
            'decoder_feature': decoder_feature,
        }
        if any(tensor.ndim != 4 for tensor in tensors.values()):
            raise ValueError('EGADecoderMaskContext expects four-dimensional tensors')
        if edge_feature.shape[0] != x.shape[0] or pred.shape[0] != x.shape[0]:
            raise ValueError(
                'EGADecoderMaskContext inputs must have the same batch size'
            )
        if edge_feature.shape[1] != 1 or pred.shape[1] != 1:
            raise ValueError(
                'EGADecoderMaskContext expects one-channel edge_feature and prediction'
            )
        if decoder_feature.shape != x.shape:
            raise ValueError(
                'EGADecoderMaskContext decoder_feature must match encoder feature shape'
            )
        if pred.shape[2:] != x.shape[2:]:
            raise ValueError(
                'EGADecoderMaskContext prediction must match encoder feature size'
            )
        if any(tensor.device != x.device for tensor in tensors.values()):
            raise ValueError(
                'EGADecoderMaskContext inputs must be on the same device'
            )
        if any(tensor.dtype != x.dtype for tensor in tensors.values()):
            raise ValueError(
                'EGADecoderMaskContext inputs must have the same dtype'
            )

        edge_map = F.interpolate(
            edge_feature, size=x.shape[2:], mode='bilinear', align_corners=False
        )
        pred_prob = torch.sigmoid(pred.detach())
        boundary_map = make_laplace(pred_prob, 1)
        edge_attention = self._normalize_spatial(torch.abs(edge_map))
        boundary_attention = self._normalize_spatial(torch.abs(boundary_map))
        decoder_context = torch.sigmoid(self.decoder_mask_project(F.gelu(
            self.decoder_mask_dwconv(self.decoder_project(decoder_feature))
        )))
        mask_input = torch.cat(
            [edge_attention, boundary_attention, decoder_context], dim=1
        )
        agreement_mask = torch.sigmoid(
            self.mask_refine(F.gelu(self.mask_fusion(mask_input)))
        )
        return x + self.alpha * agreement_mask * self.value_project(x)


class EGAFullWidthDecoderDWGELUPWContext(EGAAgreement):
    """EGA-v4 with a full-width DW-GELU-PW decoder cue.

    Only the decoder context changes from EGA-v4's pointwise ``C -> C/2``
    projection to ``DWConv3x3(C) -> GELU -> PWConv(C -> C/2)``.  The two
    Laplacian cues, ordinary C/2-wide scalar-mask head, projected value path,
    and identity-initialized channel-wise alpha are unchanged.
    """

    def __init__(self, channels, hidden_channels=None, eps=1e-6,
                 channelwise_alpha=False):
        super().__init__(
            channels,
            hidden_channels=hidden_channels,
            eps=eps,
            channelwise_alpha=channelwise_alpha,
        )
        decoder_channels = self.decoder_project.out_channels
        del self.decoder_project
        self.decoder_context_dwconv = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, groups=channels,
        )
        self.decoder_project = nn.Conv2d(
            channels, decoder_channels, kernel_size=1
        )

    def forward(self, x, edge_feature, pred, decoder_feature):
        tensors = {
            'x': x,
            'edge_feature': edge_feature,
            'pred': pred,
            'decoder_feature': decoder_feature,
        }
        if any(tensor.ndim != 4 for tensor in tensors.values()):
            raise ValueError(
                'EGAFullWidthDecoderDWGELUPWContext expects '
                'four-dimensional tensors'
            )
        if edge_feature.shape[0] != x.shape[0] or pred.shape[0] != x.shape[0]:
            raise ValueError('EGA inputs must have the same batch size')
        if edge_feature.shape[1] != 1 or pred.shape[1] != 1:
            raise ValueError('EGA expects one-channel edge and prediction cues')
        if decoder_feature.shape != x.shape:
            raise ValueError('EGA decoder feature must match encoder skip shape')
        if pred.shape[2:] != x.shape[2:]:
            raise ValueError('EGA prediction must match encoder feature size')
        if any(tensor.device != x.device for tensor in tensors.values()):
            raise ValueError('EGA inputs must be on the same device')
        if any(tensor.dtype != x.dtype for tensor in tensors.values()):
            raise ValueError('EGA inputs must have the same dtype')

        edge_map = F.interpolate(
            edge_feature, size=x.shape[2:], mode='bilinear', align_corners=False
        )
        boundary_map = make_laplace(torch.sigmoid(pred.detach()), 1)
        edge_attention = self._normalize_spatial(torch.abs(edge_map))
        boundary_attention = self._normalize_spatial(torch.abs(boundary_map))
        decoder_context = self.decoder_project(F.gelu(
            self.decoder_context_dwconv(decoder_feature)
        ))
        agreement_mask = torch.sigmoid(self.mask_refine(F.gelu(
            self.mask_fusion(torch.cat(
                [edge_attention, boundary_attention, decoder_context], dim=1
            ))
        )))
        return x + self.alpha * agreement_mask * self.value_project(x)


class EGADepthwiseMask(nn.Module):
    """EGA v4 with a DWConv -> GELU -> PW scalar-mask head.

    The original EGA v4 mask head is PWConv -> GELU -> dense Conv3x3. This
    replacement retains its input-image edge map, detached prediction
    Laplacian, decoder/value projections, and channel-wise residual alpha.
    It changes only the mask head after concatenation to DWConv3x3 -> GELU ->
    PWConv1x1 -> sigmoid.
    """

    def __init__(self, channels, hidden_channels=None, eps=1e-6,
                 channelwise_alpha=False):
        super().__init__()
        if channels <= 0:
            raise ValueError('EGADepthwiseMask channels must be positive')
        if eps <= 0:
            raise ValueError('EGADepthwiseMask eps must be positive')
        if hidden_channels is None:
            hidden_channels = max(4, channels // 2)
        if hidden_channels <= 0:
            raise ValueError('EGADepthwiseMask hidden_channels must be positive')

        self.eps = eps
        self.decoder_project = nn.Conv2d(
            channels, hidden_channels, kernel_size=1
        )
        mask_channels = hidden_channels + 2
        self.mask_dwconv = nn.Conv2d(
            mask_channels, mask_channels, kernel_size=3, padding=1,
            groups=mask_channels,
        )
        self.mask_project = nn.Conv2d(mask_channels, 1, kernel_size=1)
        self.value_project = nn.Conv2d(channels, channels, kernel_size=1)
        alpha_shape = (1, channels, 1, 1) if channelwise_alpha else ()
        # The EGA residual begins as an exact identity on the encoder skip.
        self.alpha = nn.Parameter(torch.zeros(alpha_shape))

    def _normalize_spatial(self, x):
        x_min = x.amin(dim=(2, 3), keepdim=True)
        x_max = x.amax(dim=(2, 3), keepdim=True)
        return (x - x_min) / (x_max - x_min + self.eps)

    def forward(self, x, edge_feature, pred, decoder_feature):
        tensors = {
            'x': x,
            'edge_feature': edge_feature,
            'pred': pred,
            'decoder_feature': decoder_feature,
        }
        if any(tensor.ndim != 4 for tensor in tensors.values()):
            raise ValueError('EGADepthwiseMask expects four-dimensional tensors')
        if edge_feature.shape[0] != x.shape[0] or pred.shape[0] != x.shape[0]:
            raise ValueError(
                'EGADepthwiseMask inputs must have the same batch size'
            )
        if edge_feature.shape[1] != 1 or pred.shape[1] != 1:
            raise ValueError(
                'EGADepthwiseMask expects one-channel edge_feature and prediction'
            )
        if decoder_feature.shape != x.shape:
            raise ValueError(
                'EGADepthwiseMask decoder_feature must match encoder feature shape'
            )
        if pred.shape[2:] != x.shape[2:]:
            raise ValueError(
                'EGADepthwiseMask prediction must match encoder feature size'
            )
        if any(tensor.device != x.device for tensor in tensors.values()):
            raise ValueError('EGADepthwiseMask inputs must be on the same device')
        if any(tensor.dtype != x.dtype for tensor in tensors.values()):
            raise ValueError('EGADepthwiseMask inputs must have the same dtype')

        edge_map = F.interpolate(
            edge_feature, size=x.shape[2:], mode='bilinear', align_corners=False
        )
        boundary_map = make_laplace(torch.sigmoid(pred.detach()), 1)
        edge_attention = self._normalize_spatial(torch.abs(edge_map))
        boundary_attention = self._normalize_spatial(torch.abs(boundary_map))
        mask_input = torch.cat((
            edge_attention,
            boundary_attention,
            self.decoder_project(decoder_feature),
        ), dim=1)
        agreement_mask = torch.sigmoid(self.mask_project(F.gelu(
            self.mask_dwconv(mask_input)
        )))
        return x + self.alpha * agreement_mask * self.value_project(x)


class EGAHighEncoderCueAgreement(EGAAgreement):
    """EGA-v4 with the decoder cue replaced by a deeper encoder cue.

    ``PW(high_encoder)`` produces the same hidden width as the ordinary
    ``PW(decoder)`` cue, then bilinear resize aligns it with the shallow skip.
    Consequently the concat, scalar-mask head, projected value path, and
    zero-initialized channel-wise residual alpha are unchanged from EGA-v4.
    """

    def __init__(self, channels, high_encoder_channels, hidden_channels=None,
                 eps=1e-6, channelwise_alpha=False):
        super().__init__(
            channels,
            hidden_channels=hidden_channels,
            eps=eps,
            channelwise_alpha=channelwise_alpha,
        )
        if high_encoder_channels <= 0:
            raise ValueError(
                'EGAHighEncoderCueAgreement high_encoder_channels must be '
                'positive'
            )
        self.high_encoder_channels = high_encoder_channels
        hidden_channels = self.decoder_project.out_channels
        # Construct the replacement projection without changing the random
        # stream used for E2 after E1's ordinary EGA-v4 parameters.
        with torch.random.fork_rng(devices=[]):
            self.high_encoder_project = nn.Conv2d(
                high_encoder_channels, hidden_channels, kernel_size=1
            )
        del self.decoder_project

    def forward(self, x, edge_feature, pred, high_encoder_feature):
        tensors = {
            'x': x,
            'edge_feature': edge_feature,
            'pred': pred,
            'high_encoder_feature': high_encoder_feature,
        }
        if any(tensor.ndim != 4 for tensor in tensors.values()):
            raise ValueError(
                'EGAHighEncoderCueAgreement expects four-dimensional tensors'
            )
        if (high_encoder_feature.shape[0] != x.shape[0]
                or high_encoder_feature.shape[1] != self.high_encoder_channels):
            raise ValueError(
                'EGAHighEncoderCueAgreement high_encoder_feature has the '
                'wrong batch or channel count'
            )
        if edge_feature.shape[0] != x.shape[0] or pred.shape[0] != x.shape[0]:
            raise ValueError(
                'EGAHighEncoderCueAgreement inputs must share a batch size'
            )
        if edge_feature.shape[1] != 1 or pred.shape[1] != 1:
            raise ValueError(
                'EGAHighEncoderCueAgreement expects one-channel edge and '
                'prediction tensors'
            )
        if pred.shape[2:] != x.shape[2:]:
            raise ValueError(
                'EGAHighEncoderCueAgreement prediction must match encoder '
                'feature size'
            )
        if any(tensor.device != x.device for tensor in tensors.values()):
            raise ValueError(
                'EGAHighEncoderCueAgreement inputs must share a device'
            )
        if any(tensor.dtype != x.dtype for tensor in tensors.values()):
            raise ValueError(
                'EGAHighEncoderCueAgreement inputs must share a dtype'
            )

        edge_map = F.interpolate(
            edge_feature, size=x.shape[2:], mode='bilinear', align_corners=False
        )
        boundary_map = make_laplace(torch.sigmoid(pred.detach()), 1)
        edge_attention = self._normalize_spatial(torch.abs(edge_map))
        boundary_attention = self._normalize_spatial(torch.abs(boundary_map))
        high_encoder_context = F.interpolate(
            self.high_encoder_project(high_encoder_feature), size=x.shape[2:],
            mode='bilinear', align_corners=False
        )
        mask_input = torch.cat(
            [edge_attention, boundary_attention, high_encoder_context], dim=1
        )
        agreement_mask = torch.sigmoid(
            self.mask_refine(F.gelu(self.mask_fusion(mask_input)))
        )
        return x + self.alpha * agreement_mask * self.value_project(x)


class EGAHighEncoderFullWidthMaskAgreement(EGAFullWidthMaskAgreement):
    """Higher-encoder cue EGA with B's full-width scalar-mask head.

    This is the intersection of variants A and B: the deeper raw encoder
    replaces the decoder cue, while the inherited mask head remains
    ``C_concat -> C_concat -> 1``.
    """

    def __init__(self, channels, high_encoder_channels, hidden_channels=None,
                 eps=1e-6, channelwise_alpha=False):
        super().__init__(
            channels,
            hidden_channels=hidden_channels,
            eps=eps,
            channelwise_alpha=channelwise_alpha,
        )
        if high_encoder_channels <= 0:
            raise ValueError(
                'EGAHighEncoderFullWidthMaskAgreement '
                'high_encoder_channels must be positive'
            )
        self.high_encoder_channels = high_encoder_channels
        hidden_channels = self.decoder_project.out_channels
        # Match variant A: this new projection must not perturb the E2 random
        # stream after E1's ordinary EGA-v4 parameters were initialized.
        with torch.random.fork_rng(devices=[]):
            self.high_encoder_project = nn.Conv2d(
                high_encoder_channels, hidden_channels, kernel_size=1
            )
        del self.decoder_project

    def forward(self, x, edge_feature, pred, high_encoder_feature):
        tensors = {
            'x': x,
            'edge_feature': edge_feature,
            'pred': pred,
            'high_encoder_feature': high_encoder_feature,
        }
        if any(tensor.ndim != 4 for tensor in tensors.values()):
            raise ValueError(
                'EGAHighEncoderFullWidthMaskAgreement expects '
                'four-dimensional tensors'
            )
        if (high_encoder_feature.shape[0] != x.shape[0]
                or high_encoder_feature.shape[1] != self.high_encoder_channels):
            raise ValueError(
                'EGAHighEncoderFullWidthMaskAgreement high_encoder_feature '
                'has the wrong batch or channel count'
            )
        if edge_feature.shape[0] != x.shape[0] or pred.shape[0] != x.shape[0]:
            raise ValueError(
                'EGAHighEncoderFullWidthMaskAgreement inputs must share a '
                'batch size'
            )
        if edge_feature.shape[1] != 1 or pred.shape[1] != 1:
            raise ValueError(
                'EGAHighEncoderFullWidthMaskAgreement expects one-channel '
                'edge and prediction tensors'
            )
        if pred.shape[2:] != x.shape[2:]:
            raise ValueError(
                'EGAHighEncoderFullWidthMaskAgreement prediction must match '
                'encoder feature size'
            )
        if any(tensor.device != x.device for tensor in tensors.values()):
            raise ValueError(
                'EGAHighEncoderFullWidthMaskAgreement inputs must share a '
                'device'
            )
        if any(tensor.dtype != x.dtype for tensor in tensors.values()):
            raise ValueError(
                'EGAHighEncoderFullWidthMaskAgreement inputs must share a '
                'dtype'
            )

        edge_map = F.interpolate(
            edge_feature, size=x.shape[2:], mode='bilinear', align_corners=False
        )
        pred_prob = torch.sigmoid(pred.detach())
        boundary_map = make_laplace(pred_prob, 1)
        edge_attention = self._normalize_spatial(torch.abs(edge_map))
        boundary_attention = self._normalize_spatial(torch.abs(boundary_map))
        high_encoder_context = F.interpolate(
            self.high_encoder_project(high_encoder_feature), size=x.shape[2:],
            mode='bilinear', align_corners=False
        )
        mask_input = torch.cat(
            [edge_attention, boundary_attention, high_encoder_context], dim=1
        )
        agreement_mask = torch.sigmoid(
            self.mask_refine(F.gelu(self.mask_fusion(mask_input)))
        )
        return x + self.alpha * agreement_mask * self.value_project(x)


class EGADualContextMaskMixer(EGAAgreement):
    """Mix STAR's decoder mask with Variant C's high-encoder mask.

    The ordinary EGA-v4 decoder path is retained exactly for ``decoder_mask``.
    A second, full-width mask head receives the next-deeper encoder feature as
    in Variant C. The scalar masks are mixed independently for each skip
    channel before modulating EGA's shared value projection.
    """

    def __init__(self, channels, high_encoder_channels, hidden_channels=None,
                 eps=1e-6, channelwise_alpha=False, decoder_route_init=0.8):
        if not channelwise_alpha:
            raise ValueError(
                'EGADualContextMaskMixer requires channelwise_alpha=True'
            )
        if high_encoder_channels <= 0:
            raise ValueError('high_encoder_channels must be positive')
        if not 0.0 < decoder_route_init < 1.0:
            raise ValueError('decoder_route_init must be in (0, 1)')
        super().__init__(
            channels,
            hidden_channels=hidden_channels,
            eps=eps,
            channelwise_alpha=True,
        )
        self.high_encoder_channels = high_encoder_channels
        hidden_channels = self.decoder_project.out_channels
        high_mask_channels = hidden_channels + 2
        # The additional Variant-C path must not perturb STAR's seeded EGA
        # decoder/value initialization or the subsequent E2 initialization.
        with torch.random.fork_rng(devices=[]):
            self.high_encoder_project = nn.Conv2d(
                high_encoder_channels, hidden_channels, kernel_size=1
            )
            self.high_encoder_mask_fusion = nn.Conv2d(
                high_mask_channels, high_mask_channels, kernel_size=1
            )
            self.high_encoder_mask_refine = nn.Conv2d(
                high_mask_channels, 1, kernel_size=3, padding=1
            )
        initial_logit = math.log(decoder_route_init / (1.0 - decoder_route_init))
        self.route_logits = nn.Parameter(torch.full(
            (1, channels, 1, 1), initial_logit
        ))

    def _high_encoder_mask(self, x, edge_feature, pred, high_encoder_feature):
        """Build Variant C's full-width mask from the deeper encoder cue."""
        if high_encoder_feature.ndim != 4:
            raise ValueError(
                'EGADualContextMaskMixer high_encoder_feature must be '
                'four-dimensional'
            )
        if (high_encoder_feature.shape[0] != x.shape[0]
                or high_encoder_feature.shape[1] != self.high_encoder_channels):
            raise ValueError(
                'EGADualContextMaskMixer high_encoder_feature has the wrong '
                'batch or channel count'
            )
        if (high_encoder_feature.device != x.device
                or high_encoder_feature.dtype != x.dtype):
            raise ValueError(
                'EGADualContextMaskMixer high_encoder_feature must share x '
                'device and dtype'
            )

        edge_map = F.interpolate(
            edge_feature, size=x.shape[2:], mode='bilinear', align_corners=False
        )
        edge_attention = self._normalize_spatial(torch.abs(edge_map))
        boundary_attention = self._normalize_spatial(torch.abs(make_laplace(
            torch.sigmoid(pred.detach()), 1
        )))
        high_encoder_context = F.interpolate(
            self.high_encoder_project(high_encoder_feature), size=x.shape[2:],
            mode='bilinear', align_corners=False,
        )
        high_encoder_mask = torch.sigmoid(self.high_encoder_mask_refine(F.gelu(
            self.high_encoder_mask_fusion(torch.cat(
                [edge_attention, boundary_attention, high_encoder_context], dim=1
            ))
        )))
        return high_encoder_mask

    def forward(self, x, edge_feature, pred, decoder_feature,
                high_encoder_feature):
        decoder_mask, residual_value = self._agreement_mask_and_value(
            x, edge_feature, pred, decoder_feature
        )
        high_encoder_mask = self._high_encoder_mask(
            x, edge_feature, pred, high_encoder_feature
        )
        decoder_route = torch.sigmoid(self.route_logits)
        mixed_mask = (
            decoder_route * decoder_mask
            + (1.0 - decoder_route) * high_encoder_mask
        )
        return x + self.alpha * mixed_mask * residual_value


class EGADynamicDualContextMaskMixer(EGADualContextMaskMixer):
    """Input-adaptive version of :class:`EGADualContextMaskMixer`.

    Each image supplies its own channel-wise high-encoder route through
    ``GAP(x) -> Conv1x1(C -> C) -> sigmoid``.  The route is initialized to
    0.2 so the masked residual starts with 80% STAR decoder context and 20%
    Variant-C context, while inherited ``alpha`` remains zero-initialized.
    """

    def __init__(self, channels, high_encoder_channels, hidden_channels=None,
                 eps=1e-6, channelwise_alpha=False,
                 high_encoder_route_init=0.2):
        if not 0.0 < high_encoder_route_init < 1.0:
            raise ValueError('high_encoder_route_init must be in (0, 1)')
        super().__init__(
            channels,
            high_encoder_channels=high_encoder_channels,
            hidden_channels=hidden_channels,
            eps=eps,
            channelwise_alpha=channelwise_alpha,
        )
        # B replaces A's static route.  Keep construction in a fork so this
        # additional layer cannot perturb STAR's seeded EGA initialization.
        with torch.random.fork_rng(devices=[]):
            dynamic_route = nn.Conv2d(channels, channels, kernel_size=1)
        with torch.no_grad():
            dynamic_route.weight.zero_()
            dynamic_route.bias.fill_(math.log(
                high_encoder_route_init / (1.0 - high_encoder_route_init)
            ))
        self.dynamic_route = dynamic_route
        del self.route_logits

    def forward(self, x, edge_feature, pred, decoder_feature,
                high_encoder_feature):
        decoder_mask, residual_value = self._agreement_mask_and_value(
            x, edge_feature, pred, decoder_feature
        )
        high_encoder_mask = self._high_encoder_mask(
            x, edge_feature, pred, high_encoder_feature
        )
        high_encoder_route = torch.sigmoid(self.dynamic_route(
            F.adaptive_avg_pool2d(x, output_size=1)
        ))
        mixed_mask = (
            (1.0 - high_encoder_route) * decoder_mask
            + high_encoder_route * high_encoder_mask
        )
        return x + self.alpha * mixed_mask * residual_value


class EGADynamicLogitDualContextMaskMixer(EGADynamicDualContextMaskMixer):
    """C: input-adaptive dual-context fusion in mask-logit space.

    Unlike B's arithmetic probability mixture, this class mixes the evidence
    logits of STAR's and Variant C's masks before one final sigmoid.  It keeps
    B's image/channel-adaptive high-encoder route and shared value path.
    """

    def forward(self, x, edge_feature, pred, decoder_feature,
                high_encoder_feature):
        decoder_mask, residual_value = self._agreement_mask_and_value(
            x, edge_feature, pred, decoder_feature
        )
        high_encoder_mask = self._high_encoder_mask(
            x, edge_feature, pred, high_encoder_feature
        )
        high_encoder_route = torch.sigmoid(self.dynamic_route(
            F.adaptive_avg_pool2d(x, output_size=1)
        ))
        mixed_mask = torch.sigmoid(
            (1.0 - high_encoder_route) * torch.logit(
                decoder_mask, eps=self.eps
            )
            + high_encoder_route * torch.logit(
                high_encoder_mask, eps=self.eps
            )
        )
        return x + self.alpha * mixed_mask * residual_value


class EGASeparateValueDualContextMixer(EGADynamicDualContextMaskMixer):
    """D: dynamic dual-context masks with one value expert per context.

    STAR's decoder mask modulates the inherited EGA value projection, while
    Variant C's high-encoder mask modulates an independent value projection.
    The dynamic high-encoder route combines those two residual corrections.
    """

    def __init__(self, channels, high_encoder_channels, hidden_channels=None,
                 eps=1e-6, channelwise_alpha=False,
                 high_encoder_route_init=0.2):
        super().__init__(
            channels,
            high_encoder_channels=high_encoder_channels,
            hidden_channels=hidden_channels,
            eps=eps,
            channelwise_alpha=channelwise_alpha,
            high_encoder_route_init=high_encoder_route_init,
        )
        # Keep STAR's inherited decoder value projection seed-aligned. The
        # second expert starts as its exact copy, so D initially reproduces
        # B's shared-value residual and only later learns a distinct value
        # transform for the high-encoder mask.
        with torch.random.fork_rng(devices=[]):
            self.high_encoder_value_project = nn.Conv2d(
                channels, channels, kernel_size=1
            )
        with torch.no_grad():
            self.high_encoder_value_project.weight.copy_(
                self.value_project.weight
            )
            self.high_encoder_value_project.bias.copy_(self.value_project.bias)

    def forward(self, x, edge_feature, pred, decoder_feature,
                high_encoder_feature):
        decoder_mask, decoder_value = self._agreement_mask_and_value(
            x, edge_feature, pred, decoder_feature
        )
        high_encoder_mask = self._high_encoder_mask(
            x, edge_feature, pred, high_encoder_feature
        )
        high_encoder_route = torch.sigmoid(self.dynamic_route(
            F.adaptive_avg_pool2d(x, output_size=1)
        ))
        high_encoder_value = self.high_encoder_value_project(x)
        # Express D as B's shared-value residual plus only the extra value
        # correction. With the copied initialization above, that correction
        # is exactly zero, so D reproduces B before its two experts diverge.
        shared_mask = (
            (1.0 - high_encoder_route) * decoder_mask
            + high_encoder_route * high_encoder_mask
        )
        value_correction = high_encoder_route * high_encoder_mask * (
            high_encoder_value - decoder_value
        )
        return (
            x + self.alpha * shared_mask * decoder_value
            + self.alpha * value_correction
        )


class EGAPointwiseMask(nn.Module):
    """EGA v4 with a PWConv -> GELU -> DWConv scalar-mask head.

    This is the order-reversed control for :class:`EGADepthwiseMask`. The
    pointwise convolution first mixes the concatenated edge, boundary, and
    decoder cues into one scalar map. A one-channel depthwise convolution then
    applies the local 3x3 spatial refinement before the sigmoid.
    """

    def __init__(self, channels, hidden_channels=None, eps=1e-6,
                 channelwise_alpha=False):
        super().__init__()
        if channels <= 0:
            raise ValueError('EGAPointwiseMask channels must be positive')
        if eps <= 0:
            raise ValueError('EGAPointwiseMask eps must be positive')
        if hidden_channels is None:
            hidden_channels = max(4, channels // 2)
        if hidden_channels <= 0:
            raise ValueError('EGAPointwiseMask hidden_channels must be positive')

        self.eps = eps
        self.decoder_project = nn.Conv2d(
            channels, hidden_channels, kernel_size=1
        )
        mask_channels = hidden_channels + 2
        self.mask_project = nn.Conv2d(mask_channels, 1, kernel_size=1)
        self.mask_dwconv = nn.Conv2d(
            1, 1, kernel_size=3, padding=1, groups=1
        )
        self.value_project = nn.Conv2d(channels, channels, kernel_size=1)
        alpha_shape = (1, channels, 1, 1) if channelwise_alpha else ()
        # The EGA residual begins as an exact identity on the encoder skip.
        self.alpha = nn.Parameter(torch.zeros(alpha_shape))

    def _normalize_spatial(self, x):
        x_min = x.amin(dim=(2, 3), keepdim=True)
        x_max = x.amax(dim=(2, 3), keepdim=True)
        return (x - x_min) / (x_max - x_min + self.eps)

    def forward(self, x, edge_feature, pred, decoder_feature):
        tensors = {
            'x': x,
            'edge_feature': edge_feature,
            'pred': pred,
            'decoder_feature': decoder_feature,
        }
        if any(tensor.ndim != 4 for tensor in tensors.values()):
            raise ValueError('EGAPointwiseMask expects four-dimensional tensors')
        if edge_feature.shape[0] != x.shape[0] or pred.shape[0] != x.shape[0]:
            raise ValueError(
                'EGAPointwiseMask inputs must have the same batch size'
            )
        if edge_feature.shape[1] != 1 or pred.shape[1] != 1:
            raise ValueError(
                'EGAPointwiseMask expects one-channel edge_feature and prediction'
            )
        if decoder_feature.shape != x.shape:
            raise ValueError(
                'EGAPointwiseMask decoder_feature must match encoder feature shape'
            )
        if pred.shape[2:] != x.shape[2:]:
            raise ValueError(
                'EGAPointwiseMask prediction must match encoder feature size'
            )
        if any(tensor.device != x.device for tensor in tensors.values()):
            raise ValueError('EGAPointwiseMask inputs must be on the same device')
        if any(tensor.dtype != x.dtype for tensor in tensors.values()):
            raise ValueError('EGAPointwiseMask inputs must have the same dtype')

        edge_map = F.interpolate(
            edge_feature, size=x.shape[2:], mode='bilinear', align_corners=False
        )
        boundary_map = make_laplace(torch.sigmoid(pred.detach()), 1)
        edge_attention = self._normalize_spatial(torch.abs(edge_map))
        boundary_attention = self._normalize_spatial(torch.abs(boundary_map))
        mask_input = torch.cat((
            edge_attention,
            boundary_attention,
            self.decoder_project(decoder_feature),
        ), dim=1)
        agreement_mask = torch.sigmoid(self.mask_dwconv(F.gelu(
            self.mask_project(mask_input)
        )))
        return x + self.alpha * agreement_mask * self.value_project(x)


class EGAThreeCueFusion(nn.Module):
    """Fuse image-edge, prediction-boundary, and decoder masks for EGA.

    This EGA replacement preserves the shallow E1/E2 residual insertion of
    EGA v4, but makes the residual value itself from three encoder-conditioned
    cues. The image Laplacian and coarse-prediction Laplacian provide scalar
    edge masks. The decoder feature provides a C-channel semantic mask after
    DWConv -> GELU -> 1x1 projection. The three C-channel products are
    concatenated, channel-normalized, and compressed with a 1x1 fusion.
    """

    def __init__(self, channels, eps=1e-6, channelwise_alpha=False):
        super().__init__()
        if channels <= 0:
            raise ValueError('EGAThreeCueFusion channels must be positive')
        if eps <= 0:
            raise ValueError('EGAThreeCueFusion eps must be positive')

        self.channels = channels
        self.eps = eps
        self.decoder_dwconv = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, groups=channels
        )
        self.decoder_project = nn.Conv2d(channels, channels, kernel_size=1)
        self.concat_norm = LayerNorm(
            3 * channels, eps=eps, data_format='channels_first'
        )
        self.fusion_project = nn.Conv2d(3 * channels, channels, kernel_size=1)
        alpha_shape = (1, channels, 1, 1) if channelwise_alpha else ()
        # The new residual must begin as an exact identity on the skip.
        self.alpha = nn.Parameter(torch.zeros(alpha_shape))

    def _normalize_spatial(self, x):
        x_min = x.amin(dim=(2, 3), keepdim=True)
        x_max = x.amax(dim=(2, 3), keepdim=True)
        return (x - x_min) / (x_max - x_min + self.eps)

    def _three_cue_residual_input(self, x, edge_feature, pred, decoder_feature):
        tensors = {
            'x': x,
            'edge_feature': edge_feature,
            'pred': pred,
            'decoder_feature': decoder_feature,
        }
        if any(tensor.ndim != 4 for tensor in tensors.values()):
            raise ValueError('EGAThreeCueFusion expects four-dimensional tensors')
        if (edge_feature.shape[0] != x.shape[0]
                or pred.shape[0] != x.shape[0]):
            raise ValueError(
                'EGAThreeCueFusion inputs must have the same batch size'
            )
        if edge_feature.shape[1] != 1 or pred.shape[1] != 1:
            raise ValueError(
                'EGAThreeCueFusion expects one-channel edge_feature and prediction'
            )
        if decoder_feature.shape != x.shape:
            raise ValueError(
                'EGAThreeCueFusion decoder_feature must match encoder feature shape'
            )
        if pred.shape[2:] != x.shape[2:]:
            raise ValueError(
                'EGAThreeCueFusion prediction must match encoder feature size'
            )
        if any(tensor.device != x.device for tensor in tensors.values()):
            raise ValueError('EGAThreeCueFusion inputs must share one device')
        if any(tensor.dtype != x.dtype for tensor in tensors.values()):
            raise ValueError('EGAThreeCueFusion inputs must share one dtype')

        input_laplacian = F.interpolate(
            edge_feature, size=x.shape[2:], mode='bilinear', align_corners=False
        )
        prediction_laplacian = make_laplace(torch.sigmoid(pred.detach()), 1)
        input_mask = self._normalize_spatial(torch.abs(input_laplacian))
        prediction_mask = self._normalize_spatial(
            torch.abs(prediction_laplacian)
        )
        decoder_mask = self._decoder_mask(decoder_feature)

        return torch.cat((
            x * input_mask,
            x * prediction_mask,
            x * decoder_mask,
        ), dim=1)

    def _decoder_mask(self, decoder_feature):
        return torch.sigmoid(self.decoder_project(F.gelu(
            self.decoder_dwconv(decoder_feature)
        )))

    def forward(self, x, edge_feature, pred, decoder_feature):
        residual_input = self._three_cue_residual_input(
            x, edge_feature, pred, decoder_feature
        )
        residual_value = self.fusion_project(self.concat_norm(residual_input))
        return x + self.alpha * residual_value


class EGAFourCueHighEncoderFusion(EGAThreeCueFusion):
    """Three-cue EGA plus a next-deeper encoder semantic cue.

    The image-Laplacian, detached prediction-Laplacian, and decoder cues are
    inherited from :class:`EGAThreeCueFusion`. A raw next-deeper encoder
    feature is projected to the current skip width, bilinearly resized, then
    converted into a C-channel sigmoid mask by
    ``DWConv3x3 -> GELU -> PWConv1x1``. All four encoder-conditioned products
    are concatenated and fused from ``4C`` back to ``C``.
    """

    def __init__(self, channels, high_encoder_channels, eps=1e-6,
                 channelwise_alpha=False):
        super().__init__(
            channels, eps=eps, channelwise_alpha=channelwise_alpha
        )
        if high_encoder_channels <= 0:
            raise ValueError(
                'EGAFourCueHighEncoderFusion high_encoder_channels must be '
                'positive'
            )
        self.high_encoder_channels = high_encoder_channels
        self.high_encoder_project = nn.Conv2d(
            high_encoder_channels, channels, kernel_size=1
        )
        self.high_encoder_dwconv = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, groups=channels
        )
        self.high_encoder_mask_project = nn.Conv2d(
            channels, channels, kernel_size=1
        )
        # Replace the inherited three-cue fusion with a four-cue fusion.
        self.concat_norm = LayerNorm(
            4 * channels, eps=eps, data_format='channels_first'
        )
        self.fusion_project = nn.Conv2d(4 * channels, channels, kernel_size=1)

    def _high_encoder_mask(self, high_encoder_feature, target_size):
        if high_encoder_feature.ndim != 4:
            raise ValueError(
                'EGAFourCueHighEncoderFusion high_encoder_feature must be '
                'four-dimensional'
            )
        if high_encoder_feature.shape[1] != self.high_encoder_channels:
            raise ValueError(
                'EGAFourCueHighEncoderFusion high_encoder_feature has the '
                'wrong channel count'
            )
        high_encoder_feature = self.high_encoder_project(high_encoder_feature)
        high_encoder_feature = F.interpolate(
            high_encoder_feature, size=target_size, mode='bilinear',
            align_corners=False
        )
        return torch.sigmoid(self.high_encoder_mask_project(F.gelu(
            self.high_encoder_dwconv(high_encoder_feature)
        )))

    def forward(self, x, edge_feature, pred, decoder_feature,
                high_encoder_feature):
        tensors = {
            'x': x,
            'edge_feature': edge_feature,
            'pred': pred,
            'decoder_feature': decoder_feature,
            'high_encoder_feature': high_encoder_feature,
        }
        if any(tensor.ndim != 4 for tensor in tensors.values()):
            raise ValueError(
                'EGAFourCueHighEncoderFusion expects four-dimensional tensors'
            )
        if high_encoder_feature.shape[0] != x.shape[0]:
            raise ValueError(
                'EGAFourCueHighEncoderFusion inputs must have the same '
                'batch size'
            )
        if any(tensor.device != x.device for tensor in tensors.values()):
            raise ValueError(
                'EGAFourCueHighEncoderFusion inputs must share one device'
            )
        if any(tensor.dtype != x.dtype for tensor in tensors.values()):
            raise ValueError(
                'EGAFourCueHighEncoderFusion inputs must share one dtype'
            )

        three_cue_input = self._three_cue_residual_input(
            x, edge_feature, pred, decoder_feature
        )
        high_encoder_mask = self._high_encoder_mask(
            high_encoder_feature, x.shape[2:]
        )
        residual_input = torch.cat(
            (three_cue_input, x * high_encoder_mask), dim=1
        )
        residual_value = self.fusion_project(self.concat_norm(residual_input))
        return x + self.alpha * residual_value


class EGAThreeCuePWGELUDWDecoderMask(EGAThreeCueFusion):
    """Three-cue EGA with PW -> GELU -> DW decoder semantic mask.

    This is an order-only control for :class:`EGAThreeCueFusion`: the
    decoder cue changes from DWConv -> GELU -> PWConv -> sigmoid to
    PWConv -> GELU -> DWConv -> sigmoid. The Laplacian cues, three-way
    encoder modulation, concat LN, 3C-to-C fusion, and residual alpha are
    inherited without change.
    """

    def _decoder_mask(self, decoder_feature):
        return torch.sigmoid(self.decoder_dwconv(F.gelu(
            self.decoder_project(decoder_feature)
        )))


class EGAThreeCueLocalFusion(EGAThreeCueFusion):
    """Three-cue EGA with local DWConv refinement after concat/LN.

    This is a controlled extension of :class:`EGAThreeCueFusion`: all three
    cues, their masks, the channel-first normalization, and the C-channel
    residual remain unchanged. Only a DWConv3x3 -> GELU is inserted between
    the 3C-channel normalized concatenation and the final 3C -> C pointwise
    fusion.
    """

    def __init__(self, channels, eps=1e-6, channelwise_alpha=False):
        super().__init__(
            channels, eps=eps, channelwise_alpha=channelwise_alpha
        )
        fusion_channels = 3 * channels
        self.fusion_dwconv = nn.Conv2d(
            fusion_channels, fusion_channels, kernel_size=3, padding=1,
            groups=fusion_channels,
        )

    def forward(self, x, edge_feature, pred, decoder_feature):
        residual_input = self._three_cue_residual_input(
            x, edge_feature, pred, decoder_feature
        )
        residual_value = self.fusion_project(F.gelu(self.fusion_dwconv(
            self.concat_norm(residual_input)
        )))
        return x + self.alpha * residual_value


class EGAThreeCuePWDecoderLocalFusionSigmoidResidual(EGAThreeCueFusion):
    """Three-cue EGA with a pointwise decoder gate and bounded residual.

    The decoder cue is intentionally only ``PWConv -> sigmoid``. Local
    processing happens after the three encoder-conditioned cues have been
    concatenated and channel-normalized:
    ``LN(3C) -> DWConv3x3 -> GELU -> PWConv(3C, C) -> sigmoid``. The
    resulting C-channel gate is scaled by the zero-initialized, channel-wise
    residual alpha, preserving the input skip at initialization.
    """

    def __init__(self, channels, eps=1e-6, channelwise_alpha=False):
        super().__init__(
            channels, eps=eps, channelwise_alpha=channelwise_alpha
        )
        # This variant has no decoder-side spatial filter: spatial refinement
        # is performed only after the three cues have been combined.
        del self.decoder_dwconv
        fusion_channels = 3 * channels
        self.fusion_dwconv = nn.Conv2d(
            fusion_channels, fusion_channels, kernel_size=3, padding=1,
            groups=fusion_channels,
        )

    def _decoder_mask(self, decoder_feature):
        return torch.sigmoid(self.decoder_project(decoder_feature))

    def forward(self, x, edge_feature, pred, decoder_feature):
        residual_input = self._three_cue_residual_input(
            x, edge_feature, pred, decoder_feature
        )
        residual_gate = torch.sigmoid(self.fusion_project(F.gelu(
            self.fusion_dwconv(self.concat_norm(residual_input))
        )))
        return x + self.alpha * residual_gate


class EGAThreeCuePWReduceLNDepthwiseSigmoidResidual(EGAThreeCueFusion):
    """Three-cue EGA that reduces channels before local residual gating.

    The decoder cue remains ``PWConv -> sigmoid``. After the three
    encoder-conditioned cues are concatenated, they are jointly normalized
    before a pointwise projection reduces them from 3C to C. The C-channel
    result is then locally refined:
    ``LN(3C) -> PW(3C, C) -> GELU -> DWConv3x3 -> sigmoid``.
    """

    def __init__(self, channels, eps=1e-6, channelwise_alpha=False):
        super().__init__(
            channels, eps=eps, channelwise_alpha=channelwise_alpha
        )
        # The inherited concat_norm jointly normalizes all three cue groups,
        # and fusion_project performs the following 3C-to-C reduction.
        # Decoder-side spatial filtering is intentionally omitted.
        del self.decoder_dwconv
        self.reduced_dwconv = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, groups=channels
        )

    def _decoder_mask(self, decoder_feature):
        return torch.sigmoid(self.decoder_project(decoder_feature))

    def forward(self, x, edge_feature, pred, decoder_feature):
        residual_input = self._three_cue_residual_input(
            x, edge_feature, pred, decoder_feature
        )
        reduced_feature = self.fusion_project(self.concat_norm(residual_input))
        residual_gate = torch.sigmoid(self.reduced_dwconv(F.gelu(
            reduced_feature
        )))
        return x + self.alpha * residual_gate


class SizeMaskedEGAAgreement(EGAAgreement):
    """EGA v4 with a coarse-prediction mask for predicted small lesions."""

    def __init__(
            self, channels, hidden_channels=None, eps=1e-6,
            channelwise_alpha=False, direct_decoder_context=False,
            direct_skip_value=False, area_threshold=0.10):
        super().__init__(
            channels,
            hidden_channels=hidden_channels,
            eps=eps,
            channelwise_alpha=channelwise_alpha,
            direct_decoder_context=direct_decoder_context,
            direct_skip_value=direct_skip_value,
        )
        if not 0 < area_threshold < 1:
            raise ValueError('area_threshold must be in (0, 1)')
        self.area_threshold = area_threshold
        beta_shape = (1, channels, 1, 1) if channelwise_alpha else ()
        # This additional residual is an exact no-op at initialization.
        self.beta = nn.Parameter(torch.zeros(beta_shape))

    def forward(self, x, edge_feature, pred, decoder_feature, coarse_logits=None):
        agreement_mask, residual_value = self._agreement_mask_and_value(
            x, edge_feature, pred, decoder_feature
        )
        if coarse_logits is None:
            coarse_logits = pred
        if coarse_logits.ndim != 4:
            raise ValueError(
                'SizeMaskedEGAAgreement expects four-dimensional coarse logits'
            )
        if (coarse_logits.shape[0] != x.shape[0]
                or coarse_logits.shape[1] != 1):
            raise ValueError(
                'SizeMaskedEGAAgreement expects one coarse logit per image'
            )
        if coarse_logits.device != x.device or coarse_logits.dtype != x.dtype:
            raise ValueError(
                'SizeMaskedEGAAgreement inputs must share device and dtype'
            )

        detached_coarse_mask = torch.sigmoid(coarse_logits.detach())
        predicted_area = detached_coarse_mask.mean(
            dim=(1, 2, 3), keepdim=True
        )
        small_lesion_route = (predicted_area < self.area_threshold).to(x.dtype)
        size_mask = F.interpolate(
            detached_coarse_mask, size=x.shape[2:], mode='bilinear',
            align_corners=False,
        )
        return x + (
            self.alpha * agreement_mask
            + small_lesion_route * self.beta * size_mask
        ) * residual_value


class AreaAdaptiveResidualRouter(nn.Module):
    """Route a zero-initialized E1 residual from the coarse E2 prediction.

    The router estimates lesion coverage from a detached E2 logit. Its scalar
    gate is near one for a small predicted lesion and near zero for a large
    one. Consequently, the residual path can specialize to small lesions
    while the existing E1 skip remains unchanged for large lesions. No
    target-derived area or additional loss is used at training or inference.
    """

    def __init__(self, channels, area_threshold=0.10, temperature=0.02):
        super().__init__()
        if channels <= 0:
            raise ValueError('AreaAdaptiveResidualRouter channels must be positive')
        if not 0 < area_threshold < 1:
            raise ValueError(
                'AreaAdaptiveResidualRouter area_threshold must be in (0, 1)'
            )
        if temperature <= 0:
            raise ValueError(
                'AreaAdaptiveResidualRouter temperature must be positive'
            )

        self.area_threshold = area_threshold
        self.temperature = temperature
        self.value_project = nn.Conv2d(channels, channels, kernel_size=1)
        # This makes the module an exact identity at initialization.
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x, coarse_logits):
        if x.ndim != 4 or coarse_logits.ndim != 4:
            raise ValueError(
                'AreaAdaptiveResidualRouter expects four-dimensional tensors'
            )
        if x.shape[0] != coarse_logits.shape[0]:
            raise ValueError(
                'AreaAdaptiveResidualRouter inputs must share a batch size'
            )
        if coarse_logits.shape[1] != 1:
            raise ValueError(
                'AreaAdaptiveResidualRouter expects one-channel coarse logits'
            )
        if x.device != coarse_logits.device or x.dtype != coarse_logits.dtype:
            raise ValueError(
                'AreaAdaptiveResidualRouter inputs must share device and dtype'
            )

        # Stop-gradient prevents the E2 prediction from changing merely to
        # select a more favourable route. E2 still receives its usual deep
        # supervision through the existing loss.
        predicted_area = torch.sigmoid(coarse_logits.detach()).mean(
            dim=(1, 2, 3), keepdim=True
        )
        small_lesion_route = torch.sigmoid(
            (self.area_threshold - predicted_area) / self.temperature
        )
        return x + small_lesion_route * self.gamma * self.value_project(x)


class EGATwoGroupMask(nn.Module):
    """Two-group decoder-conditioned EGA mask with a projected-value residual.

    The normalized decoder feature is split into two channel groups. Each
    group combines its projected decoder context with the image-edge and
    prediction-boundary cues. The group features are fused into one spatial
    mask, which gates a pointwise-projected encoder value.
    """

    def __init__(
            self, channels, hidden_channels=None, eps=1e-6,
            channelwise_alpha=False):
        super().__init__()
        if channels <= 0 or channels % 2 != 0:
            raise ValueError(
                'EGATwoGroupMask channels must be positive and divisible by 2'
            )
        if eps <= 0:
            raise ValueError('EGATwoGroupMask eps must be positive')

        if hidden_channels is None:
            if channels % 4 != 0:
                raise ValueError(
                    'The default EGATwoGroupMask width requires channels '
                    'divisible by 4'
                )
            hidden_channels = channels // 4
        if hidden_channels <= 0 or hidden_channels > channels // 2:
            raise ValueError(
                'EGATwoGroupMask hidden_channels must be in [1, channels / 2]'
            )

        self.eps = eps
        self.group_channels = channels // 2
        self.hidden_channels = hidden_channels
        self.decoder_norm = LayerNorm(
            channels, eps=eps, data_format='channels_first'
        )
        self.decoder_projects = nn.ModuleList([
            nn.Conv2d(self.group_channels, self.hidden_channels, kernel_size=1)
            for _ in range(2)
        ])
        self.group_fusions = nn.ModuleList([
            nn.Conv2d(self.hidden_channels + 2, self.hidden_channels, kernel_size=1)
            for _ in range(2)
        ])
        self.group_refines = nn.ModuleList([
            nn.Conv2d(
                self.hidden_channels, self.hidden_channels,
                kernel_size=3, padding=1
            )
            for _ in range(2)
        ])
        self.fusion_norm = LayerNorm(
            2 * self.hidden_channels, eps=eps, data_format='channels_first'
        )
        self.mask_project = nn.Conv2d(
            2 * self.hidden_channels, 1, kernel_size=1
        )
        self.value_project = nn.Conv2d(channels, channels, kernel_size=1)
        alpha_shape = (1, channels, 1, 1) if channelwise_alpha else ()
        self.alpha = nn.Parameter(torch.zeros(alpha_shape))

    def _normalize_spatial(self, x):
        x_min = x.amin(dim=(2, 3), keepdim=True)
        x_max = x.amax(dim=(2, 3), keepdim=True)
        return (x - x_min) / (x_max - x_min + self.eps)

    def forward(self, x, edge_feature, pred, decoder_feature):
        tensors = {
            'x': x,
            'edge_feature': edge_feature,
            'pred': pred,
            'decoder_feature': decoder_feature,
        }
        if any(tensor.ndim != 4 for tensor in tensors.values()):
            raise ValueError('EGATwoGroupMask expects four-dimensional tensors')
        if edge_feature.shape[0] != x.shape[0] or pred.shape[0] != x.shape[0]:
            raise ValueError('EGATwoGroupMask inputs must have the same batch size')
        if edge_feature.shape[1] != 1 or pred.shape[1] != 1:
            raise ValueError(
                'EGATwoGroupMask expects one-channel edge_feature and prediction'
            )
        if decoder_feature.shape != x.shape:
            raise ValueError(
                'EGATwoGroupMask decoder_feature must match encoder feature shape'
            )
        if pred.shape[2:] != x.shape[2:]:
            raise ValueError(
                'EGATwoGroupMask prediction must match encoder feature size'
            )
        if any(tensor.device != x.device for tensor in tensors.values()):
            raise ValueError('EGATwoGroupMask inputs must be on the same device')
        if any(tensor.dtype != x.dtype for tensor in tensors.values()):
            raise ValueError('EGATwoGroupMask inputs must have the same dtype')

        edge_map = F.interpolate(
            edge_feature, size=x.shape[2:], mode='bilinear', align_corners=False
        )
        edge_attention = self._normalize_spatial(torch.abs(edge_map))
        boundary_attention = self._normalize_spatial(torch.abs(make_laplace(
            torch.sigmoid(pred.detach()), 1
        )))
        decoder_groups = torch.chunk(self.decoder_norm(decoder_feature), 2, dim=1)
        group_features = []
        for decoder_group, project, fusion, refine in zip(
                decoder_groups, self.decoder_projects, self.group_fusions,
                self.group_refines):
            group_input = torch.cat(
                [project(decoder_group), edge_attention, boundary_attention], dim=1
            )
            group_features.append(refine(F.gelu(fusion(group_input))))
        agreement_mask = torch.sigmoid(self.mask_project(self.fusion_norm(
            torch.cat(group_features, dim=1)
        )))
        return x + self.alpha * agreement_mask * self.value_project(x)


class EGATwoGroupEncoderDecoderPostMix(nn.Module):
    """Two-mask EGA with group-wise encoder/decoder features and post-mixing.

    The encoder skip and matching decoder feature are each LayerNormed before
    being split into two channel groups. Each decoder group is projected
    without changing its width, then combined directly with the input-image
    edge and prediction-boundary cues to make one spatial mask. The mask
    gates the normalized encoder group via an identity-initialized
    channel-wise residual. The residual groups are concatenated and
    obligatorily mixed by LayerNorm and a pointwise Conv; this post-mixer
    deliberately has no outer residual shortcut.
    """

    def __init__(self, channels, eps=1e-6, channelwise_alpha=False):
        super().__init__()
        if channels <= 0 or channels % 2 != 0:
            raise ValueError(
                'EGATwoGroupEncoderDecoderPostMix channels must be positive '
                'and divisible by 2'
            )
        if eps <= 0:
            raise ValueError('EGATwoGroupEncoderDecoderPostMix eps must be positive')

        self.eps = eps
        self.channels = channels
        self.group_channels = channels // 2
        self.encoder_norm = LayerNorm(
            channels, eps=eps, data_format='channels_first'
        )
        self.decoder_norm = LayerNorm(
            channels, eps=eps, data_format='channels_first'
        )
        self.decoder_projects = nn.ModuleList([
            nn.Conv2d(self.group_channels, self.group_channels, kernel_size=1)
            for _ in range(2)
        ])
        self.group_fusions = nn.ModuleList([
            nn.Conv2d(
                self.group_channels + 2, self.group_channels, kernel_size=1
            )
            for _ in range(2)
        ])
        self.mask_refines = nn.ModuleList([
            nn.Conv2d(self.group_channels, 1, kernel_size=3, padding=1)
            for _ in range(2)
        ])
        self.post_mix_norm = LayerNorm(
            channels, eps=eps, data_format='channels_first'
        )
        self.post_mix = nn.Conv2d(channels, channels, kernel_size=1)
        alpha_shape = (1, channels, 1, 1) if channelwise_alpha else ()
        self.alpha = nn.Parameter(torch.zeros(alpha_shape))

    def _normalize_spatial(self, x):
        x_min = x.amin(dim=(2, 3), keepdim=True)
        x_max = x.amax(dim=(2, 3), keepdim=True)
        return (x - x_min) / (x_max - x_min + self.eps)

    def forward(self, x, edge_feature, pred, decoder_feature):
        tensors = {
            'x': x,
            'edge_feature': edge_feature,
            'pred': pred,
            'decoder_feature': decoder_feature,
        }
        if any(tensor.ndim != 4 for tensor in tensors.values()):
            raise ValueError(
                'EGATwoGroupEncoderDecoderPostMix expects four-dimensional tensors'
            )
        if edge_feature.shape[0] != x.shape[0] or pred.shape[0] != x.shape[0]:
            raise ValueError(
                'EGATwoGroupEncoderDecoderPostMix inputs must have the same batch size'
            )
        if edge_feature.shape[1] != 1 or pred.shape[1] != 1:
            raise ValueError(
                'EGATwoGroupEncoderDecoderPostMix expects one-channel '
                'edge_feature and prediction'
            )
        if decoder_feature.shape != x.shape:
            raise ValueError(
                'EGATwoGroupEncoderDecoderPostMix decoder_feature must match '
                'encoder feature shape'
            )
        if x.shape[1] != self.channels:
            raise ValueError(
                'EGATwoGroupEncoderDecoderPostMix received an unexpected '
                'encoder channel count'
            )
        if pred.shape[2:] != x.shape[2:]:
            raise ValueError(
                'EGATwoGroupEncoderDecoderPostMix prediction must match '
                'encoder feature size'
            )
        if any(tensor.device != x.device for tensor in tensors.values()):
            raise ValueError(
                'EGATwoGroupEncoderDecoderPostMix inputs must be on the same device'
            )
        if any(tensor.dtype != x.dtype for tensor in tensors.values()):
            raise ValueError(
                'EGATwoGroupEncoderDecoderPostMix inputs must have the same dtype'
            )

        edge_map = F.interpolate(
            edge_feature, size=x.shape[2:], mode='bilinear', align_corners=False
        )
        edge_attention = self._normalize_spatial(torch.abs(edge_map))
        boundary_attention = self._normalize_spatial(torch.abs(make_laplace(
            torch.sigmoid(pred.detach()), 1
        )))
        encoder_groups = torch.chunk(self.encoder_norm(x), 2, dim=1)
        decoder_groups = torch.chunk(self.decoder_norm(decoder_feature), 2, dim=1)
        alpha_groups = (
            torch.chunk(self.alpha, 2, dim=1)
            if self.alpha.ndim == 4 else (self.alpha, self.alpha)
        )
        residual_groups = []
        for encoder_group, decoder_group, alpha_group, project, fusion, refine in zip(
                encoder_groups, decoder_groups, alpha_groups,
                self.decoder_projects, self.group_fusions, self.mask_refines):
            group_input = torch.cat(
                [project(decoder_group), edge_attention, boundary_attention], dim=1
            )
            mask = torch.sigmoid(refine(F.gelu(fusion(group_input))))
            residual_groups.append(
                encoder_group + alpha_group * mask * encoder_group
            )

        grouped_residual = torch.cat(residual_groups, dim=1)
        return self.post_mix(self.post_mix_norm(grouped_residual))


class EGADecoderFusion(nn.Module):
    """Direct EGA map followed by decoder/encoder fusion without GAB."""

    def __init__(self, channels, hidden_channels=None, eps=1e-6):
        super().__init__()
        if channels <= 0:
            raise ValueError('EGADecoderFusion channels must be positive')
        if eps <= 0:
            raise ValueError('EGADecoderFusion eps must be positive')
        if hidden_channels is None:
            hidden_channels = max(4, channels // 2)
        if hidden_channels <= 0:
            raise ValueError(
                'EGADecoderFusion hidden_channels must be positive'
            )

        self.eps = eps
        self.mask_fusion = nn.Conv2d(
            channels + 2, hidden_channels, kernel_size=1
        )
        self.mask_refine = nn.Conv2d(
            hidden_channels, 1, kernel_size=3, padding=1
        )
        # sigmoid(-6) is near identity while retaining a nonzero gradient.
        self.alpha_logit = nn.Parameter(torch.tensor(-6.0))

    def _normalize_spatial(self, x):
        x_min = x.amin(dim=(2, 3), keepdim=True)
        x_max = x.amax(dim=(2, 3), keepdim=True)
        return (x - x_min) / (x_max - x_min + self.eps)

    def forward(self, encoder_feature, edge_feature, pred, decoder_feature):
        tensors = {
            'encoder_feature': encoder_feature,
            'edge_feature': edge_feature,
            'pred': pred,
            'decoder_feature': decoder_feature,
        }
        if any(tensor.ndim != 4 for tensor in tensors.values()):
            raise ValueError('EGADecoderFusion expects four-dimensional inputs')
        if encoder_feature.shape != decoder_feature.shape:
            raise ValueError(
                'EGADecoderFusion encoder and decoder features must match'
            )
        if edge_feature.shape[0] != encoder_feature.shape[0]:
            raise ValueError('EGADecoderFusion inputs must share batch size')
        if edge_feature.shape[1] != 1 or pred.shape[1] != 1:
            raise ValueError(
                'EGADecoderFusion expects one-channel edge_feature and pred'
            )
        if pred.shape[2:] != encoder_feature.shape[2:]:
            raise ValueError('EGADecoderFusion pred must match feature size')
        if any(tensor.device != encoder_feature.device for tensor in tensors.values()):
            raise ValueError('EGADecoderFusion inputs must share a device')
        if any(tensor.dtype != encoder_feature.dtype for tensor in tensors.values()):
            raise ValueError('EGADecoderFusion inputs must share a dtype')

        edge_map = F.interpolate(
            edge_feature, size=encoder_feature.shape[2:], mode='bilinear',
            align_corners=False,
        )
        pred_prob = torch.sigmoid(pred.detach())
        boundary_map = make_laplace(pred_prob, 1)
        edge_attention = self._normalize_spatial(torch.abs(edge_map))
        boundary_attention = self._normalize_spatial(torch.abs(boundary_map))
        agreement_map = torch.sigmoid(self.mask_refine(F.gelu(
            self.mask_fusion(torch.cat(
                [edge_attention, boundary_attention, decoder_feature], dim=1
            ))
        )))
        alpha = torch.sigmoid(self.alpha_logit)
        return decoder_feature + encoder_feature + (
            alpha * encoder_feature * agreement_map
        )


class FourGroupDilatedFusion(nn.Module):
    """Four DW dilated branches, per-branch LayerNorm, then a 1x1 mix."""

    def __init__(self, channels, dilations=(1, 2, 5, 7)):
        super().__init__()
        if channels <= 0 or channels % 4 != 0:
            raise ValueError(
                'FourGroupDilatedFusion channels must be positive and divisible by 4'
            )
        if len(dilations) != 4 or any(dilation <= 0 for dilation in dilations):
            raise ValueError('dilations must contain four positive values')

        group_channels = channels // 4
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(
                    group_channels, group_channels, kernel_size=3,
                    padding=dilation, dilation=dilation,
                    groups=group_channels,
                ),
                LayerNorm(
                    group_channels, eps=1e-6, data_format='channels_first'
                ),
            )
            for dilation in dilations
        ])
        self.channel_mixer = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError('FourGroupDilatedFusion expects a four-dimensional input')
        if x.shape[1] != self.channel_mixer.in_channels:
            raise ValueError(
                'FourGroupDilatedFusion received an unexpected channel count'
            )
        groups = torch.chunk(x, 4, dim=1)
        return self.channel_mixer(torch.cat([
            branch(group) for branch, group in zip(self.branches, groups)
        ], dim=1))


class SafeCBAM(nn.Module):
    """CBAM whose channel bottleneck remains valid for narrow EGE stages."""

    def __init__(self, channels, reduction_ratio=16):
        super().__init__()
        hidden_channels = max(1, channels // reduction_ratio)
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=1),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3)

    def forward(self, x):
        channel_attention = torch.sigmoid(
            self.channel_mlp(F.adaptive_avg_pool2d(x, 1))
            + self.channel_mlp(F.adaptive_max_pool2d(x, 1))
        )
        x = x * channel_attention
        spatial_input = torch.cat(
            (torch.amax(x, dim=1, keepdim=True), x.mean(dim=1, keepdim=True)),
            dim=1,
        )
        return x * torch.sigmoid(self.spatial(spatial_input))


class EdgeGuidedAttentionBridge(nn.Module):
    """STAR's all-stage EGA bridge.

    The three guidance branches follow the EGA formulation: reverse
    prediction attention, prediction-boundary attention, and an input-image
    Laplacian cue.  The feature and spatial-attention heads are deliberately
    lightweight STAR adaptations:

    ``PW(3C -> C) -> DW3x3 -> BN -> GELU`` and
    ``DW3x3 -> GELU -> PW(C -> 1) -> BN -> sigmoid``.

    It returns a refined encoder skip, which replaces a GAB output rather
    than serving as an additional pre-processing step for GAB.
    """

    def __init__(self, channels):
        super().__init__()
        if channels <= 0:
            raise ValueError('EdgeGuidedAttentionBridge channels must be positive')
        self.channels = channels
        self.feature_fusion = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1),
            nn.Conv2d(
                channels, channels, kernel_size=3, padding=1, groups=channels
            ),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )
        self.attention = nn.Sequential(
            nn.Conv2d(
                channels, channels, kernel_size=3, padding=1, groups=channels
            ),
            nn.GELU(),
            nn.Conv2d(channels, 1, kernel_size=1),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.cbam = SafeCBAM(channels)

    def forward(self, edge_feature, x, pred):
        if x.ndim != 4 or edge_feature.ndim != 4 or pred.ndim != 4:
            raise ValueError(
                'EdgeGuidedAttentionBridge expects four-dimensional tensors'
            )
        if x.shape[1] != self.channels:
            raise ValueError(
                f'EdgeGuidedAttentionBridge was configured for '
                f'{self.channels} channels, but received {x.shape[1]}'
            )
        if edge_feature.shape[0] != x.shape[0] or pred.shape[0] != x.shape[0]:
            raise ValueError(
                'EdgeGuidedAttentionBridge inputs must have the same batch size'
            )
        if edge_feature.shape[1] != 1 or pred.shape[1] != 1:
            raise ValueError(
                'EdgeGuidedAttentionBridge expects one-channel edge and prediction'
            )
        if pred.shape[2:] != x.shape[2:]:
            raise ValueError(
                'EdgeGuidedAttentionBridge prediction must match skip size'
            )
        if (edge_feature.device != x.device or pred.device != x.device
                or edge_feature.dtype != x.dtype or pred.dtype != x.dtype):
            raise ValueError(
                'EdgeGuidedAttentionBridge inputs must share x device and dtype'
            )

        prediction = torch.sigmoid(pred)
        reverse_feature = x * (1.0 - prediction)
        boundary_feature = x * make_laplace(prediction, 1)
        image_edge = F.interpolate(
            edge_feature, size=x.shape[2:], mode='bilinear', align_corners=True
        )
        high_frequency_feature = x * image_edge

        fusion_feature = self.feature_fusion(torch.cat((
            reverse_feature, boundary_feature, high_frequency_feature,
        ), dim=1))
        attention_map = self.attention(fusion_feature)
        return self.cbam(fusion_feature * attention_map + x)


class ResidualChannelAttention(nn.Module):
    """Identity-initialized, CBAM-style channel attention residual.

    Average- and max-pooled channel descriptors share a two-layer MLP. The
    sigmoid gate is spatially constant but input-adaptive, while a
    zero-initialized channel-wise scale preserves the input at initialization:
    ``y = x + alpha * x * gate(x)``.
    """

    def __init__(self, channels, reduction_ratio=16):
        super().__init__()
        if channels <= 0:
            raise ValueError('ResidualChannelAttention requires channels > 0')
        if reduction_ratio <= 0:
            raise ValueError('reduction_ratio must be positive')
        hidden_channels = max(1, channels // reduction_ratio)
        self.channels = channels
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=1),
        )
        self.alpha = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(
                'ResidualChannelAttention expects a four-dimensional input'
            )
        if x.shape[1] != self.channels:
            raise ValueError(
                'ResidualChannelAttention received an unexpected channel count'
            )
        avg_descriptor = F.adaptive_avg_pool2d(x, 1)
        max_descriptor = F.adaptive_max_pool2d(x, 1)
        gate = torch.sigmoid(
            self.channel_mlp(avg_descriptor)
            + self.channel_mlp(max_descriptor)
        )
        return x + self.alpha * x * gate


class ResidualCBAM3x3Attention(nn.Module):
    """Identity-initialized residual CBAM with a local 3x3 spatial gate.

    Channel attention is the standard shared-MLP GAP/GMP branch. Its gated
    feature supplies the mean/max descriptors for a 3x3 spatial gate. The
    final residual is ``x + alpha * x * channel_gate * spatial_gate``.
    """

    def __init__(self, channels, reduction_ratio=16):
        super().__init__()
        if channels <= 0:
            raise ValueError('ResidualCBAM3x3Attention requires channels > 0')
        if reduction_ratio <= 0:
            raise ValueError('reduction_ratio must be positive')
        hidden_channels = max(1, channels // reduction_ratio)
        self.channels = channels
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=1),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=3, padding=1)
        self.alpha = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(
                'ResidualCBAM3x3Attention expects a four-dimensional input'
            )
        if x.shape[1] != self.channels:
            raise ValueError(
                'ResidualCBAM3x3Attention received an unexpected channel count'
            )
        channel_gate = torch.sigmoid(
            self.channel_mlp(F.adaptive_avg_pool2d(x, 1))
            + self.channel_mlp(F.adaptive_max_pool2d(x, 1))
        )
        channel_refined = x * channel_gate
        spatial_input = torch.cat(
            (
                torch.amax(channel_refined, dim=1, keepdim=True),
                channel_refined.mean(dim=1, keepdim=True),
            ),
            dim=1,
        )
        spatial_gate = torch.sigmoid(self.spatial(spatial_input))
        return x + self.alpha * x * channel_gate * spatial_gate


class ResidualPointwiseSpatialGate(nn.Module):
    """Identity-initialized C-to-1 spatial residual gate at the bottleneck.

    A pointwise convolution compresses all input channels to one spatial logit
    map.  Its sigmoid is shared across channels, while ``alpha`` remains
    channel-wise: ``y = x + alpha * x * sigmoid(Conv1x1(x))``.
    """

    def __init__(self, channels):
        super().__init__()
        if channels <= 0:
            raise ValueError('ResidualPointwiseSpatialGate requires channels > 0')
        self.channels = channels
        self.mask_project = nn.Conv2d(channels, 1, kernel_size=1)
        self.alpha = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(
                'ResidualPointwiseSpatialGate expects a four-dimensional input'
            )
        if x.shape[1] != self.channels:
            raise ValueError(
                'ResidualPointwiseSpatialGate received an unexpected channel count'
            )
        mask = self.mask_project(x).sigmoid()
        return x + self.alpha * x * mask


class ResidualFullWidthEMACoordinateAttention(nn.Module):
    """One-group EMA coordinate gates in an identity residual wrapper.

    This retains only EMA's directional coordinate-gate construction over
    the complete bottleneck width.  It deliberately omits the GroupNorm,
    local DWConv branch, and cross-spatial matrix products of full EMA:
    ``y = x + alpha * x * sigmoid(g_h) * sigmoid(g_w)``.
    """

    def __init__(self, channels):
        super().__init__()
        if channels <= 0:
            raise ValueError(
                'ResidualFullWidthEMACoordinateAttention requires channels > 0'
            )
        self.channels = channels
        self.coordinate_conv = nn.Conv2d(channels, channels, kernel_size=1)
        self.alpha = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(
                'ResidualFullWidthEMACoordinateAttention expects a four-dimensional input'
            )
        if x.shape[1] != self.channels:
            raise ValueError(
                'ResidualFullWidthEMACoordinateAttention received an unexpected channel count'
            )

        _, _, height, width = x.shape
        x_h = x.mean(dim=3, keepdim=True)
        x_w = x.mean(dim=2, keepdim=True).transpose(2, 3)
        coordinate_feature = self.coordinate_conv(torch.cat((x_h, x_w), dim=2))
        gate_h, gate_w = torch.split(coordinate_feature, (height, width), dim=2)
        return x + self.alpha * x * gate_h.sigmoid() * gate_w.transpose(2, 3).sigmoid()


class ResidualFullWidthEMAAttention(nn.Module):
    """Identity-initialized one-group EMA residual at the U-Net bottleneck.

    Unlike :class:`FourGroupEMAGHPA`, this block does not split channels or
    apply GHPA's output fusion.  It makes one EMA spatial mask from the full
    bottleneck width.  The regular and pre-LayerNorm variants use it as
    ``y = x + alpha * x * mask``.  The post-fusion variant instead forms
    ``z = x + alpha * mask`` and processes the whole EMA output with
    ``DWConv3x3 -> GELU -> Conv1x1``.
    """

    def __init__(self, channels, use_pre_layer_norm=False,
                 use_post_ema_dw_gelu_pw=False):
        super().__init__()
        if channels <= 0:
            raise ValueError('ResidualFullWidthEMAAttention requires channels > 0')
        self.channels = channels
        self.use_pre_layer_norm = use_pre_layer_norm
        self.use_post_ema_dw_gelu_pw = use_post_ema_dw_gelu_pw
        if use_pre_layer_norm:
            self.pre_ema_norm = LayerNorm(
                channels, eps=1e-6, data_format='channels_first'
            )
        self.coordinate_conv = nn.Conv2d(channels, channels, kernel_size=1)
        self.local_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(
                channels, channels, kernel_size=3, padding=1, groups=channels,
            ),
        )
        # This matches the per-channel GroupNorm used by the EMA branches.
        self.ema_norm = nn.GroupNorm(channels, channels)
        if use_post_ema_dw_gelu_pw:
            self.post_ema_refine = nn.Sequential(
                nn.Conv2d(
                    channels, channels, kernel_size=3, padding=1,
                    groups=channels,
                ),
                nn.GELU(),
                nn.Conv2d(channels, channels, kernel_size=1),
            )
        self.alpha = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(
                'ResidualFullWidthEMAAttention expects a four-dimensional input'
            )
        if x.shape[1] != self.channels:
            raise ValueError(
                'ResidualFullWidthEMAAttention received an unexpected channel count'
            )

        batch, channels, height, width = x.shape
        # Pre-LN affects only the signal used to construct the EMA mask.  The
        # ordinary residual carrier remains the raw bottleneck feature x.
        ema_input = self.pre_ema_norm(x) if self.use_pre_layer_norm else x
        # EMA coordinate branch: independent height and width gates are
        # generated from directional global pooling.
        x_h = ema_input.mean(dim=3, keepdim=True)
        x_w = ema_input.mean(dim=2, keepdim=True).transpose(2, 3)
        coordinate_feature = self.coordinate_conv(torch.cat((x_h, x_w), dim=2))
        gate_h, gate_w = torch.split(coordinate_feature, (height, width), dim=2)
        x1 = self.ema_norm(
            ema_input * gate_h.sigmoid() * gate_w.transpose(2, 3).sigmoid()
        )

        # Full-width local branch and the bidirectional EMA cross-spatial
        # interaction.  The result is one input-adaptive spatial mask shared
        # across channels; alpha remains channel-wise.
        x2 = self.local_conv(ema_input)
        x11 = torch.softmax(x1.mean(dim=(2, 3)).unsqueeze(1), dim=-1)
        x12 = x2.reshape(batch, channels, -1)
        x21 = torch.softmax(x2.mean(dim=(2, 3)).unsqueeze(1), dim=-1)
        x22 = x1.reshape(batch, channels, -1)
        mask = torch.sigmoid(
            torch.matmul(x11, x12).reshape(batch, 1, height, width)
            + torch.matmul(x21, x22).reshape(batch, 1, height, width)
        )
        if self.use_post_ema_dw_gelu_pw:
            # This is intentionally a full replacement of the EMA output,
            # not a residual refinement: Z = X + alpha * M; Y = f(Z).
            ema_output = x + self.alpha * mask
            return self.post_ema_refine(ema_output)
        return x + self.alpha * x * mask


class ResidualGlobalFusion(nn.Module):
    """RGF bottleneck modulation with identity initialization.

    This is the RGF operation from AULUNet: a global-average-pooled descriptor
    is channel-mixed with a 1x1 convolution, bounded by tanh, and fused back
    residually: ``y = x + x * tanh(Conv1x1(GAP(x)))``. The convolution is
    initialized to zero after the model-wide initializer runs, so this
    ablation begins as the unchanged base model while its gate remains
    trainable on the first optimizer step.
    """

    def __init__(self, channels):
        super().__init__()
        if channels <= 0:
            raise ValueError('ResidualGlobalFusion requires channels > 0')
        self.channels = channels
        self.global_projection = nn.Conv2d(channels, channels, kernel_size=1)

    def reset_identity(self):
        """Make the initial RGF gate exactly zero without freezing it."""
        nn.init.zeros_(self.global_projection.weight)
        if self.global_projection.bias is not None:
            nn.init.zeros_(self.global_projection.bias)

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(
                'ResidualGlobalFusion expects a four-dimensional input'
            )
        if x.shape[1] != self.channels:
            raise ValueError(
                'ResidualGlobalFusion received an unexpected channel count'
            )
        gate = torch.tanh(self.global_projection(F.adaptive_avg_pool2d(x, 1)))
        return x + x * gate


class ChannelSplitEGA(nn.Module):
    """Lightweight EGA with three edge cues and a fourth context branch.

    ``sequential_context`` applies residual dilated context to x4 before CBAM.
    ``post_cbam_dilation`` applies four parallel dilated groups after CBAM.
    """

    _DILATIONS = (1, 2, 5, 7)

    def __init__(self, channels, variant):
        super().__init__()
        if channels <= 0 or channels % 4 != 0:
            raise ValueError(
                'ChannelSplitEGA channels must be positive and divisible by 4'
            )
        if variant not in ('sequential_context', 'post_cbam_dilation'):
            raise ValueError(f'Unknown ChannelSplitEGA variant: {variant!r}')

        self.channels = channels
        self.group_channels = channels // 4
        self.variant = variant
        group_channels = self.group_channels

        # Normalize the common encoder feature before splitting it. The three
        # EGA maps are then applied after this normalization, so their
        # multiplicative guidance is not cancelled by per-group LayerNorm.
        self.pre_split_norm = LayerNorm(
            channels, eps=1e-6, data_format='channels_first'
        )
        # After q1..q4 are concatenated, use one GAB-style normalization
        # before the attention fusion operator.
        self.guided_fusion_norm = LayerNorm(
            channels, eps=1e-6, data_format='channels_first'
        )
        self.attention_conv = nn.Conv2d(channels, 1, kernel_size=3, padding=1)
        self.attention_bn = nn.BatchNorm2d(1)
        self.cbam = SafeCBAM(channels)

        if variant == 'sequential_context':
            self.context_convs = nn.ModuleList([
                nn.Conv2d(
                    group_channels, group_channels, kernel_size=3,
                    padding=dilation, dilation=dilation, groups=group_channels,
                )
                for dilation in self._DILATIONS
            ])
            self.context_norms = nn.ModuleList([
                LayerNorm(group_channels, eps=1e-6, data_format='channels_first')
                for _ in self._DILATIONS
            ])
            self.context_fusion_norm = LayerNorm(
                channels, eps=1e-6, data_format='channels_first'
            )
            self.context_mixer = nn.Conv2d(channels, group_channels, kernel_size=1)
        else:
            self.local_norm = LayerNorm(
                group_channels, eps=1e-6, data_format='channels_first'
            )
            self.local_dw = nn.Conv2d(
                group_channels, group_channels, kernel_size=3, padding=1,
                groups=group_channels,
            )
            self.local_project = nn.Conv2d(
                group_channels, group_channels, kernel_size=1,
            )
            # Keep the four post-CBAM groups in one normalized feature space
            # before splitting them into their dilation-specific branches.
            self.post_pre_split_norm = LayerNorm(
                channels, eps=1e-6, data_format='channels_first'
            )
            self.post_branches = nn.ModuleList([
                nn.Conv2d(
                    group_channels, group_channels, kernel_size=3,
                    padding=dilation, dilation=dilation, groups=group_channels,
                )
                for dilation in self._DILATIONS
            ])
            self.post_fusion_norm = LayerNorm(
                channels, eps=1e-6, data_format='channels_first'
            )
            self.post_mixer = nn.Conv2d(channels, channels, kernel_size=1)

    def _validate_inputs(self, encoder_feature, edge_feature, deeper_pred):
        tensors = {
            'encoder_feature': encoder_feature,
            'edge_feature': edge_feature,
            'deeper_pred': deeper_pred,
        }
        if any(tensor.ndim != 4 for tensor in tensors.values()):
            raise ValueError('ChannelSplitEGA expects four-dimensional inputs')
        if encoder_feature.shape[1] != self.channels:
            raise ValueError('ChannelSplitEGA received an unexpected channel count')
        if edge_feature.shape[1] != 1 or deeper_pred.shape[1] != 1:
            raise ValueError(
                'ChannelSplitEGA expects one-channel edge_feature and deeper_pred'
            )
        if encoder_feature.shape[2] < 3 or encoder_feature.shape[3] < 3:
            raise ValueError(
                'ChannelSplitEGA requires feature height and width of at least 3'
            )
        if any(tensor.shape[0] != encoder_feature.shape[0]
               for tensor in tensors.values()):
            raise ValueError('ChannelSplitEGA inputs must share a batch size')
        if any(tensor.device != encoder_feature.device for tensor in tensors.values()):
            raise ValueError('ChannelSplitEGA inputs must share a device')
        if any(tensor.dtype != encoder_feature.dtype for tensor in tensors.values()):
            raise ValueError('ChannelSplitEGA inputs must share a dtype')

    def _sequential_context(self, x4):
        current = x4
        outputs = []
        for conv, norm in zip(self.context_convs, self.context_norms):
            current = current + F.gelu(conv(norm(current)))
            outputs.append(current)
        context_feature = torch.cat(outputs, dim=1)
        return self.context_mixer(self.context_fusion_norm(context_feature))

    def _post_cbam_dilation(self, x):
        groups = torch.chunk(self.post_pre_split_norm(x), 4, dim=1)
        outputs = [
            branch(group)
            for branch, group in zip(self.post_branches, groups)
        ]
        dilated_feature = torch.cat(outputs, dim=1)
        return x + self.post_mixer(self.post_fusion_norm(dilated_feature))

    def forward(self, encoder_feature, edge_feature, deeper_pred):
        self._validate_inputs(encoder_feature, edge_feature, deeper_pred)
        spatial_size = encoder_feature.shape[2:]
        edge_map = F.interpolate(
            edge_feature, size=spatial_size, mode='bilinear', align_corners=False,
        )
        # Follow original EGA semantics: obtain a probability map first, then
        # resize that probability for this shallower encoder scale.
        pred_probability = F.interpolate(
            torch.sigmoid(deeper_pred), size=spatial_size,
            mode='bilinear', align_corners=False,
        )
        reverse_attention = 1 - pred_probability
        boundary_attention = make_laplace(pred_probability, 1)

        x1, x2, x3, x4 = torch.chunk(
            self.pre_split_norm(encoder_feature), 4, dim=1
        )
        if self.variant == 'sequential_context':
            q4 = self._sequential_context(x4)
        else:
            q4 = self.local_project(F.gelu(self.local_dw(self.local_norm(x4))))
        guided_groups = (
            x1 * reverse_attention,
            x2 * boundary_attention,
            x3 * edge_map,
            q4,
        )
        guided_feature = self.guided_fusion_norm(
            torch.cat(guided_groups, dim=1)
        )
        attention_map = torch.sigmoid(
            self.attention_bn(self.attention_conv(guided_feature))
        )
        output = self.cbam(encoder_feature + guided_feature * attention_map)
        if self.variant == 'post_cbam_dilation':
            output = self._post_cbam_dilation(output)
        return output


class Grouped_multi_axis_Hadamard_Product_Attention(nn.Module):
    def __init__(self, dim_in, dim_out, x=8, y=8):
        super().__init__()
        
        c_dim_in = dim_in//4
        k_size=3
        pad=(k_size-1) // 2
        
        self.params_xy = nn.Parameter(torch.Tensor(1, c_dim_in, x, y), requires_grad=True)
        nn.init.ones_(self.params_xy)
        self.conv_xy = nn.Sequential(nn.Conv2d(c_dim_in, c_dim_in, kernel_size=k_size, padding=pad, groups=c_dim_in), nn.GELU(), nn.Conv2d(c_dim_in, c_dim_in, 1))

        self.params_zx = nn.Parameter(torch.Tensor(1, 1, c_dim_in, x), requires_grad=True)
        nn.init.ones_(self.params_zx)
        self.conv_zx = nn.Sequential(nn.Conv1d(c_dim_in, c_dim_in, kernel_size=k_size, padding=pad, groups=c_dim_in), nn.GELU(), nn.Conv1d(c_dim_in, c_dim_in, 1))

        self.params_zy = nn.Parameter(torch.Tensor(1, 1, c_dim_in, y), requires_grad=True)
        nn.init.ones_(self.params_zy)
        self.conv_zy = nn.Sequential(nn.Conv1d(c_dim_in, c_dim_in, kernel_size=k_size, padding=pad, groups=c_dim_in), nn.GELU(), nn.Conv1d(c_dim_in, c_dim_in, 1))

        self.dw = nn.Sequential(
                nn.Conv2d(c_dim_in, c_dim_in, 1),
                nn.GELU(),
                nn.Conv2d(c_dim_in, c_dim_in, kernel_size=3, padding=1, groups=c_dim_in)
        )
        
        self.norm1 = LayerNorm(dim_in, eps=1e-6, data_format='channels_first')
        self.norm2 = LayerNorm(dim_in, eps=1e-6, data_format='channels_first')
        
        self.ldw = nn.Sequential(
                nn.Conv2d(dim_in, dim_in, kernel_size=3, padding=1, groups=dim_in),
                nn.GELU(),
                nn.Conv2d(dim_in, dim_out, 1),
        )
        
    def forward(self, x):
        x = self.norm1(x)
        x1, x2, x3, x4 = torch.chunk(x, 4, dim=1)
        B, C, H, W = x1.size()
        #----------xy----------#
        params_xy = self.params_xy
        x1 = x1 * self.conv_xy(F.interpolate(params_xy, size=x1.shape[2:4],mode='bilinear', align_corners=True))
        #----------zx----------#
        x2 = x2.permute(0, 3, 1, 2)
        params_zx = self.params_zx
        x2 = x2 * self.conv_zx(F.interpolate(params_zx, size=x2.shape[2:4],mode='bilinear', align_corners=True).squeeze(0)).unsqueeze(0)
        x2 = x2.permute(0, 2, 3, 1)
        #----------zy----------#
        x3 = x3.permute(0, 2, 1, 3)
        params_zy = self.params_zy
        x3 = x3 * self.conv_zy(F.interpolate(params_zy, size=x3.shape[2:4],mode='bilinear', align_corners=True).squeeze(0)).unsqueeze(0)
        x3 = x3.permute(0, 2, 1, 3)
        #----------dw----------#
        x4 = self.dw(x4)
        #----------concat----------#
        x = torch.cat([x1,x2,x3,x4],dim=1)
        #----------ldw----------#
        x = self.norm2(x)
        x = self.ldw(x)
        return x


def channel_shuffle(x, groups):
    """Deterministically exchange channels between pointwise-convolution groups."""
    if x.ndim != 4:
        raise ValueError('channel_shuffle expects a four-dimensional tensor')
    if groups <= 0 or x.shape[1] % groups != 0:
        raise ValueError(
            'channel_shuffle requires a positive group count that divides '
            f'the channel count, got groups={groups}, channels={x.shape[1]}'
        )
    batch, channels, height, width = x.shape
    channels_per_group = channels // groups
    return x.reshape(
        batch, groups, channels_per_group, height, width
    ).transpose(1, 2).contiguous().reshape(batch, channels, height, width)


class SelectiveDepthwiseFusion(nn.Module):
    """Selective-kernel replacement for Star's final local DW fusion.

    The standard Star fusion is ``DWConv3x3 -> GELU -> PWConv``.  This
    module preserves that output contract but lets every channel choose
    between a local 3x3 and a wider 5x5 depthwise receptive field. As in the
    referenced skin-lesion SK module, each Split branch is ``DWConv -> BN ->
    ReLU``. Selection is conditioned on the globally pooled, two-branch
    feature: a single dense 1x1 convolution mixes its channels into the
    branch-selection logits. One sigmoid
    gate controls the wide branch and its complement controls the local
    branch, so their channel-wise weights always sum to one.

    The selector is reset to equal 3x3/5x5 weights at initialization so both
    receptive-field branches receive equally strong optimization signals.
    """

    def __init__(self, channels, out_channels, initial_large_logit=0.0):
        super().__init__()
        if channels <= 0 or out_channels <= 0:
            raise ValueError('channels and out_channels must be positive')

        self.channels = channels
        self.initial_large_logit = initial_large_logit
        self.dw3 = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, groups=channels,
        )
        self.dw5 = nn.Conv2d(
            channels, channels, kernel_size=5, padding=2, groups=channels,
        )
        self.bn3 = nn.BatchNorm2d(channels)
        self.bn5 = nn.BatchNorm2d(channels)
        # A direct dense C -> C channel mixer replaces the selector MLP.
        # It can emit signed logits even though Split outputs are ReLUed.
        self.selector_logits = nn.Conv2d(
            channels, channels, kernel_size=1,
        )
        self.output_projection = nn.Conv2d(
            channels, out_channels, kernel_size=1,
        )

    def reset_selector_to_equal_branches(self):
        """Initialize the sigmoid gate at 0.5 for both receptive fields."""
        with torch.no_grad():
            self.selector_logits.weight.zero_()
            self.selector_logits.bias.fill_(self.initial_large_logit)

    def forward(self, x):
        # Split: match the paper's depthwise-convolution blocks before Fuse.
        local = F.relu(self.bn3(self.dw3(x)))
        wide = F.relu(self.bn5(self.dw5(x)))
        descriptor = F.adaptive_avg_pool2d(local + wide, output_size=1)
        wide_weight = torch.sigmoid(self.selector_logits(descriptor))
        local_weight = 1.0 - wide_weight
        fused = local_weight * local + wide_weight * wide
        return self.output_projection(F.gelu(fused))


class FourGroupEMAGHPA(nn.Module):
    """Grouped EMA replacement that preserves GHPA's output fusion.

    The input is split into four channel groups as in the paper GHPA. Each
    group independently creates an EMA-style, input-adaptive spatial mask:
    coordinate gates form one feature path and a pointwise -> GELU ->
    depthwise local-spatial path (3x3 by default) forms the other. The two
    paths generate
    the cross-spatial mask, which reweights the original group feature.

    By default the input is divided into GHPA's four semantic groups. The
    optional eight-group variant uses finer, independent EMA groups instead.
    The EMA modules have independent weights. Their local branch can use
    either pointwise -> GELU -> depthwise local-spatial convolution (3x3 by
    default), the reversed depthwise -> GELU -> pointwise order, or a single dense 3x3
    convolution without an activation; each group can also have an
    independent local dilation rate. Optionally, the fourth group can retain
    the paper GHPA's local pointwise -> GELU -> depthwise-3x3 branch, or use
    its learned XY prior through a separately zero-initialized residual gate.
    A shared XY prior can also be applied to the final two groups while EMA
    is applied to the first two. This hybrid can alternatively fuse paired
    EMA/Pxy groups before its final projection. The ordinary four-group EMA
    fusion can also replace its final DWConv -> GELU -> PWConv with per-group
    dilated DWConvs, post-concat LayerNorm, and a PW output projection.
    That post-fusion projection can optionally retain the input width and be
    followed by a DWConv -> GELU -> PW output-refinement sequence.
    Alternatively, a serial post-fusion mixer processes four groups from
    coarse to fine: it grows the feature width from one to four groups,
    applies a PWConv followed by a dilated DWConv at each merge, and uses
    GELU after every spatial filter without residual shortcuts.
    A residual EMA group can also project its value through an independent
    1x1 convolution before applying its EMA mask.
    Alternatively, the EMA-masked residual value can be refined with an
    independent pointwise -> GELU -> depthwise-3x3 projector before its
    residual alpha is applied.
    Alternatively, an independent 1x1 projection can replace the group
    feature throughout residual EMA: its projected feature supplies both the
    EMA mask and the residual base.
    A residual EMA group can additionally use a content-adaptive channel
    amplitude from global average pooling. Its zero-initialized pointwise
    generator begins at one, leaving the ordinary residual EMA unchanged.
    Its residual alpha can also be reduced from one value per channel to one
    zero-initialized scalar per EMA group.
    The local spatial feature already computed for EMA-mask construction can
    additionally be injected through a zero-initialized, channel-wise beta.
    This retains the residual-EMA identity at initialization while exposing
    the local ``PW -> GELU -> DW`` feature to downstream fusion.
    """

    def __init__(self, dim_in, dim_out, residual_gates=False,
                 residual_spatial_addition=False,
                 group_scalar_residual_alpha=False,
                 residual_value_projection=False,
                 masked_value_pw_gelu_dw=False,
                 dynamic_channel_residual_amplitude=False,
                 spatial_residual_alpha=False,
                 shared_spatial_residual_alpha=False,
                 pre_ema_group_projection=False,
                 pre_ema_group_pw_gelu_dw_projection=False,
                 shared_p_prior_interaction_channel_mask=False,
                 pairwise_group_projection=False,
                 pairwise_group_projection_without_norm=False,
                 pairwise_group_projection_preserve_channels=False,
                 pairwise_group_projection_post_ema_reduce=False,
                 original_x4_local_branch=False,
                 residual_pxy_last_group=False,
                 direct_pxy_last_group=False,
                 residual_shared_pxy_last_two_groups=False,
                 direct_shared_pxy_last_two_groups=False,
                 direct_shared_pxy_last_two_groups_shared_projector=False,
                 direct_shared_pxy_last_three_groups=False,
                 pooled_residual_last_group=False,
                 pooled_residual_last_group_sigmoid=False,
                 x4_local_dualpool_residual=False,
                 x4_local_dualpool_downsample_residual=False,
                 x4_multidilated_concat_branch=False,
                 pooled_residual_parallel_last_group=False,
                 paired_ema_pxy_fusion=False,
                 centered_residual_gates=False,
                 local_depthwise_first=False,
                 local_dense_conv3x3=False,
                 num_groups=4,
                 pre_ema_dilated_1257=False,
                 pre_ema_dilation_rates=None,
                 post_fusion_dilation_rates=None,
                 post_fusion_dw_gelu_pw=False,
                 serial_post_fusion_dilation_rates=None,
                 pw_gelu_dw_gelu_pw_fusion=False,
                 pw_gelu_dw_fusion=False,
                 selective_ldw_fusion=False,
                 two_group_pooled_residual_post_fusion=False,
                 post_fusion_pooled_residual_gate=False,
                 post_fusion_pooled_residual_dw_only=False,
                 shuffle_2413=False,
                 shuffle_1234_interleaved_halves=False,
                 ema_local_shuffle_dense_fusion=False,
                 ema_local_shuffle_group_output_fusion=False,
                 ema_local_pw_gelu_dw_pw_dense_fusion=False,
                 ema_local_pw_gelu_dilated_dw_1257_pw_dense_fusion=False,
                 ema_local_pw_gelu_dw_pw_dense_gelu_dw_fusion=False,
                 post_residual_group_pw=False,
                 pooled_preview_residual_gain=False,
                 local_dilation_rates=None,
                 local_kernel_size=3):
        super().__init__()
        if num_groups <= 0 or dim_in <= 0 or dim_in % num_groups != 0:
            raise ValueError(
                'FourGroupEMAGHPA requires a positive dim_in divisible by '
                'num_groups'
            )
        if (not isinstance(local_kernel_size, int)
                or local_kernel_size <= 0 or local_kernel_size % 2 == 0):
            raise ValueError(
                'local_kernel_size must be a positive odd integer'
            )
        if centered_residual_gates and not residual_gates:
            raise ValueError(
                'centered_residual_gates requires residual_gates=True'
            )
        if residual_spatial_addition and not residual_gates:
            raise ValueError(
                'residual_spatial_addition requires residual_gates=True'
            )
        if residual_spatial_addition and centered_residual_gates:
            raise ValueError(
                'residual_spatial_addition cannot be combined with '
                'centered_residual_gates'
            )
        if group_scalar_residual_alpha and not residual_gates:
            raise ValueError(
                'group_scalar_residual_alpha requires residual_gates=True'
            )
        if residual_value_projection and not residual_gates:
            raise ValueError(
                'residual_value_projection requires residual_gates=True'
            )
        if masked_value_pw_gelu_dw and not residual_gates:
            raise ValueError(
                'masked_value_pw_gelu_dw requires residual_gates=True'
            )
        if masked_value_pw_gelu_dw and residual_value_projection:
            raise ValueError(
                'masked_value_pw_gelu_dw and residual_value_projection are '
                'mutually exclusive'
            )
        if masked_value_pw_gelu_dw and centered_residual_gates:
            raise ValueError(
                'masked_value_pw_gelu_dw cannot be combined with '
                'centered_residual_gates'
            )
        if dynamic_channel_residual_amplitude and not residual_gates:
            raise ValueError(
                'dynamic_channel_residual_amplitude requires residual_gates=True'
            )
        if dynamic_channel_residual_amplitude and centered_residual_gates:
            raise ValueError(
                'dynamic_channel_residual_amplitude cannot be combined with '
                'centered_residual_gates'
            )
        if spatial_residual_alpha and not residual_gates:
            raise ValueError(
                'spatial_residual_alpha requires residual_gates=True'
            )
        if shared_spatial_residual_alpha and not residual_gates:
            raise ValueError(
                'shared_spatial_residual_alpha requires residual_gates=True'
            )
        if spatial_residual_alpha and shared_spatial_residual_alpha:
            raise ValueError(
                'spatial_residual_alpha and shared_spatial_residual_alpha '
                'are mutually exclusive'
            )
        if (group_scalar_residual_alpha
                and (spatial_residual_alpha
                     or shared_spatial_residual_alpha)):
            raise ValueError(
                'group_scalar_residual_alpha cannot be combined with a '
                'spatial residual alpha'
            )
        if residual_value_projection and centered_residual_gates:
            raise ValueError(
                'residual_value_projection cannot be combined with '
                'centered_residual_gates'
            )
        if pre_ema_group_projection and not residual_gates:
            raise ValueError(
                'pre_ema_group_projection requires residual_gates=True'
            )
        if pre_ema_group_projection and centered_residual_gates:
            raise ValueError(
                'pre_ema_group_projection cannot be combined with '
                'centered_residual_gates'
            )
        if pre_ema_group_projection and residual_value_projection:
            raise ValueError(
                'pre_ema_group_projection and residual_value_projection '
                'are mutually exclusive'
            )
        if pre_ema_group_pw_gelu_dw_projection and not residual_gates:
            raise ValueError(
                'pre_ema_group_pw_gelu_dw_projection requires '
                'residual_gates=True'
            )
        if pre_ema_group_pw_gelu_dw_projection and centered_residual_gates:
            raise ValueError(
                'pre_ema_group_pw_gelu_dw_projection cannot be combined '
                'with centered_residual_gates'
            )
        if pre_ema_group_pw_gelu_dw_projection and any((
                pre_ema_group_projection,
                residual_value_projection,
        )):
            raise ValueError(
                'pre_ema_group_pw_gelu_dw_projection cannot be combined '
                'with another pre/residual-value projection'
            )
        if shared_p_prior_interaction_channel_mask and not residual_gates:
            raise ValueError(
                'shared_p_prior_interaction_channel_mask requires '
                'residual_gates=True'
            )
        if shared_p_prior_interaction_channel_mask and num_groups != 4:
            raise ValueError(
                'shared_p_prior_interaction_channel_mask requires num_groups=4'
            )
        if shared_p_prior_interaction_channel_mask and any((
                pre_ema_group_projection,
                pre_ema_group_pw_gelu_dw_projection,
                residual_value_projection,
                masked_value_pw_gelu_dw,
                dynamic_channel_residual_amplitude,
                centered_residual_gates,
                pairwise_group_projection,
                original_x4_local_branch,
                residual_pxy_last_group,
                direct_pxy_last_group,
                residual_shared_pxy_last_two_groups,
                direct_shared_pxy_last_two_groups,
                direct_shared_pxy_last_two_groups_shared_projector,
                direct_shared_pxy_last_three_groups,
                pooled_residual_last_group,
                pooled_residual_parallel_last_group,
        )):
            raise ValueError(
                'shared_p_prior_interaction_channel_mask requires the '
                'ordinary four-group residual EMA path'
            )
        if pairwise_group_projection and num_groups != 4:
            raise ValueError(
                'pairwise_group_projection requires num_groups=4'
            )
        if pairwise_group_projection and not residual_gates:
            raise ValueError(
                'pairwise_group_projection requires residual_gates=True'
            )
        if (pairwise_group_projection_without_norm
                and not pairwise_group_projection):
            raise ValueError(
                'pairwise_group_projection_without_norm requires '
                'pairwise_group_projection=True'
            )
        if (pairwise_group_projection_preserve_channels
                and not pairwise_group_projection):
            raise ValueError(
                'pairwise_group_projection_preserve_channels requires '
                'pairwise_group_projection=True'
            )
        if (pairwise_group_projection_post_ema_reduce
                and not pairwise_group_projection_preserve_channels):
            raise ValueError(
                'pairwise_group_projection_post_ema_reduce requires '
                'pairwise_group_projection_preserve_channels=True'
            )
        if (pairwise_group_projection_preserve_channels and any((
                post_fusion_dilation_rates is not None,
                serial_post_fusion_dilation_rates is not None,
        ))):
            raise ValueError(
                'pairwise_group_projection_preserve_channels cannot be '
                'combined with a post-fusion EMA replacement'
            )
        if pairwise_group_projection and any((
                residual_value_projection,
                pre_ema_group_projection,
                pre_ema_group_pw_gelu_dw_projection,
                centered_residual_gates,
                original_x4_local_branch,
                residual_pxy_last_group,
                direct_pxy_last_group,
                residual_shared_pxy_last_two_groups,
                direct_shared_pxy_last_two_groups,
                direct_shared_pxy_last_two_groups_shared_projector,
                direct_shared_pxy_last_three_groups,
                paired_ema_pxy_fusion,
        )):
            raise ValueError(
                'pairwise_group_projection cannot be combined with another '
                'EMA group replacement variant'
            )

        if original_x4_local_branch and num_groups != 4:
            raise ValueError(
                'original_x4_local_branch requires num_groups=4'
            )
        if residual_pxy_last_group and num_groups != 4:
            raise ValueError(
                'residual_pxy_last_group requires num_groups=4'
            )
        if direct_pxy_last_group and num_groups != 4:
            raise ValueError(
                'direct_pxy_last_group requires num_groups=4'
            )
        if residual_shared_pxy_last_two_groups and num_groups != 4:
            raise ValueError(
                'residual_shared_pxy_last_two_groups requires num_groups=4'
            )
        if direct_shared_pxy_last_two_groups and num_groups != 4:
            raise ValueError(
                'direct_shared_pxy_last_two_groups requires num_groups=4'
            )
        if (direct_shared_pxy_last_two_groups_shared_projector
                and num_groups != 4):
            raise ValueError(
                'direct_shared_pxy_last_two_groups_shared_projector requires '
                'num_groups=4'
            )
        if direct_shared_pxy_last_three_groups and num_groups != 4:
            raise ValueError(
                'direct_shared_pxy_last_three_groups requires num_groups=4'
            )
        if pooled_residual_last_group and num_groups != 4:
            raise ValueError(
                'pooled_residual_last_group requires num_groups=4'
            )
        if pooled_residual_last_group and not residual_gates:
            raise ValueError(
                'pooled_residual_last_group requires residual_gates=True'
            )
        if (pooled_residual_last_group_sigmoid
                and not pooled_residual_last_group):
            raise ValueError(
                'pooled_residual_last_group_sigmoid requires '
                'pooled_residual_last_group=True'
            )
        if x4_local_dualpool_residual and num_groups != 4:
            raise ValueError(
                'x4_local_dualpool_residual requires num_groups=4'
            )
        if x4_local_dualpool_residual and not residual_gates:
            raise ValueError(
                'x4_local_dualpool_residual requires residual_gates=True '
                'for EMA groups 1--3'
            )
        if x4_local_dualpool_downsample_residual and num_groups != 4:
            raise ValueError(
                'x4_local_dualpool_downsample_residual requires num_groups=4'
            )
        if x4_local_dualpool_downsample_residual and not residual_gates:
            raise ValueError(
                'x4_local_dualpool_downsample_residual requires '
                'residual_gates=True for EMA groups 1--3'
            )
        if x4_multidilated_concat_branch and num_groups != 4:
            raise ValueError(
                'x4_multidilated_concat_branch requires num_groups=4'
            )
        if x4_multidilated_concat_branch and not residual_gates:
            raise ValueError(
                'x4_multidilated_concat_branch requires residual_gates=True '
                'for EMA groups 1--3'
            )
        if pooled_residual_parallel_last_group and num_groups != 4:
            raise ValueError(
                'pooled_residual_parallel_last_group requires num_groups=4'
            )
        if pooled_residual_parallel_last_group and not residual_gates:
            raise ValueError(
                'pooled_residual_parallel_last_group requires '
                'residual_gates=True'
            )
        if pooled_residual_parallel_last_group and centered_residual_gates:
            raise ValueError(
                'pooled_residual_parallel_last_group cannot be combined with '
                'centered_residual_gates'
            )
        if pooled_residual_last_group and pooled_residual_parallel_last_group:
            raise ValueError(
                'select either the replacement or parallel pooled residual '
                'last-group variant'
            )
        if (x4_local_dualpool_residual
                or x4_local_dualpool_downsample_residual
                or x4_multidilated_concat_branch) and any((
                pooled_residual_last_group,
                pooled_residual_parallel_last_group,
        )):
            raise ValueError(
                'x4_local_dualpool_residual cannot be combined with another '
                'pooled last-group variant'
            )
        if sum((
                original_x4_local_branch,
                residual_pxy_last_group,
                direct_pxy_last_group,
                residual_shared_pxy_last_two_groups,
                direct_shared_pxy_last_two_groups,
                direct_shared_pxy_last_two_groups_shared_projector,
                direct_shared_pxy_last_three_groups,
                pooled_residual_last_group,
                x4_local_dualpool_residual,
                x4_local_dualpool_downsample_residual,
                x4_multidilated_concat_branch,
        )) > 1:
            raise ValueError(
                'only one x4/Pxy/pooled hybrid branch can be enabled at once'
            )
        if ((residual_pxy_last_group
             or direct_pxy_last_group
             or residual_shared_pxy_last_two_groups
             or direct_shared_pxy_last_two_groups
             or direct_shared_pxy_last_two_groups_shared_projector
             or direct_shared_pxy_last_three_groups) and not residual_gates):
            raise ValueError(
                'Pxy hybrid branches require residual_gates=True for the '
                'remaining EMA groups'
            )
        if (pooled_residual_parallel_last_group and any((
                original_x4_local_branch,
                residual_pxy_last_group,
                direct_pxy_last_group,
                residual_shared_pxy_last_two_groups,
                direct_shared_pxy_last_two_groups,
                direct_shared_pxy_last_two_groups_shared_projector,
                direct_shared_pxy_last_three_groups,
        ))):
            raise ValueError(
                'pooled_residual_parallel_last_group requires all four '
                'groups to retain residual EMA'
            )
        if (paired_ema_pxy_fusion
                and not residual_shared_pxy_last_two_groups):
            raise ValueError(
                'paired_ema_pxy_fusion requires '
                'residual_shared_pxy_last_two_groups=True'
            )
        if post_fusion_dilation_rates is not None:
            if num_groups != 4:
                raise ValueError(
                    'post_fusion_dilation_rates requires num_groups=4'
                )
            if (len(post_fusion_dilation_rates) != 4
                    or any(rate < 1 for rate in post_fusion_dilation_rates)):
                raise ValueError(
                    'post_fusion_dilation_rates must contain four positive '
                    'rates'
                )
            if paired_ema_pxy_fusion:
                raise ValueError(
                    'post_fusion_dilation_rates and paired_ema_pxy_fusion '
                    'are mutually exclusive'
                )
        if post_fusion_dw_gelu_pw and post_fusion_dilation_rates is None:
            raise ValueError(
                'post_fusion_dw_gelu_pw requires '
                'post_fusion_dilation_rates'
            )
        if ((pw_gelu_dw_gelu_pw_fusion or pw_gelu_dw_fusion) and any((
                post_fusion_dilation_rates is not None,
                serial_post_fusion_dilation_rates is not None,
                paired_ema_pxy_fusion,
        ))):
            raise ValueError(
                'pointwise-first fusion cannot be combined with another '
                'post-fusion EMA replacement'
            )
        if pw_gelu_dw_gelu_pw_fusion and pw_gelu_dw_fusion:
            raise ValueError(
                'pw_gelu_dw_gelu_pw_fusion and pw_gelu_dw_fusion are mutually '
                'exclusive'
            )
        if two_group_pooled_residual_post_fusion and num_groups != 4:
            raise ValueError(
                'two_group_pooled_residual_post_fusion requires num_groups=4'
            )
        if shuffle_2413 and num_groups != 4:
            raise ValueError('shuffle_2413 requires num_groups=4')
        if shuffle_2413 and paired_ema_pxy_fusion:
            raise ValueError(
                'shuffle_2413 cannot be combined with paired_ema_pxy_fusion'
            )
        if shuffle_2413 and two_group_pooled_residual_post_fusion:
            raise ValueError(
                'shuffle_2413 cannot be combined with '
                'two_group_pooled_residual_post_fusion'
            )
        if shuffle_1234_interleaved_halves and num_groups != 4:
            raise ValueError(
                'shuffle_1234_interleaved_halves requires num_groups=4'
            )
        if shuffle_1234_interleaved_halves and dim_in % 8 != 0:
            raise ValueError(
                'shuffle_1234_interleaved_halves requires dim_in divisible '
                'by 8'
            )
        if shuffle_1234_interleaved_halves and any((
                shuffle_2413,
                paired_ema_pxy_fusion,
                two_group_pooled_residual_post_fusion,
        )):
            raise ValueError(
                'shuffle_1234_interleaved_halves cannot be combined with '
                'another group-shuffle fusion variant'
            )
        if sum((
                ema_local_shuffle_dense_fusion,
                ema_local_shuffle_group_output_fusion,
                ema_local_pw_gelu_dw_pw_dense_fusion,
                ema_local_pw_gelu_dilated_dw_1257_pw_dense_fusion,
                ema_local_pw_gelu_dw_pw_dense_gelu_dw_fusion,
        )) > 1:
            raise ValueError(
                'select only one EMA-local grouped-fusion output path'
            )
        if (ema_local_shuffle_dense_fusion
                or ema_local_shuffle_group_output_fusion
                or ema_local_pw_gelu_dw_pw_dense_fusion
                or ema_local_pw_gelu_dilated_dw_1257_pw_dense_fusion
                or ema_local_pw_gelu_dw_pw_dense_gelu_dw_fusion):
            if not residual_gates:
                raise ValueError(
                    'EMA-local shuffle fusion requires residual_gates=True'
                )
            if num_groups != 4:
                raise ValueError(
                    'EMA-local shuffle fusion requires four EMA groups'
                )
            if dim_in % 4 != 0 or dim_out % 4 != 0:
                raise ValueError(
                    'EMA-local shuffle fusion requires dim_in and '
                    'dim_out to be divisible by four'
                )
            if any((
                    original_x4_local_branch,
                    residual_pxy_last_group,
                    residual_shared_pxy_last_two_groups,
                    pooled_residual_last_group,
                    pooled_residual_parallel_last_group,
                    paired_ema_pxy_fusion,
                    pairwise_group_projection,
                    post_fusion_dilation_rates is not None,
                    serial_post_fusion_dilation_rates is not None,
                    pw_gelu_dw_gelu_pw_fusion,
                    pw_gelu_dw_fusion,
                    two_group_pooled_residual_post_fusion,
                    post_fusion_pooled_residual_gate,
                    post_fusion_pooled_residual_dw_only,
                    shuffle_2413,
                    shuffle_1234_interleaved_halves,
            )):
                raise ValueError(
                    'EMA-local shuffle fusion cannot be combined with '
                    'another EMA-group or post-fusion replacement'
                )
        if post_residual_group_pw and not residual_gates:
            raise ValueError(
                'post_residual_group_pw requires residual_gates=True'
            )
        if post_residual_group_pw and any((
                num_groups != 4,
                original_x4_local_branch,
                residual_pxy_last_group,
                residual_shared_pxy_last_two_groups,
                pooled_residual_last_group,
                pooled_residual_parallel_last_group,
                paired_ema_pxy_fusion,
                pairwise_group_projection,
                post_fusion_dilation_rates is not None,
                serial_post_fusion_dilation_rates is not None,
                pw_gelu_dw_gelu_pw_fusion,
                pw_gelu_dw_fusion,
                two_group_pooled_residual_post_fusion,
                post_fusion_pooled_residual_gate,
                post_fusion_pooled_residual_dw_only,
                shuffle_2413,
                shuffle_1234_interleaved_halves,
                ema_local_shuffle_dense_fusion,
                ema_local_shuffle_group_output_fusion,
                ema_local_pw_gelu_dw_pw_dense_fusion,
                ema_local_pw_gelu_dilated_dw_1257_pw_dense_fusion,
                ema_local_pw_gelu_dw_pw_dense_gelu_dw_fusion,
        )):
            raise ValueError(
                'post_residual_group_pw requires four independent residual '
                'EMA groups with Star\'s ordinary fusion'
            )
        if (two_group_pooled_residual_post_fusion
                and not residual_gates):
            raise ValueError(
                'two_group_pooled_residual_post_fusion requires '
                'residual_gates=True'
            )
        if (two_group_pooled_residual_post_fusion and any((
                post_fusion_dilation_rates is not None,
                serial_post_fusion_dilation_rates is not None,
                pw_gelu_dw_gelu_pw_fusion,
                pw_gelu_dw_fusion,
                paired_ema_pxy_fusion,
                pairwise_group_projection_preserve_channels,
        ))):
            raise ValueError(
                'two_group_pooled_residual_post_fusion cannot be combined '
                'with another post-fusion EMA replacement'
            )
        if post_fusion_pooled_residual_gate and num_groups != 4:
            raise ValueError(
                'post_fusion_pooled_residual_gate requires num_groups=4'
            )
        if post_fusion_pooled_residual_gate and not residual_gates:
            raise ValueError(
                'post_fusion_pooled_residual_gate requires residual_gates=True'
            )
        if (post_fusion_pooled_residual_gate
                and post_fusion_pooled_residual_dw_only):
            raise ValueError(
                'select only one post-fusion pooled residual mask variant'
            )
        if post_fusion_pooled_residual_gate and any((
                post_fusion_dilation_rates is not None,
                serial_post_fusion_dilation_rates is not None,
                pw_gelu_dw_gelu_pw_fusion,
                pw_gelu_dw_fusion,
                two_group_pooled_residual_post_fusion,
                paired_ema_pxy_fusion,
                pairwise_group_projection_preserve_channels,
        )):
            raise ValueError(
                'post_fusion_pooled_residual_gate cannot be combined with '
                'another post-fusion EMA replacement'
            )
        if post_fusion_pooled_residual_dw_only and num_groups != 4:
            raise ValueError(
                'post_fusion_pooled_residual_dw_only requires num_groups=4'
            )
        if post_fusion_pooled_residual_dw_only and not residual_gates:
            raise ValueError(
                'post_fusion_pooled_residual_dw_only requires '
                'residual_gates=True'
            )
        if post_fusion_pooled_residual_dw_only and any((
                post_fusion_dilation_rates is not None,
                serial_post_fusion_dilation_rates is not None,
                pw_gelu_dw_gelu_pw_fusion,
                pw_gelu_dw_fusion,
                two_group_pooled_residual_post_fusion,
                paired_ema_pxy_fusion,
                pairwise_group_projection_preserve_channels,
        )):
            raise ValueError(
                'post_fusion_pooled_residual_dw_only cannot be combined '
                'with another post-fusion EMA replacement'
            )
        if serial_post_fusion_dilation_rates is not None:
            if num_groups != 4:
                raise ValueError(
                    'serial_post_fusion_dilation_rates requires num_groups=4'
                )
            if (len(serial_post_fusion_dilation_rates) != 4
                    or any(rate < 1
                           for rate in serial_post_fusion_dilation_rates)):
                raise ValueError(
                    'serial_post_fusion_dilation_rates must contain four '
                    'positive rates'
                )
            if paired_ema_pxy_fusion:
                raise ValueError(
                    'serial_post_fusion_dilation_rates and '
                    'paired_ema_pxy_fusion are mutually exclusive'
                )
            if post_fusion_dilation_rates is not None:
                raise ValueError(
                    'serial_post_fusion_dilation_rates and '
                    'post_fusion_dilation_rates are mutually exclusive'
                )
        if ((pre_ema_dilated_1257 or pre_ema_dilation_rates is not None)
                and num_groups != 4):
            raise ValueError(
                'the pre-EMA dilated adapter requires num_groups=4'
            )

        base_group_channels = dim_in // num_groups
        ema_group_channels = (
            2 * base_group_channels
            if pairwise_group_projection_preserve_channels
            else base_group_channels
        )
        self.base_group_channels = base_group_channels
        self.group_channels = ema_group_channels
        group_channels = ema_group_channels
        self.num_groups = num_groups
        self.residual_gates = residual_gates
        self.residual_spatial_addition = residual_spatial_addition
        self.group_scalar_residual_alpha = group_scalar_residual_alpha
        self.residual_value_projection = residual_value_projection
        self.masked_value_pw_gelu_dw = masked_value_pw_gelu_dw
        self.dynamic_channel_residual_amplitude = (
            dynamic_channel_residual_amplitude
        )
        self.spatial_residual_alpha = spatial_residual_alpha
        self.shared_spatial_residual_alpha = shared_spatial_residual_alpha
        self.pre_ema_group_projection = pre_ema_group_projection
        self.pre_ema_group_pw_gelu_dw_projection = (
            pre_ema_group_pw_gelu_dw_projection
        )
        self.shared_p_prior_interaction_channel_mask = (
            shared_p_prior_interaction_channel_mask
        )
        self.pairwise_group_projection = pairwise_group_projection
        self.pairwise_group_projection_without_norm = (
            pairwise_group_projection_without_norm
        )
        self.pairwise_group_projection_preserve_channels = (
            pairwise_group_projection_preserve_channels
        )
        self.pairwise_group_projection_post_ema_reduce = (
            pairwise_group_projection_post_ema_reduce
        )
        self.centered_residual_gates = centered_residual_gates
        self.original_x4_local_branch = original_x4_local_branch
        self.residual_pxy_last_group = residual_pxy_last_group
        self.direct_pxy_last_group = direct_pxy_last_group
        self.residual_shared_pxy_last_two_groups = (
            residual_shared_pxy_last_two_groups
        )
        self.direct_shared_pxy_last_two_groups = (
            direct_shared_pxy_last_two_groups
        )
        self.direct_shared_pxy_last_two_groups_shared_projector = (
            direct_shared_pxy_last_two_groups_shared_projector
        )
        self.direct_shared_pxy_last_three_groups = (
            direct_shared_pxy_last_three_groups
        )
        self.pooled_residual_last_group = pooled_residual_last_group
        self.pooled_residual_last_group_sigmoid = (
            pooled_residual_last_group_sigmoid
        )
        self.x4_local_dualpool_residual = x4_local_dualpool_residual
        self.x4_local_dualpool_downsample_residual = (
            x4_local_dualpool_downsample_residual
        )
        self.x4_multidilated_concat_branch = x4_multidilated_concat_branch
        self.pooled_residual_parallel_last_group = (
            pooled_residual_parallel_last_group
        )
        self.paired_ema_pxy_fusion = paired_ema_pxy_fusion
        self.local_depthwise_first = local_depthwise_first
        self.local_dense_conv3x3 = local_dense_conv3x3
        self.pre_ema_dilated_1257 = pre_ema_dilated_1257
        self.post_fusion_dilation_rates = (
            None if post_fusion_dilation_rates is None
            else tuple(post_fusion_dilation_rates)
        )
        self.post_fusion_dw_gelu_pw = post_fusion_dw_gelu_pw
        self.serial_post_fusion_dilation_rates = (
            None if serial_post_fusion_dilation_rates is None
            else tuple(serial_post_fusion_dilation_rates)
        )
        self.pw_gelu_dw_gelu_pw_fusion = pw_gelu_dw_gelu_pw_fusion
        self.pw_gelu_dw_fusion = pw_gelu_dw_fusion
        self.selective_ldw_fusion = selective_ldw_fusion
        self.two_group_pooled_residual_post_fusion = (
            two_group_pooled_residual_post_fusion
        )
        self.shuffle_2413 = shuffle_2413
        self.shuffle_1234_interleaved_halves = (
            shuffle_1234_interleaved_halves
        )
        self.ema_local_shuffle_dense_fusion = ema_local_shuffle_dense_fusion
        self.ema_local_shuffle_group_output_fusion = (
            ema_local_shuffle_group_output_fusion
        )
        self.ema_local_pw_gelu_dw_pw_dense_fusion = (
            ema_local_pw_gelu_dw_pw_dense_fusion
        )
        self.ema_local_pw_gelu_dilated_dw_1257_pw_dense_fusion = (
            ema_local_pw_gelu_dilated_dw_1257_pw_dense_fusion
        )
        self.ema_local_pw_gelu_dw_pw_dense_gelu_dw_fusion = (
            ema_local_pw_gelu_dw_pw_dense_gelu_dw_fusion
        )
        self.post_residual_group_pw = post_residual_group_pw
        self.pooled_preview_residual_gain = pooled_preview_residual_gain
        self.post_fusion_pooled_residual_gate = (
            post_fusion_pooled_residual_gate
        )
        self.post_fusion_pooled_residual_dw_only = (
            post_fusion_pooled_residual_dw_only
        )
        if local_dense_conv3x3 and local_depthwise_first:
            raise ValueError(
                'local_dense_conv3x3 and local_depthwise_first are '
                'mutually exclusive'
            )
        if pooled_preview_residual_gain and not residual_gates:
            raise ValueError(
                'pooled_preview_residual_gain requires residual_gates=True'
            )
        if local_dense_conv3x3 and local_kernel_size != 3:
            raise ValueError(
                'local_dense_conv3x3 requires local_kernel_size=3; '
                'the configurable local kernel applies to depthwise EMA paths'
            )
        if selective_ldw_fusion and any((
                post_fusion_dilation_rates is not None,
                serial_post_fusion_dilation_rates is not None,
                pw_gelu_dw_gelu_pw_fusion,
                pw_gelu_dw_fusion,
                two_group_pooled_residual_post_fusion,
                post_fusion_pooled_residual_gate,
                post_fusion_pooled_residual_dw_only,
        )):
            raise ValueError(
                'selective_ldw_fusion cannot be combined with another '
                'post-fusion replacement'
            )
        self.num_pxy_groups = (
            3 if direct_shared_pxy_last_three_groups
            else 2 if (residual_shared_pxy_last_two_groups
                       or direct_shared_pxy_last_two_groups
                       or direct_shared_pxy_last_two_groups_shared_projector)
            else 1 if (residual_pxy_last_group or direct_pxy_last_group) else 0
        )
        self.num_ema_groups = (
            num_groups - 1 if original_x4_local_branch
            else num_groups - self.num_pxy_groups
            - int(
                pooled_residual_last_group
                or x4_local_dualpool_residual
                or x4_local_dualpool_downsample_residual
                or x4_multidilated_concat_branch
            )
        )
        if local_dilation_rates is None:
            local_dilation_rates = (1,) * self.num_ema_groups
        if (len(local_dilation_rates) != self.num_ema_groups
                or any(rate < 1 for rate in local_dilation_rates)):
            raise ValueError(
                'local_dilation_rates must contain one positive rate per '
                'EMA group'
            )
        self.local_dilation_rates = tuple(local_dilation_rates)
        self.local_kernel_size = local_kernel_size
        if pre_ema_dilated_1257 and pre_ema_dilation_rates is not None:
            raise ValueError(
                'pre_ema_dilated_1257 and pre_ema_dilation_rates are '
                'mutually exclusive'
            )
        if pre_ema_dilated_1257:
            pre_ema_dilation_rates = (1, 2, 5, 7)
        elif pre_ema_dilation_rates is not None:
            if (len(pre_ema_dilation_rates) != 4
                    or any(rate < 1 for rate in pre_ema_dilation_rates)):
                raise ValueError(
                    'pre_ema_dilation_rates must contain four positive rates'
                )
        self.pre_ema_dilation_rates = (
            None if pre_ema_dilation_rates is None
            else tuple(pre_ema_dilation_rates)
        )
        if self.pre_ema_dilation_rates is not None:
            # A fixed multi-scale adapter before EMA: normalize, apply one
            # depthwise spatial filter per quarter of the channels, then mix
            # the four scales back together. There is deliberately no GELU
            # between the dilated convolutions and the pointwise projection.
            self.pre_ema_norm1 = LayerNorm(
                dim_in, eps=1e-6, data_format='channels_first'
            )
            self.pre_ema_dilated_convs = nn.ModuleList([
                nn.Conv2d(
                    base_group_channels, base_group_channels, kernel_size=3,
                    padding=dilation, dilation=dilation,
                    groups=base_group_channels,
                )
                for dilation in self.pre_ema_dilation_rates
            ])
            self.pre_ema_norm2 = LayerNorm(
                dim_in, eps=1e-6, data_format='channels_first'
            )
            self.pre_ema_projection = nn.Conv2d(
                dim_in, dim_in, kernel_size=1
            )
        self.norm1 = LayerNorm(dim_in, eps=1e-6, data_format='channels_first')
        self.coordinate_convs = nn.ModuleList([
            nn.Conv2d(ema_group_channels, ema_group_channels, kernel_size=1)
            for _ in range(self.num_ema_groups)
        ])
        def make_local_branch(dilation):
            local_padding = dilation * (self.local_kernel_size // 2)
            if self.local_dense_conv3x3:
                # Deliberately no following activation: this is the direct
                # dense-Conv3x3 ablation of the PW -> GELU -> DW projector.
                return nn.Conv2d(
                    ema_group_channels, ema_group_channels,
                    kernel_size=self.local_kernel_size,
                    padding=local_padding, dilation=dilation,
                )
            if self.local_depthwise_first:
                return nn.Sequential(
                    nn.Conv2d(
                        ema_group_channels, ema_group_channels,
                        kernel_size=self.local_kernel_size,
                        padding=local_padding, dilation=dilation,
                        groups=ema_group_channels,
                    ),
                    nn.GELU(),
                    nn.Conv2d(ema_group_channels, ema_group_channels, kernel_size=1),
                )
            return nn.Sequential(
                nn.Conv2d(ema_group_channels, ema_group_channels, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(
                    ema_group_channels, ema_group_channels,
                    kernel_size=self.local_kernel_size,
                    padding=local_padding, dilation=dilation,
                    groups=ema_group_channels,
                ),
            )

        self.local_convs = nn.ModuleList([
            make_local_branch(dilation)
            for dilation in self.local_dilation_rates
        ])
        # GroupNorm(d, d) is the normalization used by official EMA code.
        self.ema_norms = nn.ModuleList([
            nn.GroupNorm(ema_group_channels, ema_group_channels)
            for _ in range(self.num_ema_groups)
        ])
        if self.original_x4_local_branch:
            # This is structurally identical to paper GHPA's ``dw`` branch.
            # It deliberately bypasses EMA and residual alpha.
            self.x4_dw = nn.Sequential(
                nn.Conv2d(group_channels, group_channels, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(
                    group_channels, group_channels, kernel_size=3, padding=1,
                    groups=group_channels,
                ),
            )
        if self.num_pxy_groups:
            # GHPA's learned XY spatial prior. The direct variant applies it
            # as Yi = Xi * Pxy; residual variants retain their zero-init beta.
            self.params_xy = nn.Parameter(
                torch.ones(1, group_channels, 8, 8)
            )
            if (self.direct_shared_pxy_last_two_groups
                    or self.direct_shared_pxy_last_three_groups):
                # Only Pxy is shared. Each direct-Pxy group owns a separate
                # GHPA-style DW -> GELU -> PW projector.
                self.direct_shared_pxy_projectors = nn.ModuleList([
                    nn.Sequential(
                        nn.Conv2d(
                            group_channels, group_channels, kernel_size=3,
                            padding=1, groups=group_channels,
                        ),
                        nn.GELU(),
                        nn.Conv2d(
                            group_channels, group_channels, kernel_size=1),
                    )
                    for _ in range(self.num_pxy_groups)
                ])
            else:
                self.conv_xy = nn.Sequential(
                    nn.Conv2d(
                        group_channels, group_channels, kernel_size=3,
                        padding=1, groups=group_channels,
                    ),
                    nn.GELU(),
                    nn.Conv2d(group_channels, group_channels, kernel_size=1),
                )
            if not (self.direct_pxy_last_group
                    or self.direct_shared_pxy_last_two_groups
                    or self.direct_shared_pxy_last_two_groups_shared_projector
                    or self.direct_shared_pxy_last_three_groups):
                beta_shape = (
                    (self.num_pxy_groups, group_channels, 1, 1)
                    if self.residual_shared_pxy_last_two_groups
                    else (group_channels, 1, 1)
                )
                self.pxy_residual_beta = nn.Parameter(torch.zeros(beta_shape))
        if self.pooled_residual_last_group:
            # The final group keeps its high-resolution value, but obtains a
            # low-frequency spatial modulation from AvgPool -> PW -> GELU ->
            # DW. beta starts at zero, matching Star's identity initialization.
            self.pooled_last_group_projector = nn.Sequential(
                nn.Conv2d(group_channels, group_channels, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(
                    group_channels, group_channels, kernel_size=3, padding=1,
                    groups=group_channels,
                ),
            )
            self.pooled_last_group_beta = nn.Parameter(
                torch.zeros(group_channels, 1, 1)
            )
        if self.x4_local_dualpool_residual:
            # Groups 1--3 retain residual EMA. Group 4 instead forms the
            # paper-style local value Z, then obtains a channel-wise spatial
            # residual from parallel max/average pooled context.
            self.x4_local_value = nn.Sequential(
                nn.Conv2d(group_channels, group_channels, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(
                    group_channels, group_channels, kernel_size=3,
                    padding=1, groups=group_channels,
                ),
            )
            self.x4_dualpool_norm = LayerNorm(
                2 * group_channels, eps=1e-6, data_format='channels_first'
            )
            self.x4_dualpool_projection = nn.Conv2d(
                2 * group_channels, group_channels, kernel_size=1
            )
            self.x4_dualpool_dw = nn.Conv2d(
                group_channels, group_channels, kernel_size=3, padding=1,
                groups=group_channels,
            )
            # alpha=0 makes this branch exactly the three-EMA plus x4-local
            # baseline, while allowing every x4 channel to learn its own
            # dual-pool residual strength.
            self.x4_dualpool_alpha = nn.Parameter(
                torch.zeros(group_channels, 1, 1)
            )
        if self.x4_local_dualpool_downsample_residual:
            # Add a learned third half-resolution mask cue alongside the
            # fixed max- and average-pooled views of x4.
            self.x4_local_value = nn.Sequential(
                nn.Conv2d(group_channels, group_channels, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(
                    group_channels, group_channels, kernel_size=3,
                    padding=1, groups=group_channels,
                ),
            )
            self.x4_dualpool_downsample = nn.Sequential(
                nn.Conv2d(group_channels, group_channels, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(
                    group_channels, group_channels, kernel_size=3, stride=2,
                    padding=1, groups=group_channels,
                ),
            )
            self.x4_dualpool_norm = LayerNorm(
                3 * group_channels, eps=1e-6, data_format='channels_first'
            )
            self.x4_dualpool_projection = nn.Conv2d(
                3 * group_channels, group_channels, kernel_size=1
            )
            self.x4_dualpool_dw = nn.Conv2d(
                group_channels, group_channels, kernel_size=3, padding=1,
                groups=group_channels,
            )
            self.x4_dualpool_alpha = nn.Parameter(
                torch.zeros(group_channels, 1, 1)
            )
        if self.x4_multidilated_concat_branch:
            # Preserve each receptive field until channel mixing, so the
            # pointwise projection can learn a distinct use for r=1/2/5/7.
            self.x4_multidilated_convs = nn.ModuleList([
                nn.Conv2d(
                    group_channels, group_channels, kernel_size=3,
                    padding=dilation, dilation=dilation, groups=group_channels,
                )
                for dilation in (1, 2, 5, 7)
            ])
            self.x4_multidilated_norm = LayerNorm(
                4 * group_channels, eps=1e-6, data_format='channels_first'
            )
            self.x4_multidilated_projection = nn.Conv2d(
                4 * group_channels, group_channels, kernel_size=1
            )
        if self.residual_gates:
            # alpha[i] is dedicated to EMA group i and begins at the exact
            # identity. It is normally channel-wise, but the scalar ablation
            # shares one alpha across every channel of a group. In centered
            # mode it is the unconstrained gamma in tanh(gamma), keeping the
            # resulting modulation scale in (0, 2).
            # In the x4-local hybrid, only x1/x2/x3 are EMA groups.
            #
            # The spatial ablation learns a smooth 4x4 calibration grid for
            # every group/channel. It is bilinearly resized at runtime, so
            # the same formulation is valid at the H/8, H/16, and H/32 EMA
            # stages without tying a parameter to the input image size.
            if self.shared_spatial_residual_alpha:
                # One stage-level prior is shared by all EMA groups. Its
                # DWConv -> GELU -> PWConv generator is registered after the
                # pre-existing EMA/fusion modules below, preserving their
                # seeded initialization in an ablation comparison.
                self.shared_residual_alpha_prior = nn.Parameter(
                    torch.zeros(1, ema_group_channels, 8, 8)
                )
            else:
                if self.group_scalar_residual_alpha:
                    alpha_shape = (self.num_ema_groups, 1, 1, 1)
                elif self.spatial_residual_alpha:
                    alpha_shape = (
                        self.num_ema_groups, ema_group_channels, 4, 4
                    )
                else:
                    alpha_shape = (
                        self.num_ema_groups, ema_group_channels, 1, 1
                    )
                self.residual_alpha = nn.Parameter(
                    torch.zeros(alpha_shape)
                )
            if self.residual_spatial_addition:
                # The local spatial EMA branch is already evaluated to form
                # the mask. beta starts at zero, hence Yi == Xi at startup
                # (the usual residual alpha also starts at zero).
                self.local_feature_beta = nn.Parameter(torch.zeros(
                    self.num_ema_groups, ema_group_channels, 1, 1
                ))
        if self.paired_ema_pxy_fusion:
            pair_channels = dim_in // 2
            self.pair_norms = nn.ModuleList([
                LayerNorm(pair_channels, eps=1e-6, data_format='channels_first')
                for _ in range(2)
            ])
            self.pair_projections = nn.ModuleList([
                nn.Conv2d(pair_channels, pair_channels, kernel_size=1)
                for _ in range(2)
            ])
            self.paired_fusion = nn.Sequential(
                nn.Conv2d(dim_in, dim_out, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(
                    dim_out, dim_out, kernel_size=3, padding=1,
                    groups=dim_out,
                ),
            )
        elif (self.ema_local_pw_gelu_dw_pw_dense_fusion
              or self.ema_local_pw_gelu_dilated_dw_1257_pw_dense_fusion
              or self.ema_local_pw_gelu_dw_pw_dense_gelu_dw_fusion):
            # No-shuffle controls: retain independent local group processing
            # through a final group-wise PWConv. The dilated control assigns
            # rates (1, 2, 5, 7) to the groups in their EMA order.
            dilation_rates = (
                (1, 2, 5, 7)
                if self.ema_local_pw_gelu_dilated_dw_1257_pw_dense_fusion
                else (1, 1, 1, 1)
            )
            self.ema_local_shuffle_refiners = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(
                        group_channels, group_channels, kernel_size=1,
                    ),
                    nn.GELU(),
                    nn.Conv2d(
                        group_channels, group_channels, kernel_size=3,
                        padding=dilation, dilation=dilation,
                        groups=group_channels,
                    ),
                    nn.Conv2d(
                        group_channels, group_channels, kernel_size=1,
                    ),
                )
                for dilation in dilation_rates
            ])
            self.ema_local_shuffle_norm = LayerNorm(
                dim_in, eps=1e-6, data_format='channels_first'
            )
            if self.ema_local_pw_gelu_dw_pw_dense_gelu_dw_fusion:
                self.ema_local_shuffle_output_projection = nn.Sequential(
                    nn.Conv2d(dim_in, dim_out, kernel_size=1),
                    nn.GELU(),
                    nn.Conv2d(
                        dim_out, dim_out, kernel_size=3, padding=1,
                        groups=dim_out,
                    ),
                )
            else:
                self.ema_local_shuffle_output_projection = nn.Conv2d(
                    dim_in, dim_out, kernel_size=1,
                )
        elif (self.ema_local_shuffle_dense_fusion
              or self.ema_local_shuffle_group_output_fusion):
            # Refine each residual-EMA group while preserving its semantic
            # channel partition.  The groups are shuffled only after this
            # local PW -> GELU -> DW refinement, then a grouped pointwise
            # mixer exchanges information across the original EMA groups.
            self.ema_local_shuffle_refiners = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(
                        group_channels, group_channels, kernel_size=1,
                    ),
                    nn.GELU(),
                    nn.Conv2d(
                        group_channels, group_channels, kernel_size=3,
                        padding=1, groups=group_channels,
                    ),
                )
                for _ in range(4)
            ])
            output_channels = (
                dim_in if self.ema_local_shuffle_dense_fusion else dim_out
            )
            self.ema_local_shuffle_group_mixer = nn.Conv2d(
                dim_in, output_channels, kernel_size=1, groups=4,
            )
            self.ema_local_shuffle_norm = LayerNorm(
                output_channels, eps=1e-6, data_format='channels_first'
            )
            if self.ema_local_shuffle_dense_fusion:
                self.ema_local_shuffle_output_projection = nn.Conv2d(
                    dim_in, dim_out, kernel_size=1,
                )
        else:
            fusion_channels = (
                2 * dim_in
                if (self.pairwise_group_projection_preserve_channels
                    and not self.pairwise_group_projection_post_ema_reduce)
                else dim_in
            )
            self.norm2 = LayerNorm(
                fusion_channels, eps=1e-6, data_format='channels_first'
            )
            if self.selective_ldw_fusion:
                # Identical 3x3/5x5 selective-kernel fusion at every Star
                # GHPA stage. ``norm2`` remains Star's post-concat fusion
                # normalization; each SK Split branch additionally has its
                # own BatchNorm before ReLU, matching the lesion SK paper.
                self.ldw = SelectiveDepthwiseFusion(
                    fusion_channels, dim_out,
                )
            elif self.two_group_pooled_residual_post_fusion:
                # ``norm2`` is the only post-concat normalization. Its four
                # original EMA groups are then reordered as (2, 4, 1, 3)
                # before they are merged into the local and pooled branches.
                half_channels = dim_in // 2
                self.two_group_local_branch = nn.Sequential(
                    nn.Conv2d(half_channels, half_channels, kernel_size=1),
                    nn.GELU(),
                    nn.Conv2d(
                        half_channels, half_channels, kernel_size=3,
                        padding=1, groups=half_channels,
                    ),
                )
                self.two_group_pooled_mask_branch = nn.Sequential(
                    nn.Conv2d(
                        half_channels, half_channels, kernel_size=3,
                        padding=1, groups=half_channels,
                    ),
                    nn.GELU(),
                    nn.Conv2d(half_channels, half_channels, kernel_size=1),
                )
                # This alpha belongs to the pooled post-fusion path, not to
                # one of the four EMA groups. Zero initialization gives
                # R = Z2 at the start of training.
                self.two_group_pooled_residual_alpha = nn.Parameter(
                    torch.zeros(1, half_channels, 1, 1)
                )
                self.two_group_output_projection = nn.Conv2d(
                    dim_in, dim_out, kernel_size=1
                )
            elif self.serial_post_fusion_dilation_rates is not None:
                # Grow the fused feature from one to four EMA groups. At
                # every merge, PWConv mixes the accumulated and incoming
                # group, DWConv adds the stage's receptive field, and GELU
                # selects its response. There is deliberately no residual
                # shortcut around these serial post-fusion steps.
                serial_widths = tuple(
                    group_channels * index for index in range(1, 5)
                )
                self.serial_post_fusion_norms = nn.ModuleList([
                    LayerNorm(
                        width, eps=1e-6, data_format='channels_first'
                    )
                    for width in serial_widths
                ])
                self.serial_post_fusion_dilated_convs = nn.ModuleList([
                    nn.Conv2d(
                        width, width, kernel_size=3, padding=dilation,
                        dilation=dilation, groups=width,
                    )
                    for width, dilation in zip(
                        serial_widths,
                        self.serial_post_fusion_dilation_rates,
                    )
                ])
                self.serial_post_fusion_projections = nn.ModuleList([
                    nn.Conv2d(width, width, kernel_size=1)
                    for width in serial_widths[1:]
                ])
                self.serial_post_fusion_output_projection = nn.Conv2d(
                    dim_in, dim_out, kernel_size=1
                )
            elif self.post_fusion_dilation_rates is not None:
                # After the usual concat/LN, retain the four semantic EMA
                # groups while assigning them separate spatial receptive
                # fields. No GELU is inserted between these DWConvs and the
                # final pointwise fusion.
                self.post_fusion_dilated_convs = nn.ModuleList([
                    nn.Conv2d(
                        group_channels, group_channels, kernel_size=3,
                        padding=dilation, dilation=dilation,
                        groups=group_channels,
                    )
                    for dilation in self.post_fusion_dilation_rates
                ])
                self.post_fusion_norm = LayerNorm(
                    dim_in, eps=1e-6, data_format='channels_first'
                )
                self.post_fusion_projection = nn.Conv2d(
                    dim_in,
                    dim_in if self.post_fusion_dw_gelu_pw else dim_out,
                    kernel_size=1,
                )
                if self.post_fusion_dw_gelu_pw:
                    # The first pointwise Conv only mixes the four dilation
                    # scales. The final pointwise Conv alone changes C_in to
                    # C_out after local refinement.
                    self.post_fusion_refinement = nn.Sequential(
                        nn.Conv2d(
                            dim_in, dim_in, kernel_size=3, padding=1,
                            groups=dim_in,
                        ),
                        nn.GELU(),
                        nn.Conv2d(dim_in, dim_out, kernel_size=1),
                    )
            elif self.pw_gelu_dw_gelu_pw_fusion:
                # Mix the four EMA groups before spatial refinement.  PW1
                # preserves width; PW2 alone maps C_in to C_out.
                self.ldw = nn.Sequential(
                    nn.Conv2d(fusion_channels, fusion_channels, kernel_size=1),
                    nn.GELU(),
                    nn.Conv2d(
                        fusion_channels, fusion_channels, kernel_size=3,
                        padding=1, groups=fusion_channels,
                    ),
                    nn.GELU(),
                    nn.Conv2d(fusion_channels, dim_out, kernel_size=1),
                )
            elif self.pw_gelu_dw_fusion:
                # Minimal pointwise-first fusion: the pointwise projection
                # mixes groups and changes width before GELU and output-space
                # DWConv refinement.
                self.ldw = nn.Sequential(
                    nn.Conv2d(fusion_channels, dim_out, kernel_size=1),
                    nn.GELU(),
                    nn.Conv2d(
                        dim_out, dim_out, kernel_size=3,
                        padding=1, groups=dim_out,
                    ),
                )
            else:
                self.ldw = nn.Sequential(
                    nn.Conv2d(
                        fusion_channels, fusion_channels,
                        kernel_size=3, padding=1,
                        groups=fusion_channels,
                    ),
                    nn.GELU(),
                    nn.Conv2d(fusion_channels, dim_out, kernel_size=1),
                )

        if (self.post_fusion_pooled_residual_gate
                or self.post_fusion_pooled_residual_dw_only):
            # Keep star's ordinary concat/LN/DW/GELU/PW fusion as Z, then
            # derive a half-resolution, channel-wise spatial mask from Z.
            # Registering this after the baseline fusion preserves the
            # initialization sequence of all pre-existing star parameters.
            if self.post_fusion_pooled_residual_dw_only:
                # DW-only control: every output channel creates its own
                # half-resolution spatial-mask logit with no channel mixing.
                self.post_fusion_pooled_mask_branch = nn.Conv2d(
                    dim_out, dim_out, kernel_size=3, padding=1,
                    groups=dim_out,
                )
            else:
                self.post_fusion_pooled_mask_branch = nn.Sequential(
                    nn.Conv2d(
                        dim_out, dim_out, kernel_size=3, padding=1,
                        groups=dim_out,
                    ),
                    nn.GELU(),
                    nn.Conv2d(dim_out, dim_out, kernel_size=1),
                )
            self.post_fusion_pooled_residual_alpha = nn.Parameter(
                torch.zeros(1, dim_out, 1, 1)
            )

        if self.residual_value_projection:
            # Register this new branch after every pre-existing EMA module.
            # ``EGEUNet`` initializes a replacement in a forked RNG stream;
            # placing it last preserves the seeded initialization of all
            # shared EMA and fusion parameters versus the residual baseline.
            self.residual_value_convs = nn.ModuleList([
                nn.Conv2d(group_channels, group_channels, kernel_size=1)
                for _ in range(self.num_ema_groups)
            ])
        if self.masked_value_pw_gelu_dw:
            # This value path runs after EMA masking: Rg =
            # DWConv3x3(GELU(PWConv1x1(Xg * Mg))). Register it after the
            # baseline EMA/fusion modules so their seeded initialization is
            # unchanged for a fair ablation comparison.
            self.masked_value_convs = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(group_channels, group_channels, kernel_size=1),
                    nn.GELU(),
                    nn.Conv2d(
                        group_channels, group_channels, kernel_size=3,
                        padding=1, groups=group_channels,
                    ),
                )
                for _ in range(self.num_ema_groups)
            ])
        if self.dynamic_channel_residual_amplitude:
            # c_g(X_g) = 2 * sigmoid(PW(GAP(X_g))). The generator is reset
            # to zero after model-wide initialization so c_g starts at one.
            # It is registered after baseline EMA modules to keep their
            # seeded initialization aligned with the residual-EMA reference.
            self.dynamic_channel_amplitude_convs = nn.ModuleList([
                nn.Conv2d(group_channels, group_channels, kernel_size=1)
                for _ in range(self.num_ema_groups)
            ])
            self.reset_dynamic_channel_residual_amplitudes()
        if self.pre_ema_group_projection:
            # This PWConv defines the EMA group's feature itself: it is used
            # both to form the mask and as the residual base. Register it
            # last so all pre-existing EMA/fusion tensors retain their
            # seeded initialization for a fair ablation.
            self.pre_ema_group_projections = nn.ModuleList([
                nn.Conv2d(group_channels, group_channels, kernel_size=1)
                for _ in range(self.num_ema_groups)
            ])
        if self.pre_ema_group_pw_gelu_dw_projection:
            # This projector defines the feature seen by both EMA branches
            # and by the residual base: Zi = DWConv(GELU(PWConv(Xi))).
            # It is distinct from EMA's internal local branch, which only
            # contributes to the mask computation.
            self.pre_ema_group_pw_gelu_dw_projectors = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(group_channels, group_channels, kernel_size=1),
                    nn.GELU(),
                    nn.Conv2d(
                        group_channels, group_channels, kernel_size=3,
                        padding=1, groups=group_channels,
                    ),
                )
                for _ in range(self.num_ema_groups)
            ])
        if self.pairwise_group_projection:
            # Form overlapping pair groups (x1,x2), (x2,x3), (x3,x4), and
            # (x1,x4). Each pair is optionally normalized and then projected
            # from 2g to g (or kept at 2g) before residual EMA.
            #
            # These modules are registered last so the width-preserving
            # variant retains the seeded target-EMA weights. Their Conv2d
            # weights use the project's He-normal fan-out initializer.
            if not self.pairwise_group_projection_without_norm:
                self.pair_norms = nn.ModuleList([
                    LayerNorm(
                    2 * base_group_channels, eps=1e-6,
                        data_format='channels_first',
                    )
                    for _ in range(4)
                ])
            self.pair_projections = nn.ModuleList([
                nn.Conv2d(
                    2 * base_group_channels, ema_group_channels, kernel_size=1
                )
                for _ in range(4)
            ])
            # ``EGEUNet._init_weights`` applies the same initialization when
            # this block is part of the full model. Initialize explicitly as
            # well so a standalone FourGroupEMAGHPA obeys the same contract.
            for projection in self.pair_projections:
                nn.init.kaiming_normal_(
                    projection.weight, mode='fan_out', nonlinearity='relu'
                )
                if projection.bias is not None:
                    nn.init.zeros_(projection.bias)
            if self.pairwise_group_projection_post_ema_reduce:
                # EMA sees the full 2g-channel mixed pair. Each independent
                # 1x1 projection then restores g channels, so concatenation
                # returns to C and uses Star's ordinary ldw fusion unchanged.
                self.post_ema_pair_reductions = nn.ModuleList([
                    nn.Conv2d(
                        ema_group_channels, base_group_channels, kernel_size=1
                    )
                    for _ in range(4)
                ])
                for projection in self.post_ema_pair_reductions:
                    nn.init.kaiming_normal_(
                        projection.weight, mode='fan_out', nonlinearity='relu'
                    )
                    if projection.bias is not None:
                        nn.init.zeros_(projection.bias)

        if self.shared_spatial_residual_alpha:
            # Generate one Cg x 8 x 8 alpha prior for the whole stage, then
            # share its resized version across all four content-adaptive EMA
            # masks. Zero biases plus the zero prior retain exact residual
            # identity even when this block is instantiated standalone.
            self.shared_residual_alpha_generator = nn.Sequential(
                nn.Conv2d(
                    ema_group_channels, ema_group_channels, kernel_size=3,
                    padding=1, groups=ema_group_channels,
                ),
                nn.GELU(),
                nn.Conv2d(
                    ema_group_channels, ema_group_channels, kernel_size=1,
                ),
            )
            for module in self.shared_residual_alpha_generator.modules():
                if isinstance(module, nn.Conv2d) and module.bias is not None:
                    nn.init.zeros_(module.bias)

        if self.pooled_residual_parallel_last_group:
            # Register the additive context branch after the complete Star
            # block. This keeps Star's seeded EMA and fusion initialization
            # unchanged; beta=0 then makes the new path an exact no-op.
            self.pooled_parallel_last_group_projector = nn.Sequential(
                nn.Conv2d(group_channels, group_channels, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(
                    group_channels, group_channels, kernel_size=3, padding=1,
                    groups=group_channels,
                ),
            )
            self.pooled_parallel_last_group_beta = nn.Parameter(
                torch.zeros(group_channels, 1, 1)
            )
        if self.post_residual_group_pw:
            # One independent 1x1 projection per semantic EMA group. This
            # deliberately follows Yi = Xi + alpha_i * Xi * Mi, so it mixes
            # channels only after residual attention and before global fusion.
            self.post_residual_group_mixers = nn.ModuleList([
                nn.Conv2d(group_channels, group_channels, kernel_size=1)
                for _ in range(self.num_ema_groups)
            ])

        if self.shared_p_prior_interaction_channel_mask:
            # One learned P is shared by all four EMA groups in this GHPA
            # block. Each group has its own DW -> GELU -> PW projector,
            # normalization, and (g + 2) -> g interaction-mask mixer.
            # Register these after Star's existing modules so the baseline
            # initialization sequence remains unchanged for this ablation.
            self.shared_p_prior = nn.Parameter(
                torch.ones(1, group_channels, 8, 8)
            )
            self.shared_p_prior_projectors = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(
                        group_channels, group_channels, kernel_size=3,
                        padding=1, groups=group_channels,
                    ),
                    nn.GELU(),
                    nn.Conv2d(group_channels, group_channels, kernel_size=1),
                )
                for _ in range(self.num_ema_groups)
            ])
            self.shared_p_prior_mask_norms = nn.ModuleList([
                LayerNorm(
                    group_channels + 2, eps=1e-6,
                    data_format='channels_first',
                )
                for _ in range(self.num_ema_groups)
            ])
            self.shared_p_prior_mask_mixers = nn.ModuleList([
                nn.Conv2d(
                    group_channels + 2, group_channels, kernel_size=1
                )
                for _ in range(self.num_ema_groups)
            ])

        if self.pooled_preview_residual_gain:
            # A shared coarse lesion preview is made before the EMA channel
            # split. It only modulates residual strength; the EMA mask itself
            # is retained unchanged. Register this branch last so the seeded
            # initialization of every pre-existing Star tensor is preserved.
            self.preview_pool = nn.AvgPool2d(kernel_size=2, stride=2)
            self.preview_dw = nn.Conv2d(
                dim_in, dim_in, kernel_size=3, padding=1, groups=dim_in,
            )
            self.preview_head = nn.Conv2d(dim_in, 1, kernel_size=1)
            # One zero-initialized scalar per EMA group gives an exact Star
            # residual at initialization: 1 + tanh(0) * (2Q - 1) == 1.
            self.preview_lambda = nn.Parameter(torch.zeros(self.num_ema_groups))
            self.last_preview_logits = None

    def _ema_mask(self, x, coordinate_conv, local_conv, ema_norm,
                  group_index, return_local_feature=False):
        """Return one EMA mask, optionally with its reused local feature."""
        batch, channels, height, width = x.shape

        # Directional global pooling and the EMA coordinate branch.
        x_h = x.mean(dim=3, keepdim=True)                 # B, Cg, H, 1
        x_w = x.mean(dim=2, keepdim=True).transpose(2, 3) # B, Cg, W, 1
        hw = coordinate_conv(torch.cat((x_h, x_w), dim=2))
        gate_h, gate_w = torch.split(hw, (height, width), dim=2)
        x1 = ema_norm(
            x * gate_h.sigmoid() * gate_w.transpose(2, 3).sigmoid()
        )

        # Lightweight local EMA branch replacing EMA's dense 3x3 Conv.
        x2 = local_conv(x)

        x11 = torch.softmax(x1.mean(dim=(2, 3)).unsqueeze(1), dim=-1)
        x12 = x2.reshape(batch, channels, -1)
        x21 = torch.softmax(x2.mean(dim=(2, 3)).unsqueeze(1), dim=-1)
        x22 = x1.reshape(batch, channels, -1)
        interaction_1 = torch.matmul(x11, x12).reshape(
            batch, 1, height, width
        )
        interaction_2 = torch.matmul(x21, x22).reshape(
            batch, 1, height, width
        )
        if not self.shared_p_prior_interaction_channel_mask:
            mask = (interaction_1 + interaction_2).sigmoid()
            return (mask, x2) if return_local_feature else mask

        # P is shared only as the source prior. The projector below is
        # group-specific, so each EMA group obtains its own Fi.
        prior_feature = self.shared_p_prior_projectors[group_index](
            self.shared_p_prior
        )
        prior_feature = F.interpolate(
            prior_feature, size=(height, width), mode='bilinear',
            align_corners=False,
        ).expand(batch, -1, -1, -1)
        mask_input = torch.cat(
            (interaction_1, interaction_2, prior_feature), dim=1
        )
        mask = self.shared_p_prior_mask_mixers[group_index](
            self.shared_p_prior_mask_norms[group_index](mask_input)
        ).sigmoid()
        return (mask, x2) if return_local_feature else mask

    def reset_dynamic_channel_residual_amplitudes(self):
        """Make every adaptive EMA channel amplitude exactly one."""
        if not self.dynamic_channel_residual_amplitude:
            return
        for conv in self.dynamic_channel_amplitude_convs:
            nn.init.zeros_(conv.weight)
            if conv.bias is not None:
                nn.init.zeros_(conv.bias)

    def forward(self, x):
        preview = None
        if self.pooled_preview_residual_gain:
            preview_logits = self.preview_head(F.gelu(self.preview_dw(
                self.preview_pool(x)
            )))
            self.last_preview_logits = preview_logits
            preview = F.interpolate(
                torch.sigmoid(preview_logits), size=x.shape[-2:],
                mode='bilinear', align_corners=False,
            )
        if self.pre_ema_dilation_rates is not None:
            pre_groups = torch.chunk(self.pre_ema_norm1(x), 4, dim=1)
            pre_filtered = [
                conv(group)
                for group, conv in zip(pre_groups, self.pre_ema_dilated_convs)
            ]
            x = self.pre_ema_projection(
                self.pre_ema_norm2(torch.cat(pre_filtered, dim=1))
            )
        normalized = self.norm1(x)
        groups = torch.chunk(normalized, self.num_groups, dim=1)
        if self.pairwise_group_projection:
            pair_indices = ((0, 1), (1, 2), (2, 3), (0, 3))
            pair_groups = tuple(
                torch.cat((groups[left], groups[right]), dim=1)
                for left, right in pair_indices
            )
            if self.pairwise_group_projection_without_norm:
                groups = tuple(
                    projection(pair_group)
                    for pair_group, projection in zip(
                        pair_groups, self.pair_projections,
                    )
                )
            else:
                groups = tuple(
                    projection(norm(pair_group))
                    for pair_group, norm, projection in zip(
                        pair_groups, self.pair_norms, self.pair_projections,
                    )
                )
        shared_pxy = None
        if self.residual_shared_pxy_last_two_groups:
            # Both residual-Pxy groups have the same shape, so compute their
            # shared learned spatial prior once rather than once per group.
            shared_pxy = self.conv_xy(F.interpolate(
                self.params_xy, size=groups[0].shape[2:], mode='bilinear',
                align_corners=True,
            ))
        elif (self.direct_shared_pxy_last_two_groups
                or self.direct_shared_pxy_last_three_groups):
            # Resize one shared Pxy once, then let each group-specific
            # projector form its own direct spatial modulation.
            shared_prior = F.interpolate(
                self.params_xy, size=groups[0].shape[2:], mode='bilinear',
                align_corners=True,
            )
            shared_pxy = tuple(
                projector(shared_prior)
                for projector in self.direct_shared_pxy_projectors
            )
        elif self.direct_shared_pxy_last_two_groups_shared_projector:
            # Both direct-Pxy groups intentionally receive the exact same
            # learned modulation from their shared Pxy and projector.
            shared_pxy = self.conv_xy(F.interpolate(
                self.params_xy, size=groups[0].shape[2:], mode='bilinear',
                align_corners=True,
            ))
        shared_residual_alpha = None
        if self.residual_gates and self.shared_spatial_residual_alpha:
            shared_residual_alpha = F.interpolate(
                self.shared_residual_alpha_generator(
                    self.shared_residual_alpha_prior
                ),
                size=groups[0].shape[-2:], mode='bilinear',
                align_corners=False,
            )
        reweighted_groups = []
        for group_index, group in enumerate(groups):
            if (self.original_x4_local_branch
                    and group_index == self.num_groups - 1):
                reweighted_groups.append(self.x4_dw(group))
                continue
            if (self.residual_pxy_last_group
                    and group_index == self.num_groups - 1):
                pxy = self.conv_xy(F.interpolate(
                    self.params_xy, size=group.shape[2:], mode='bilinear',
                    align_corners=True,
                ))
                reweighted_groups.append(
                    group + self.pxy_residual_beta * group * pxy
                )
                continue
            if (self.direct_pxy_last_group
                    and group_index == self.num_groups - 1):
                pxy = self.conv_xy(F.interpolate(
                    self.params_xy, size=group.shape[2:], mode='bilinear',
                    align_corners=True,
                ))
                # Exact GHPA-style XY modulation: no sigmoid, alpha, beta,
                # or identity residual around the learned spatial prior.
                reweighted_groups.append(group * pxy)
                continue
            if (self.direct_shared_pxy_last_two_groups
                    and group_index >= self.num_ema_groups):
                # The source Pxy is shared, but each direct-Pxy group uses
                # its own projector. Neither has a residual/beta path.
                pxy = shared_pxy[group_index - self.num_ema_groups]
                reweighted_groups.append(group * pxy)
                continue
            if (self.direct_shared_pxy_last_two_groups_shared_projector
                    and group_index >= self.num_ema_groups):
                reweighted_groups.append(group * shared_pxy)
                continue
            if (self.direct_shared_pxy_last_three_groups
                    and group_index >= self.num_ema_groups):
                # One Pxy prior feeds three independent direct-Pxy
                # projectors; none of these groups has a residual/beta path.
                pxy = shared_pxy[group_index - self.num_ema_groups]
                reweighted_groups.append(group * pxy)
                continue
            if (self.residual_shared_pxy_last_two_groups
                    and group_index >= self.num_ema_groups):
                beta = self.pxy_residual_beta[
                    group_index - self.num_ema_groups
                ]
                reweighted_groups.append(group + beta * group * shared_pxy)
                continue
            if (self.pooled_residual_last_group
                    and group_index == self.num_groups - 1):
                pooled_group = F.avg_pool2d(group, kernel_size=2, stride=2)
                pooled_modulation = F.interpolate(
                    self.pooled_last_group_projector(pooled_group),
                    size=group.shape[-2:], mode='bilinear', align_corners=False,
                )
                if self.pooled_residual_last_group_sigmoid:
                    pooled_modulation = torch.sigmoid(pooled_modulation)
                reweighted_groups.append(
                    group + self.pooled_last_group_beta * group * pooled_modulation
                )
                continue
            if (self.x4_local_dualpool_residual
                    and group_index == self.num_groups - 1):
                z = self.x4_local_value(group)
                pooled = torch.cat((
                    F.max_pool2d(group, kernel_size=2, stride=2),
                    F.avg_pool2d(group, kernel_size=2, stride=2),
                ), dim=1)
                mask_logits = self.x4_dualpool_dw(F.gelu(
                    self.x4_dualpool_projection(self.x4_dualpool_norm(pooled))
                ))
                mask = torch.sigmoid(F.interpolate(
                    mask_logits, size=group.shape[-2:], mode='bilinear',
                    align_corners=False,
                ))
                reweighted_groups.append(
                    z + self.x4_dualpool_alpha * group * mask
                )
                continue
            if (self.x4_local_dualpool_downsample_residual
                    and group_index == self.num_groups - 1):
                z = self.x4_local_value(group)
                pooled = torch.cat((
                    F.max_pool2d(
                        group, kernel_size=2, stride=2, ceil_mode=True
                    ),
                    F.avg_pool2d(
                        group, kernel_size=2, stride=2, ceil_mode=True
                    ),
                    self.x4_dualpool_downsample(group),
                ), dim=1)
                mask_logits = self.x4_dualpool_dw(F.gelu(
                    self.x4_dualpool_projection(self.x4_dualpool_norm(pooled))
                ))
                mask = torch.sigmoid(F.interpolate(
                    mask_logits, size=group.shape[-2:], mode='bilinear',
                    align_corners=False,
                ))
                reweighted_groups.append(
                    z + self.x4_dualpool_alpha * group * mask
                )
                continue
            if (self.x4_multidilated_concat_branch
                    and group_index == self.num_groups - 1):
                dilated_features = [
                    conv(group) for conv in self.x4_multidilated_convs
                ]
                reweighted_groups.append(self.x4_multidilated_projection(
                    self.x4_multidilated_norm(torch.cat(dilated_features, dim=1))
                ))
                continue
            coordinate_conv = self.coordinate_convs[group_index]
            local_conv = self.local_convs[group_index]
            ema_norm = self.ema_norms[group_index]
            if self.pre_ema_group_projection:
                ema_group = self.pre_ema_group_projections[group_index](group)
            elif self.pre_ema_group_pw_gelu_dw_projection:
                ema_group = self.pre_ema_group_pw_gelu_dw_projectors[
                    group_index
                ](group)
            else:
                ema_group = group
            mask_result = self._ema_mask(
                ema_group, coordinate_conv, local_conv, ema_norm, group_index,
                return_local_feature=self.residual_spatial_addition,
            )
            if self.residual_spatial_addition:
                mask, local_feature = mask_result
            else:
                mask = mask_result
            # As in official EMA, the mask reweights the EMA input feature,
            # not either intermediate feature path. Here that input is the
            # pre-projected group when pre_ema_group_projection is enabled.
            masked_group = ema_group * mask
            if self.residual_gates:
                if self.shared_spatial_residual_alpha:
                    alpha = shared_residual_alpha
                else:
                    alpha = self.residual_alpha[group_index]
                if self.spatial_residual_alpha:
                    alpha = F.interpolate(
                        alpha.unsqueeze(0), size=group.shape[-2:],
                        mode='bilinear', align_corners=False,
                    )
                if self.centered_residual_gates:
                    # masked_group = group * M. Therefore this is exactly
                    # group + tanh(alpha) * group * (2 * M - 1): high-mask
                    # locations are boosted and low-mask locations suppressed.
                    contrastive_group = 2 * masked_group - group
                    reweighted_groups.append(
                        group + alpha.tanh() * contrastive_group
                    )
                else:
                    if self.masked_value_pw_gelu_dw:
                        residual_value = self.masked_value_convs[group_index](
                            masked_group
                        )
                    elif self.residual_value_projection:
                        residual_value = self.residual_value_convs[group_index](
                            group
                        )
                    else:
                        residual_value = masked_group
                    if self.residual_value_projection:
                        residual_value = residual_value * mask
                    if self.dynamic_channel_residual_amplitude:
                        channel_amplitude = 2 * torch.sigmoid(
                            self.dynamic_channel_amplitude_convs[group_index](
                                F.adaptive_avg_pool2d(ema_group, output_size=1)
                            )
                        )
                        residual_value = residual_value * channel_amplitude
                    residual_base = (
                        ema_group if (
                            self.pre_ema_group_projection
                            or self.pre_ema_group_pw_gelu_dw_projection
                        ) else group
                    )
                    if self.pooled_preview_residual_gain:
                        preview_gain = 1.0 + torch.tanh(
                            self.preview_lambda[group_index]
                        ) * (2.0 * preview - 1.0)
                        residual_value = residual_value * preview_gain
                    reweighted_group = residual_base + alpha * residual_value
                    if self.residual_spatial_addition:
                        reweighted_group = reweighted_group + (
                            self.local_feature_beta[group_index] * local_feature
                        )
                    if (self.pooled_residual_parallel_last_group
                            and group_index == self.num_groups - 1):
                        pooled_group = F.avg_pool2d(
                            group, kernel_size=2, stride=2
                        )
                        pooled_modulation = F.interpolate(
                            self.pooled_parallel_last_group_projector(
                                pooled_group
                            ),
                            size=group.shape[-2:], mode='bilinear',
                            align_corners=False,
                        )
                        pooled_modulation = torch.sigmoid(pooled_modulation)
                        reweighted_group = reweighted_group + (
                            self.pooled_parallel_last_group_beta
                            * group * pooled_modulation
                        )
                    reweighted_groups.append(reweighted_group)
            else:
                reweighted_groups.append(masked_group)
        if self.pairwise_group_projection_post_ema_reduce:
            reweighted_groups = [
                projection(group)
                for group, projection in zip(
                    reweighted_groups, self.post_ema_pair_reductions,
                )
            ]
        if self.post_residual_group_pw:
            reweighted_groups = [
                mixer(group)
                for group, mixer in zip(
                    reweighted_groups, self.post_residual_group_mixers
                )
            ]
        if self.paired_ema_pxy_fusion:
            # Pair every EMA group with one shared-Pxy group: (x1, x3) and
            # (x2, x4). Each pair is locally mixed before global fusion.
            paired_features = []
            for ema_index, (norm, projection) in enumerate(
                    zip(self.pair_norms, self.pair_projections)):
                pair = torch.cat((
                    reweighted_groups[ema_index],
                    reweighted_groups[self.num_ema_groups + ema_index],
                ), dim=1)
                paired_features.append(projection(norm(pair)))
            return self.paired_fusion(torch.cat(paired_features, dim=1))
        if (self.ema_local_shuffle_dense_fusion
                or self.ema_local_shuffle_group_output_fusion
                or self.ema_local_pw_gelu_dw_pw_dense_fusion
                or self.ema_local_pw_gelu_dilated_dw_1257_pw_dense_fusion
                or self.ema_local_pw_gelu_dw_pw_dense_gelu_dw_fusion):
            local_groups = [
                refiner(group)
                for group, refiner in zip(
                    reweighted_groups, self.ema_local_shuffle_refiners,
                )
            ]
            local_feature = torch.cat(local_groups, dim=1)
            if (self.ema_local_pw_gelu_dw_pw_dense_fusion
                    or self.ema_local_pw_gelu_dilated_dw_1257_pw_dense_fusion
                    or self.ema_local_pw_gelu_dw_pw_dense_gelu_dw_fusion):
                normalized = self.ema_local_shuffle_norm(local_feature)
                return self.ema_local_shuffle_output_projection(normalized)
            shuffled = channel_shuffle(local_feature, groups=4)
            mixed = self.ema_local_shuffle_group_mixer(shuffled)
            normalized = self.ema_local_shuffle_norm(mixed)
            if self.ema_local_shuffle_dense_fusion:
                return self.ema_local_shuffle_output_projection(normalized)
            return normalized
        # This preserves the original group order (1, 2, 3, 4), then
        # interleaves its two channel halves as (1a, 2a, 3a, 4a,
        # 1b, 2b, 3b, 4b) before Star's ordinary post-concat fusion.
        if self.shuffle_1234_interleaved_halves:
            split_groups = [torch.chunk(group, 2, dim=1)
                            for group in reweighted_groups]
            fusion_groups = tuple(group[0] for group in split_groups) + tuple(
                group[1] for group in split_groups
            )
        elif self.shuffle_2413:
            fusion_groups = (
                reweighted_groups[1], reweighted_groups[3],
                reweighted_groups[0], reweighted_groups[2],
            )
        else:
            fusion_groups = reweighted_groups
        fused = self.norm2(torch.cat(fusion_groups, dim=1))
        if self.two_group_pooled_residual_post_fusion:
            # Form the channel shuffle (2, 4, 1, 3) without an extra
            # pointwise mix: Z1 = [Y2, Y4] and Z2 = [Y1, Y3].  Because every
            # group has C/4 channels, both branches have C/2 channels.
            group_1, group_2, group_3, group_4 = torch.chunk(fused, 4, dim=1)
            local_group = torch.cat((group_2, group_4), dim=1)
            pooled_group = torch.cat((group_1, group_3), dim=1)
            local_feature = self.two_group_local_branch(local_group)
            pooled_feature = F.avg_pool2d(
                pooled_group, kernel_size=2, stride=2
            )
            pooled_mask = torch.sigmoid(F.interpolate(
                self.two_group_pooled_mask_branch(pooled_feature),
                size=pooled_group.shape[-2:], mode='bilinear',
                align_corners=False,
            ))
            pooled_residual = (
                pooled_group
                + self.two_group_pooled_residual_alpha
                * pooled_group * pooled_mask
            )
            return self.two_group_output_projection(torch.cat(
                (local_feature, pooled_residual), dim=1
            ))
        if self.serial_post_fusion_dilation_rates is not None:
            fusion_groups = torch.chunk(fused, 4, dim=1)
            serial_feature = F.gelu(
                self.serial_post_fusion_dilated_convs[0](
                    self.serial_post_fusion_norms[0](fusion_groups[0])
                )
            )
            for group, norm, projection, dilated_conv in zip(
                    fusion_groups[1:],
                    self.serial_post_fusion_norms[1:],
                    self.serial_post_fusion_projections,
                    self.serial_post_fusion_dilated_convs[1:]):
                serial_feature = F.gelu(dilated_conv(projection(norm(
                    torch.cat((serial_feature, group), dim=1)
                ))))
            return self.serial_post_fusion_output_projection(serial_feature)
        if self.post_fusion_dilation_rates is not None:
            fusion_groups = torch.chunk(fused, 4, dim=1)
            dilated_groups = [
                conv(group)
                for group, conv in zip(
                    fusion_groups, self.post_fusion_dilated_convs
                )
            ]
            post_fused = self.post_fusion_projection(
                self.post_fusion_norm(torch.cat(dilated_groups, dim=1))
            )
            if self.post_fusion_dw_gelu_pw:
                return self.post_fusion_refinement(post_fused)
            return post_fused
        if (self.post_fusion_pooled_residual_gate
                or self.post_fusion_pooled_residual_dw_only):
            z = self.ldw(fused)
            pooled_z = F.avg_pool2d(z, kernel_size=2, stride=2)
            mask = torch.sigmoid(F.interpolate(
                self.post_fusion_pooled_mask_branch(pooled_z),
                size=z.shape[-2:], mode='bilinear', align_corners=False,
            ))
            return z + self.post_fusion_pooled_residual_alpha * z * mask
        return self.ldw(fused)


class MCAWithBiasLayerNorm(nn.Module):
    """The channel-wise, biased LayerNorm used by MCANet's MCA code.

    The reference implementation flattens each HxW location and applies
    LayerNorm over channels.  Keeping it explicit here avoids changing that
    behavior to the ConvNeXt-style normalization used elsewhere in EGE-UNet.
    """

    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        variance = (x - mean).pow(2).mean(dim=1, keepdim=True)
        normalized = (x - mean) / torch.sqrt(variance + self.eps)
        return normalized * self.weight[:, None, None] + self.bias[:, None, None]


class MultiScaleCrossAxisAttention(nn.Module):
    """MCA attention from MCANet with configurable strip-convolution scales.

    This follows the paper repository's attention ordering: horizontal strip
    features provide K/V for one attention and vertical strip features provide
    its Q, while the second attention exchanges those directions.  Its learned
    temperature tensor is retained for checkpoint compatibility with the
    paper's implementation; that implementation declares but does not apply it
    to the attention logits.
    """

    def __init__(self, channels, num_heads=2, kernel_sizes=(3, 7),
                 apply_input_norm=True):
        super().__init__()
        if channels <= 0:
            raise ValueError('MCA channels must be positive')
        if num_heads <= 0 or channels % num_heads != 0:
            raise ValueError(
                'MCA channels must be divisible by a positive num_heads'
            )
        if (not kernel_sizes
                or any(not isinstance(kernel, int) or kernel <= 0
                       or kernel % 2 == 0 for kernel in kernel_sizes)):
            raise ValueError(
                'MCA kernel_sizes must contain positive odd kernel sizes'
            )

        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.norm = (
            MCAWithBiasLayerNorm(channels)
            if apply_input_norm else nn.Identity()
        )
        # MCANet shares this 1x1 convolution across the two feature branches
        # and the two output projections.
        self.project_out = nn.Conv2d(channels, channels, kernel_size=1)
        self.horizontal_convs = nn.ModuleList([
            nn.Conv2d(
                channels, channels, kernel_size=(1, kernel),
                padding=(0, kernel // 2), groups=channels,
            )
            for kernel in kernel_sizes
        ])
        self.vertical_convs = nn.ModuleList([
            nn.Conv2d(
                channels, channels, kernel_size=(kernel, 1),
                padding=(kernel // 2, 0), groups=channels,
            )
            for kernel in kernel_sizes
        ])

    def forward(self, x):
        batch, channels, height, width = x.shape
        normalized = self.norm(x)
        horizontal = sum(conv(normalized) for conv in self.horizontal_convs)
        vertical = sum(conv(normalized) for conv in self.vertical_convs)
        horizontal = self.project_out(horizontal)
        vertical = self.project_out(vertical)

        # This is the same dual cross-axis arrangement as MCANet's Attention:
        # Q from one axial path, K/V from the other axial path.
        key_horizontal = rearrange(
            horizontal, 'b (head c) h w -> b head h (w c)',
            head=self.num_heads,
        )
        value_horizontal = rearrange(
            horizontal, 'b (head c) h w -> b head h (w c)',
            head=self.num_heads,
        )
        key_vertical = rearrange(
            vertical, 'b (head c) h w -> b head w (h c)',
            head=self.num_heads,
        )
        value_vertical = rearrange(
            vertical, 'b (head c) h w -> b head w (h c)',
            head=self.num_heads,
        )
        query_horizontal = rearrange(
            vertical, 'b (head c) h w -> b head h (w c)',
            head=self.num_heads,
        )
        query_vertical = rearrange(
            horizontal, 'b (head c) h w -> b head w (h c)',
            head=self.num_heads,
        )

        query_horizontal = F.normalize(query_horizontal, dim=-1)
        key_horizontal = F.normalize(key_horizontal, dim=-1)
        query_vertical = F.normalize(query_vertical, dim=-1)
        key_vertical = F.normalize(key_vertical, dim=-1)

        attended_horizontal = (
            (query_horizontal @ key_horizontal.transpose(-2, -1)).softmax(-1)
            @ value_horizontal
        ) + query_horizontal
        attended_vertical = (
            (query_vertical @ key_vertical.transpose(-2, -1)).softmax(-1)
            @ value_vertical
        ) + query_vertical

        attended_horizontal = rearrange(
            attended_horizontal, 'b head h (w c) -> b (head c) h w',
            head=self.num_heads, h=height, w=width,
        )
        attended_vertical = rearrange(
            attended_vertical, 'b head w (h c) -> b (head c) h w',
            head=self.num_heads, h=height, w=width,
        )
        return (self.project_out(attended_horizontal)
                + self.project_out(attended_vertical) + x)


class FourGroupMCA(nn.Module):
    """Project, split into four groups, and run an independent MCA per group.

    MCA itself preserves channel count, so the input is first projected from
    ``dim_in`` to ``dim_out`` and normalized over all output channels before
    splitting.  No attention weights are shared between channel groups; every
    element of ``attentions`` owns its own strip filters, projection, and
    temperature tensor.  The one pre-split LayerNorm replaces the four
    per-group input LayerNorms, matching MCA's single input normalization
    while letting its statistics span all four channel groups.  A final 1x1
    convolution mixes information across the four independently attended
    groups after they are concatenated.
    """

    def __init__(self, dim_in, dim_out, num_groups=4, num_heads=2):
        super().__init__()
        if dim_in <= 0 or dim_out <= 0:
            raise ValueError('FourGroupMCA dimensions must be positive')
        if dim_out % num_groups != 0:
            raise ValueError('FourGroupMCA dim_out must be divisible by 4')
        group_channels = dim_out // num_groups
        if group_channels % num_heads != 0:
            raise ValueError(
                'FourGroupMCA group channels must be divisible by num_heads'
            )

        self.num_groups = num_groups
        self.input_projection = nn.Conv2d(dim_in, dim_out, kernel_size=1)
        self.pre_split_norm = MCAWithBiasLayerNorm(dim_out)
        self.attentions = nn.ModuleList([
            MultiScaleCrossAxisAttention(
                group_channels, num_heads=num_heads, kernel_sizes=(3, 7),
                apply_input_norm=False,
            )
            for _ in range(num_groups)
        ])
        self.output_projection = nn.Conv2d(dim_out, dim_out, kernel_size=1)

    def forward(self, x):
        projected = self.pre_split_norm(self.input_projection(x))
        groups = torch.chunk(projected, self.num_groups, dim=1)
        attended = torch.cat([
            attention(group)
            for attention, group in zip(self.attentions, groups)
        ], dim=1)
        return self.output_projection(attended)


class MCABridge(nn.Module):
    """MCANet-style multi-scale bridge for EGE-UNet's H/8 encoder feature.

    The three deeper EGE features are resized to the H/8 feature-map size,
    concatenated, compressed to the shallow channel width, processed by the
    full MCA from MCANet (7/11/21 strip kernels), then fused with the original
    H/8 feature using a learned 1x1 convolution.
    """

    def __init__(self, shallow_channels, deeper_channels, num_heads=8):
        super().__init__()
        if shallow_channels <= 0:
            raise ValueError('MCABridge shallow_channels must be positive')
        if not deeper_channels or any(channels <= 0 for channels in deeper_channels):
            raise ValueError('MCABridge deeper_channels must be positive')
        if shallow_channels % num_heads != 0:
            raise ValueError(
                'MCABridge shallow_channels must be divisible by num_heads'
            )

        self.shallow_channels = shallow_channels
        self.deeper_channels = tuple(deeper_channels)
        self.deep_fusion = nn.Conv2d(
            sum(self.deeper_channels), shallow_channels, kernel_size=1
        )
        self.mca = MultiScaleCrossAxisAttention(
            shallow_channels,
            num_heads=num_heads,
            kernel_sizes=(7, 11, 21),
        )
        self.shallow_fusion = nn.Conv2d(
            2 * shallow_channels, shallow_channels, kernel_size=1
        )

    def forward(self, shallow, *deeper_features):
        if shallow.ndim != 4:
            raise ValueError('MCABridge shallow feature must be four-dimensional')
        if len(deeper_features) != len(self.deeper_channels):
            raise ValueError(
                f'MCABridge expects {len(self.deeper_channels)} deeper features'
            )
        if shallow.shape[1] != self.shallow_channels:
            raise ValueError('MCABridge received an unexpected shallow width')
        if any(
                feature.ndim != 4 or feature.shape[0] != shallow.shape[0]
                or feature.shape[1] != channels
                for feature, channels in zip(deeper_features, self.deeper_channels)):
            raise ValueError(
                'MCABridge deeper features must match the configured batch and widths'
            )

        spatial_size = shallow.shape[2:]
        resized_deeper = [
            F.interpolate(
                feature, size=spatial_size, mode='bilinear', align_corners=True
            )
            for feature in deeper_features
        ]
        bridge_feature = self.mca(self.deep_fusion(torch.cat(resized_deeper, dim=1)))
        return self.shallow_fusion(torch.cat((shallow, bridge_feature), dim=1))


class InputAdaptiveMultiAxisGHPA(nn.Module):
    """GHPA whose three axis priors are generated from each input feature.

    Unlike the original GHPA, this block has no learned fixed ``P_xy``,
    ``P_zx``, or ``P_zy`` tensors and no directional/cross-share feature
    paths by default. ``x1`` receives a pooled 2-D gate, while ``x2`` and
    ``x3`` receive channel-aware gates that vary respectively along height and
    width. Optional cross-share paths can restore directional detail for x1
    and descriptor-level C-by-H/C-by-W context for x2/x3.
    """

    def __init__(self, dim_in, dim_out, pool_size=8, residual_gates=False,
                 x1_cross_share=False, x23_descriptor_cross_share=False):
        super().__init__()
        if dim_in % 4 != 0:
            raise ValueError("dim_in must be divisible by 4")

        c_dim_in = dim_in // 4
        self.residual_gates = residual_gates
        self.x1_cross_share = x1_cross_share
        self.x23_descriptor_cross_share = x23_descriptor_cross_share
        self.xy_pool = nn.AdaptiveAvgPool2d((pool_size, pool_size))
        self.xy_projection = nn.Sequential(
            nn.Conv2d(
                c_dim_in, c_dim_in, kernel_size=3, padding=1,
                groups=c_dim_in, bias=True,
            ),
            nn.GELU(),
            nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
        )

        # Pooling over W (for x2) yields one descriptor per row. Pooling over
        # H (for x3) analogously yields one descriptor per column.
        self.zx_pool = nn.AdaptiveAvgPool1d(pool_size)
        self.zx_projection = nn.Sequential(
            nn.Conv1d(
                c_dim_in, c_dim_in, kernel_size=3, padding=1,
                groups=c_dim_in, bias=True,
            ),
            nn.GELU(),
            nn.Conv1d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
        )
        self.zy_pool = nn.AdaptiveAvgPool1d(pool_size)
        self.zy_projection = nn.Sequential(
            nn.Conv1d(
                c_dim_in, c_dim_in, kernel_size=3, padding=1,
                groups=c_dim_in, bias=True,
            ),
            nn.GELU(),
            nn.Conv1d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
        )
        if self.residual_gates:
            # Each axis begins as an identity path: y_i = x_i. Gradients first
            # open the scalar residual scale, then tune the corresponding gate.
            self.axis_residual_scales = nn.Parameter(torch.zeros(3))
        if self.x1_cross_share:
            self.x1_feature_1x3 = nn.Sequential(
                nn.Conv2d(
                    c_dim_in, c_dim_in, kernel_size=(1, 3), padding=(0, 1),
                    groups=c_dim_in, bias=True,
                ),
                nn.GELU(),
                nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
            )
            self.x1_feature_3x1 = nn.Sequential(
                nn.Conv2d(
                    c_dim_in, c_dim_in, kernel_size=(3, 1), padding=(1, 0),
                    groups=c_dim_in, bias=True,
                ),
                nn.GELU(),
                nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
            )
            # The same pointwise projector gates both directional paths.
            self.x1_cross_projection = nn.Conv2d(
                c_dim_in, c_dim_in, kernel_size=1, bias=True,
            )
        if self.x23_descriptor_cross_share:
            # D2 and D3 are one-channel C-by-axis maps.  They deliberately
            # use independent projectors: x2 models C-by-H context, whereas
            # x3 models C-by-W context.
            self.x2_descriptor_feature_1x3 = nn.Conv2d(
                1, 1, kernel_size=(1, 3), padding=(0, 1), bias=True,
            )
            self.x2_descriptor_feature_3x1 = nn.Conv2d(
                1, 1, kernel_size=(3, 1), padding=(1, 0), bias=True,
            )
            self.x2_descriptor_cross_projection = nn.Conv2d(
                1, 1, kernel_size=1, bias=True,
            )
            self.x3_descriptor_feature_1x3 = nn.Conv2d(
                1, 1, kernel_size=(1, 3), padding=(0, 1), bias=True,
            )
            self.x3_descriptor_feature_3x1 = nn.Conv2d(
                1, 1, kernel_size=(3, 1), padding=(1, 0), bias=True,
            )
            self.x3_descriptor_cross_projection = nn.Conv2d(
                1, 1, kernel_size=1, bias=True,
            )

        self.dw = nn.Sequential(
            nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(
                c_dim_in, c_dim_in, kernel_size=3, padding=1,
                groups=c_dim_in,
            ),
        )
        self.norm1 = LayerNorm(dim_in, eps=1e-6, data_format='channels_first')
        self.norm2 = LayerNorm(dim_in, eps=1e-6, data_format='channels_first')
        self.ldw = nn.Sequential(
            nn.Conv2d(dim_in, dim_in, kernel_size=3, padding=1, groups=dim_in),
            nn.GELU(),
            nn.Conv2d(dim_in, dim_out, kernel_size=1),
        )

    def forward(self, x):
        x1, x2, x3, x4 = torch.chunk(self.norm1(x), 4, dim=1)

        xy_gate = self.xy_projection(self.xy_pool(x1))
        xy_gate = F.interpolate(
            xy_gate, size=x1.shape[2:], mode='bilinear', align_corners=True,
        )
        if self.residual_gates:
            y1 = x1 * (1.0 + self.axis_residual_scales[0] * torch.tanh(xy_gate))
        else:
            y1 = x1 * xy_gate
        if self.x1_cross_share:
            feature_1x3 = self.x1_feature_1x3(x1)
            feature_3x1 = self.x1_feature_3x1(x1)
            gate_from_1x3 = torch.sigmoid(
                self.x1_cross_projection(feature_1x3)
            )
            gate_from_3x1 = torch.sigmoid(
                self.x1_cross_projection(feature_3x1)
            )
            y1 = y1 + (
                feature_1x3 + feature_3x1
                + feature_1x3 * gate_from_3x1
                + feature_3x1 * gate_from_1x3
            )

        # x2's gate is constant along W but varies by channel and row.
        zx_descriptor = x2.mean(dim=3)
        zx_gate = self.zx_projection(self.zx_pool(zx_descriptor))
        zx_gate = F.interpolate(
            zx_gate, size=x2.shape[2], mode='linear', align_corners=True,
        ).unsqueeze(-1)
        if self.residual_gates:
            y2 = x2 * (1.0 + self.axis_residual_scales[1] * torch.tanh(zx_gate))
        else:
            y2 = x2 * zx_gate
        if self.x23_descriptor_cross_share:
            zx_map = zx_descriptor.unsqueeze(1)
            zx_feature_1x3 = F.gelu(self.x2_descriptor_feature_1x3(zx_map))
            zx_feature_3x1 = F.gelu(self.x2_descriptor_feature_3x1(zx_map))
            zx_gate_from_1x3 = torch.sigmoid(
                self.x2_descriptor_cross_projection(zx_feature_1x3)
            )
            zx_gate_from_3x1 = torch.sigmoid(
                self.x2_descriptor_cross_projection(zx_feature_3x1)
            )
            zx_cross = (
                zx_feature_1x3 + zx_feature_3x1
                + zx_feature_1x3 * zx_gate_from_3x1
                + zx_feature_3x1 * zx_gate_from_1x3
            )
            y2 = y2 + zx_cross.squeeze(1).unsqueeze(-1)

        # x3's gate is constant along H but varies by channel and column.
        zy_descriptor = x3.mean(dim=2)
        zy_gate = self.zy_projection(self.zy_pool(zy_descriptor))
        zy_gate = F.interpolate(
            zy_gate, size=x3.shape[3], mode='linear', align_corners=True,
        ).unsqueeze(2)
        if self.residual_gates:
            y3 = x3 * (1.0 + self.axis_residual_scales[2] * torch.tanh(zy_gate))
        else:
            y3 = x3 * zy_gate
        if self.x23_descriptor_cross_share:
            zy_map = zy_descriptor.unsqueeze(1)
            zy_feature_1x3 = F.gelu(self.x3_descriptor_feature_1x3(zy_map))
            zy_feature_3x1 = F.gelu(self.x3_descriptor_feature_3x1(zy_map))
            zy_gate_from_1x3 = torch.sigmoid(
                self.x3_descriptor_cross_projection(zy_feature_1x3)
            )
            zy_gate_from_3x1 = torch.sigmoid(
                self.x3_descriptor_cross_projection(zy_feature_3x1)
            )
            zy_cross = (
                zy_feature_1x3 + zy_feature_3x1
                + zy_feature_1x3 * zy_gate_from_3x1
                + zy_feature_3x1 * zy_gate_from_1x3
            )
            y3 = y3 + zy_cross.squeeze(1).unsqueeze(2)

        y4 = self.dw(x4)
        return self.ldw(self.norm2(torch.cat([y1, y2, y3, y4], dim=1)))


class SharedPDirectionalGHPA(nn.Module):
    """GHPA ablation with one spatial prior shared by directional groups 1--3.

    The three groups share ``P``. Their prior projectors remain independent;
    feature projectors are independent by default and can optionally be shared
    across x1, x2, and x3. ``feature_kernel_sizes`` selects the directional
    receptive field of the feature branches; the prior branches deliberately
    retain local 3x1/1x3 convolutions.
    """
    def __init__(self, dim_in, dim_out, x=8, y=8,
                 feature_kernel_sizes=(3, 3, 3),
                 feature_channel_mixing=False, feature_pointwise_first=False,
                 prior_channel_mixing=False,
                 gated_spatial_modulation=False,
                 share_feature_projectors=False,
                 use_spatial_prior=True,
                 cross_axis_modulation=True,
                 cross_feature_gate=False,
                 share_cross_feature_projector=True,
                 cross_feature_residual_scaling=False,
                 cross_feature_residual_fusion=False,
                 cross_feature_gate_all_groups=False,
                 cross_feature_all_groups_dilated_local=False,
                 cross_feature_all_groups_dilation_rates=(1, 1, 1, 1),
                 cross_feature_all_groups_x4_avg_pool=False,
                 cross_feature_all_groups_x4_avg_pool_stride=None,
                 cross_feature_x234_local_projectors=False,
                 cross_feature_postmix=False,
                 cross_feature_local_postmix=False,
                 cross_feature_qkv_attention=False,
                 cross_feature_hybrid_avgpool_prior=False,
                 cross_feature_hybrid_avgpool_stride=None,
                 cross_feature_x1_spatial_pool=False,
                 cross_feature_x1_spatial_max_pool=False,
                 cross_feature_x1_spatial_max_pool_kernel=None,
                 cross_feature_x1_spatial_fixed_pool_mode='max',
                 cross_feature_x1_spatial_low_rank_projection=False,
                 cross_feature_x1_half_resolution_pool_fusion=False,
                 cross_feature_x1_half_resolution_pool_projected_fusion=False,
                 cross_feature_x1_fixed8_pool_projected_fusion=False,
                 cross_feature_group_weighted_max_pool_fusion=False,
                 cross_feature_fusion_bottleneck_max_pool=False,
                 cross_feature_fusion_bottleneck_max_pool_kernel=None,
                 cross_feature_x1_dual_resolution_spatial_pool=False,
                 cross_feature_x1_avg_max_spatial_pool=False,
                 cross_feature_x1_fixed_avg_max_pool_fusion=False,
                 cross_feature_x1_spatial_pool_local_fusion=False,
                 cross_feature_x1_spatial_pool_axial_local_fusion=False,
                 cross_feature_x1_spatial_pool_axial_weighted_sum=False,
                 cross_feature_x1_spatial_pool_adaptive_fusion=False,
                 cross_feature_x1_spatial_pool_sobel_fusion=False,
                 cross_feature_x2_sobel_residual=False,
                 cross_feature_x123_spatial_pool=False,
                 cross_feature_x123_spatial_max_pool_kernel=None,
                 cross_feature_x123_spatial_alpha=False,
                 cross_feature_x4_spatial_pool=False,
                 cross_feature_x1_spatial_pool_sigmoid=False,
                 cross_feature_x1_spatial_pool_alpha=False,
                 cross_feature_x1_spatial_pool_learnable_scale=False,
                 pooled_cross_axis_gate=False,
                 pooled_cross_axis_spatial_residual=False,
                 cross_feature_gate_sigmoid=True,
                 cross_feature_gate_kernel='pointwise'):
        super().__init__()
        assert dim_in % 4 == 0, "dim_in must be divisible by 4"
        if (len(feature_kernel_sizes) != 3
                or any(k <= 0 or k % 2 == 0 for k in feature_kernel_sizes)):
            raise ValueError(
                "feature_kernel_sizes must contain three positive odd values"
            )
        if share_feature_projectors and len(set(feature_kernel_sizes)) != 1:
            raise ValueError(
                "shared feature projectors require identical feature kernel sizes"
            )
        if feature_pointwise_first and not feature_channel_mixing:
            raise ValueError(
                "feature_pointwise_first requires feature_channel_mixing=True"
            )
        if cross_feature_gate and use_spatial_prior:
            raise ValueError(
                "cross-feature gating is defined for the feature-only variant; "
                "set use_spatial_prior=False"
            )
        if cross_feature_qkv_attention and use_spatial_prior:
            raise ValueError(
                "cross-feature QKV attention is defined for the feature-only "
                "variant; set use_spatial_prior=False"
            )
        if cross_feature_gate and cross_feature_qkv_attention:
            raise ValueError(
                "cross_feature_gate and cross_feature_qkv_attention are "
                "mutually exclusive"
            )
        if cross_feature_hybrid_avgpool_prior:
            if not cross_feature_gate:
                raise ValueError(
                    "cross_feature_hybrid_avgpool_prior requires "
                    "cross_feature_gate=True"
                )
            if use_spatial_prior:
                raise ValueError(
                    "cross_feature_hybrid_avgpool_prior defines its own "
                    "spatial prior; set use_spatial_prior=False"
                )
            if not share_cross_feature_projector:
                raise ValueError(
                    "cross_feature_hybrid_avgpool_prior requires the "
                    "shared cross-feature projector"
                )
            if cross_feature_gate_kernel != 'pointwise':
                raise ValueError(
                    "cross_feature_hybrid_avgpool_prior requires the "
                    "pointwise cross-feature gate"
                )
            if (not isinstance(cross_feature_hybrid_avgpool_stride, int)
                    or cross_feature_hybrid_avgpool_stride <= 0):
                raise ValueError(
                    "cross_feature_hybrid_avgpool_stride must be a positive "
                    "integer when the hybrid branch is enabled"
                )
            if any((
                    cross_feature_gate_all_groups,
                    cross_feature_all_groups_dilated_local,
                    cross_feature_all_groups_x4_avg_pool,
                    cross_feature_x234_local_projectors,
                    cross_feature_postmix,
                    cross_feature_local_postmix,
                    cross_feature_qkv_attention,
                    cross_feature_residual_scaling,
                    cross_feature_residual_fusion,
                    cross_feature_x1_spatial_pool,
                    cross_feature_x1_half_resolution_pool_fusion,
                    cross_feature_x1_half_resolution_pool_projected_fusion,
                    cross_feature_x1_fixed8_pool_projected_fusion,
                    cross_feature_group_weighted_max_pool_fusion,
                    cross_feature_fusion_bottleneck_max_pool,
                    cross_feature_x123_spatial_pool,
                    cross_feature_x4_spatial_pool,
                    pooled_cross_axis_gate,
            )):
                raise ValueError(
                    "cross_feature_hybrid_avgpool_prior is defined only for "
                    "plain three-group cross-share fusion"
                )
        if pooled_cross_axis_gate and use_spatial_prior:
            raise ValueError(
                "pooled_cross_axis_gate is defined for the feature-only "
                "variant; set use_spatial_prior=False"
            )
        if pooled_cross_axis_gate and any((
                cross_feature_gate,
                cross_feature_qkv_attention,
                cross_feature_gate_all_groups,
                cross_feature_x234_local_projectors,
                cross_feature_x1_spatial_pool,
                cross_feature_group_weighted_max_pool_fusion,
                cross_feature_fusion_bottleneck_max_pool,
                cross_feature_x123_spatial_pool,
                cross_feature_x4_spatial_pool,
        )):
            raise ValueError(
                "pooled_cross_axis_gate cannot be combined with another "
                "cross-feature or spatial-pooling variant"
            )
        if pooled_cross_axis_gate and share_feature_projectors:
            raise ValueError(
                "pooled_cross_axis_gate requires independent feature "
                "projectors for x1, x2, and x3"
            )
        if (pooled_cross_axis_spatial_residual
                and not pooled_cross_axis_gate):
            raise ValueError(
                "pooled_cross_axis_spatial_residual requires "
                "pooled_cross_axis_gate=True"
            )
        if cross_feature_gate_all_groups and not cross_feature_gate:
            raise ValueError(
                "cross_feature_gate_all_groups requires cross_feature_gate=True"
            )
        if (len(cross_feature_all_groups_dilation_rates) != 4
                or any(not isinstance(rate, int) or rate <= 0
                       for rate in cross_feature_all_groups_dilation_rates)):
            raise ValueError(
                "cross_feature_all_groups_dilation_rates must contain four "
                "positive integer dilation rates"
            )
        if (cross_feature_all_groups_dilated_local
                and not cross_feature_gate_all_groups):
            raise ValueError(
                "cross_feature_all_groups_dilated_local requires "
                "cross_feature_gate_all_groups=True"
            )
        if (cross_feature_all_groups_x4_avg_pool
                and not cross_feature_all_groups_dilated_local):
            raise ValueError(
                "cross_feature_all_groups_x4_avg_pool requires the all-group "
                "cross-share dilated-local variant"
            )
        if cross_feature_all_groups_x4_avg_pool_stride is not None:
            if not cross_feature_all_groups_x4_avg_pool:
                raise ValueError(
                    "cross_feature_all_groups_x4_avg_pool_stride requires "
                    "cross_feature_all_groups_x4_avg_pool=True"
                )
            if (not isinstance(cross_feature_all_groups_x4_avg_pool_stride, int)
                    or cross_feature_all_groups_x4_avg_pool_stride <= 0):
                raise ValueError(
                    "cross_feature_all_groups_x4_avg_pool_stride must be a "
                    "positive integer"
                )
        if (cross_feature_all_groups_x4_avg_pool
                and cross_feature_all_groups_x4_avg_pool_stride is None):
            raise ValueError(
                "cross_feature_all_groups_x4_avg_pool requires a fixed "
                "AvgPool kernel/stride"
            )
        if (cross_feature_all_groups_dilated_local and any((
                cross_feature_x234_local_projectors,
                cross_feature_postmix,
                cross_feature_local_postmix,
                cross_feature_qkv_attention,
                cross_feature_residual_scaling,
                cross_feature_residual_fusion,
                cross_feature_x1_spatial_pool,
                cross_feature_x1_half_resolution_pool_fusion,
                cross_feature_x1_half_resolution_pool_projected_fusion,
                cross_feature_x1_fixed8_pool_projected_fusion,
                cross_feature_group_weighted_max_pool_fusion,
                cross_feature_fusion_bottleneck_max_pool,
                cross_feature_x123_spatial_pool,
                cross_feature_x4_spatial_pool,
        ))):
            raise ValueError(
                "cross_feature_all_groups_dilated_local is defined only for "
                "the plain all-group cross-share fusion without spatial pooling"
            )
        if (cross_feature_x234_local_projectors
                and not (cross_feature_gate and cross_feature_x1_spatial_pool)):
            raise ValueError(
                "cross_feature_x234_local_projectors requires the "
                "x1 cross-share spatial-pool variant"
            )
        if (cross_feature_x234_local_projectors
                and cross_feature_gate_all_groups):
            raise ValueError(
                "cross_feature_x234_local_projectors cannot be combined "
                "with cross_feature_gate_all_groups"
            )
        if (cross_feature_x234_local_projectors and any((
                cross_feature_postmix,
                cross_feature_local_postmix,
                cross_feature_residual_scaling,
                cross_feature_residual_fusion,
                cross_feature_qkv_attention,
        ))):
            raise ValueError(
                "cross_feature_x234_local_projectors is defined only for "
                "the plain x1 cross-share fusion"
            )
        if cross_feature_x1_spatial_pool and not cross_feature_gate:
            raise ValueError(
                "cross_feature_x1_spatial_pool requires cross_feature_gate=True"
            )
        if (cross_feature_x1_half_resolution_pool_fusion
                and not cross_feature_gate):
            raise ValueError(
                "cross_feature_x1_half_resolution_pool_fusion requires "
                "cross_feature_gate=True"
            )
        if (cross_feature_x1_half_resolution_pool_projected_fusion
                and not cross_feature_gate):
            raise ValueError(
                "cross_feature_x1_half_resolution_pool_projected_fusion "
                "requires cross_feature_gate=True"
            )
        if (cross_feature_x1_fixed8_pool_projected_fusion
                and not cross_feature_gate):
            raise ValueError(
                "cross_feature_x1_fixed8_pool_projected_fusion requires "
                "cross_feature_gate=True"
            )
        if (cross_feature_group_weighted_max_pool_fusion
                and not cross_feature_gate):
            raise ValueError(
                "cross_feature_group_weighted_max_pool_fusion requires "
                "cross_feature_gate=True"
            )
        if (cross_feature_fusion_bottleneck_max_pool
                and not cross_feature_gate):
            raise ValueError(
                "cross_feature_fusion_bottleneck_max_pool requires "
                "cross_feature_gate=True"
            )
        if cross_feature_fusion_bottleneck_max_pool_kernel is not None:
            if not cross_feature_fusion_bottleneck_max_pool:
                raise ValueError(
                    "cross_feature_fusion_bottleneck_max_pool_kernel requires "
                    "cross_feature_fusion_bottleneck_max_pool=True"
                )
            if (not isinstance(cross_feature_fusion_bottleneck_max_pool_kernel, int)
                    or cross_feature_fusion_bottleneck_max_pool_kernel <= 0):
                raise ValueError(
                    "cross_feature_fusion_bottleneck_max_pool_kernel must be "
                    "a positive integer"
                )
        if (cross_feature_x1_half_resolution_pool_fusion and any((
                cross_feature_x1_spatial_pool,
                cross_feature_x1_half_resolution_pool_projected_fusion,
                cross_feature_x1_fixed8_pool_projected_fusion,
                cross_feature_x123_spatial_pool,
                cross_feature_x4_spatial_pool,
        ))):
            raise ValueError(
                "cross_feature_x1_half_resolution_pool_fusion is a separate "
                "X1 spatial branch and cannot use another spatial-pool branch"
            )
        if (cross_feature_x1_half_resolution_pool_projected_fusion and any((
                cross_feature_x1_spatial_pool,
                cross_feature_x1_fixed8_pool_projected_fusion,
                cross_feature_x123_spatial_pool,
                cross_feature_x4_spatial_pool,
        ))):
            raise ValueError(
                "cross_feature_x1_half_resolution_pool_projected_fusion is "
                "a separate X1 spatial branch and cannot use another "
                "spatial-pool branch"
            )
        if (cross_feature_x1_fixed8_pool_projected_fusion and any((
                cross_feature_x1_spatial_pool,
                cross_feature_x1_half_resolution_pool_fusion,
                cross_feature_x1_half_resolution_pool_projected_fusion,
                cross_feature_x123_spatial_pool,
                cross_feature_x4_spatial_pool,
        ))):
            raise ValueError(
                "cross_feature_x1_fixed8_pool_projected_fusion is a separate "
                "X1 spatial branch and cannot use another spatial-pool branch"
            )
        if (cross_feature_group_weighted_max_pool_fusion and any((
                cross_feature_x1_spatial_pool,
                cross_feature_x1_half_resolution_pool_fusion,
                cross_feature_x1_half_resolution_pool_projected_fusion,
                cross_feature_x1_fixed8_pool_projected_fusion,
                cross_feature_x123_spatial_pool,
                cross_feature_x4_spatial_pool,
        ))):
            raise ValueError(
                "cross_feature_group_weighted_max_pool_fusion is a separate "
                "spatial-pooling branch and cannot use another one"
            )
        if (cross_feature_fusion_bottleneck_max_pool and any((
                cross_feature_x1_spatial_pool,
                cross_feature_x1_half_resolution_pool_fusion,
                cross_feature_x1_half_resolution_pool_projected_fusion,
                cross_feature_x1_fixed8_pool_projected_fusion,
                cross_feature_group_weighted_max_pool_fusion,
                cross_feature_x123_spatial_pool,
                cross_feature_x4_spatial_pool,
        ))):
            raise ValueError(
                "cross_feature_fusion_bottleneck_max_pool is a separate "
                "spatial-pooling branch and cannot use another one"
            )
        if (cross_feature_x1_spatial_max_pool
                and not cross_feature_x1_spatial_pool):
            raise ValueError(
                "cross_feature_x1_spatial_max_pool requires "
                "cross_feature_x1_spatial_pool=True"
            )
        if cross_feature_x1_spatial_max_pool_kernel is not None:
            if not cross_feature_x1_spatial_pool:
                raise ValueError(
                    "cross_feature_x1_spatial_max_pool_kernel requires "
                    "cross_feature_x1_spatial_pool=True"
                )
            if (not isinstance(cross_feature_x1_spatial_max_pool_kernel, int)
                    or cross_feature_x1_spatial_max_pool_kernel <= 0):
                raise ValueError(
                    "cross_feature_x1_spatial_max_pool_kernel must be a "
                    "positive integer"
                )
            if cross_feature_x1_spatial_max_pool:
                raise ValueError(
                    "select either adaptive 8x8 max pooling or scheduled "
                    "kernel max pooling, not both"
                )
        if cross_feature_x1_spatial_fixed_pool_mode not in ('avg', 'max'):
            raise ValueError(
                "cross_feature_x1_spatial_fixed_pool_mode must be 'avg' or "
                "'max'"
            )
        if (cross_feature_x1_spatial_max_pool
                and cross_feature_x1_avg_max_spatial_pool):
            raise ValueError(
                "cross_feature_x1_spatial_max_pool cannot be combined with "
                "the AvgPool8 + MaxPool8 ablation"
            )
        if (cross_feature_x1_spatial_low_rank_projection
                and not cross_feature_x1_spatial_pool):
            raise ValueError(
                "cross_feature_x1_spatial_low_rank_projection requires "
                "cross_feature_x1_spatial_pool=True"
            )
        if (cross_feature_x1_spatial_low_rank_projection and any((
                cross_feature_x1_dual_resolution_spatial_pool,
                cross_feature_x1_avg_max_spatial_pool,
                cross_feature_x1_spatial_pool_local_fusion,
                cross_feature_x1_spatial_pool_sigmoid,
                cross_feature_x1_spatial_pool_alpha,
                cross_feature_gate_all_groups,
                cross_feature_x234_local_projectors,
        ))):
            raise ValueError(
                "cross_feature_x1_spatial_low_rank_projection is defined "
                "only for the plain X1 spatial-pool branch"
            )
        if (cross_feature_x1_dual_resolution_spatial_pool
                and not cross_feature_x1_spatial_pool):
            raise ValueError(
                "cross_feature_x1_dual_resolution_spatial_pool requires "
                "cross_feature_x1_spatial_pool=True"
            )
        if (cross_feature_x1_avg_max_spatial_pool
                and not cross_feature_x1_spatial_pool):
            raise ValueError(
                "cross_feature_x1_avg_max_spatial_pool requires "
                "cross_feature_x1_spatial_pool=True"
            )
        if (cross_feature_x1_fixed_avg_max_pool_fusion
                and not cross_feature_x1_spatial_pool):
            raise ValueError(
                "cross_feature_x1_fixed_avg_max_pool_fusion requires "
                "cross_feature_x1_spatial_pool=True"
            )
        if (cross_feature_x1_fixed_avg_max_pool_fusion
                and cross_feature_x1_spatial_max_pool_kernel is None):
            raise ValueError(
                "cross_feature_x1_fixed_avg_max_pool_fusion requires a "
                "fixed spatial-pool kernel"
            )
        if (cross_feature_x1_fixed_avg_max_pool_fusion and any((
                cross_feature_x1_spatial_max_pool,
                cross_feature_x1_dual_resolution_spatial_pool,
                cross_feature_x1_avg_max_spatial_pool,
                cross_feature_x1_spatial_pool_local_fusion,
                cross_feature_x1_spatial_pool_sigmoid,
                cross_feature_x1_spatial_pool_alpha,
        ))):
            raise ValueError(
                "cross_feature_x1_fixed_avg_max_pool_fusion is a separate "
                "fixed-window spatial-pool variant"
            )
        if (cross_feature_x1_spatial_pool_local_fusion
                and not cross_feature_x1_spatial_pool):
            raise ValueError(
                "cross_feature_x1_spatial_pool_local_fusion requires "
                "cross_feature_x1_spatial_pool=True"
            )
        if (cross_feature_x1_spatial_pool_axial_local_fusion
                and not cross_feature_x1_spatial_pool_local_fusion):
            raise ValueError(
                "cross_feature_x1_spatial_pool_axial_local_fusion requires "
                "cross_feature_x1_spatial_pool_local_fusion=True"
            )
        if (cross_feature_x1_spatial_pool_axial_weighted_sum
                and not cross_feature_x1_spatial_pool_local_fusion):
            raise ValueError(
                "cross_feature_x1_spatial_pool_axial_weighted_sum requires "
                "cross_feature_x1_spatial_pool_local_fusion=True"
            )
        if (cross_feature_x1_spatial_pool_axial_local_fusion
                and cross_feature_x1_spatial_pool_axial_weighted_sum):
            raise ValueError(
                "select one axial local-fusion formulation"
            )
        if (cross_feature_x1_spatial_pool_adaptive_fusion
                and not cross_feature_x1_spatial_pool_local_fusion):
            raise ValueError(
                "cross_feature_x1_spatial_pool_adaptive_fusion requires "
                "cross_feature_x1_spatial_pool_local_fusion=True"
            )
        if (cross_feature_x1_spatial_pool_adaptive_fusion
                and (cross_feature_x1_spatial_pool_axial_local_fusion
                     or cross_feature_x1_spatial_pool_axial_weighted_sum)):
            raise ValueError(
                "cross_feature_x1_spatial_pool_adaptive_fusion is not "
                "defined for axial local fusion"
            )
        if (cross_feature_x1_spatial_pool_sobel_fusion
                and not cross_feature_x1_spatial_pool):
            raise ValueError(
                "cross_feature_x1_spatial_pool_sobel_fusion requires "
                "cross_feature_x1_spatial_pool=True"
            )
        if (cross_feature_x2_sobel_residual
                and not (cross_feature_gate and cross_feature_x1_spatial_pool)):
            raise ValueError(
                "cross_feature_x2_sobel_residual requires the X1 cross-share "
                "spatial-pool branch"
            )
        if (cross_feature_x2_sobel_residual
                and cross_feature_x234_local_projectors):
            raise ValueError(
                "cross_feature_x2_sobel_residual is not defined when X2 uses "
                "the separate local-projector branch"
            )
        if cross_feature_x123_spatial_pool and not cross_feature_gate:
            raise ValueError(
                "cross_feature_x123_spatial_pool requires cross_feature_gate=True"
            )
        if cross_feature_x123_spatial_max_pool_kernel is not None:
            if not cross_feature_x123_spatial_pool:
                raise ValueError(
                    "cross_feature_x123_spatial_max_pool_kernel requires "
                    "cross_feature_x123_spatial_pool=True"
                )
            if (not isinstance(cross_feature_x123_spatial_max_pool_kernel, int)
                    or cross_feature_x123_spatial_max_pool_kernel <= 0):
                raise ValueError(
                    "cross_feature_x123_spatial_max_pool_kernel must be a "
                    "positive integer"
                )
        if (cross_feature_x123_spatial_alpha
                and not cross_feature_x123_spatial_pool):
            raise ValueError(
                "cross_feature_x123_spatial_alpha requires "
                "cross_feature_x123_spatial_pool=True"
            )
        if cross_feature_x4_spatial_pool and not cross_feature_gate:
            raise ValueError(
                "cross_feature_x4_spatial_pool requires cross_feature_gate=True"
            )
        if cross_feature_x4_spatial_pool and cross_feature_gate_all_groups:
            raise ValueError(
                "cross_feature_x4_spatial_pool requires the independent x4 branch"
            )
        if sum((
                cross_feature_x1_spatial_pool,
                cross_feature_x1_half_resolution_pool_fusion,
                cross_feature_x1_half_resolution_pool_projected_fusion,
                cross_feature_x1_fixed8_pool_projected_fusion,
                cross_feature_group_weighted_max_pool_fusion,
                cross_feature_fusion_bottleneck_max_pool,
                cross_feature_x123_spatial_pool,
                cross_feature_x4_spatial_pool,
        )) > 1:
            raise ValueError(
                "select at most one X1, x123, or x4 spatial-pooling branch"
            )
        if (cross_feature_x1_spatial_pool_sigmoid
                and not cross_feature_x1_spatial_pool):
            raise ValueError(
                "cross_feature_x1_spatial_pool_sigmoid requires "
                "cross_feature_x1_spatial_pool=True"
            )
        if (cross_feature_x1_spatial_pool_alpha
                and not cross_feature_x1_spatial_pool_sigmoid):
            raise ValueError(
                "cross_feature_x1_spatial_pool_alpha requires "
                "cross_feature_x1_spatial_pool_sigmoid=True"
            )
        if (cross_feature_x1_spatial_pool_learnable_scale
                and not cross_feature_x1_spatial_pool):
            raise ValueError(
                "cross_feature_x1_spatial_pool_learnable_scale requires "
                "cross_feature_x1_spatial_pool=True"
            )
        if (cross_feature_x1_spatial_pool_local_fusion
                and (cross_feature_x1_spatial_pool_sigmoid
                     or cross_feature_x1_spatial_pool_alpha)):
            raise ValueError(
                "cross_feature_x1_spatial_pool_local_fusion is the raw "
                "R1 * X1 ablation and cannot use the sigmoid/alpha variants"
            )
        if (cross_feature_x1_spatial_pool_sobel_fusion and any((
                cross_feature_x1_spatial_max_pool,
                cross_feature_x1_spatial_low_rank_projection,
                cross_feature_x1_dual_resolution_spatial_pool,
                cross_feature_x1_avg_max_spatial_pool,
                cross_feature_x1_fixed_avg_max_pool_fusion,
                cross_feature_x1_spatial_pool_local_fusion,
                cross_feature_x1_spatial_pool_sigmoid,
                cross_feature_x1_spatial_pool_alpha,
        ))):
            raise ValueError(
                "cross_feature_x1_spatial_pool_sobel_fusion preserves the "
                "plain AvgPool spatial branch and cannot be combined with "
                "another X1 spatial-pool formulation"
            )
        if (cross_feature_x1_dual_resolution_spatial_pool
                and (cross_feature_x1_spatial_pool_local_fusion
                     or cross_feature_x1_spatial_pool_sigmoid
                     or cross_feature_x1_spatial_pool_alpha)):
            raise ValueError(
                "cross_feature_x1_dual_resolution_spatial_pool is the raw "
                "M16/M8 fusion ablation and cannot use local-fusion, "
                "sigmoid, or alpha variants"
            )
        if (cross_feature_x1_avg_max_spatial_pool
                and (cross_feature_x1_dual_resolution_spatial_pool
                     or cross_feature_x1_spatial_pool_local_fusion
                     or cross_feature_x1_spatial_pool_sigmoid
                     or cross_feature_x1_spatial_pool_alpha)):
            raise ValueError(
                "cross_feature_x1_avg_max_spatial_pool is the raw "
                "AvgPool8 + MaxPool8 ablation and cannot be combined with "
                "dual-resolution, local-fusion, sigmoid, or alpha variants"
            )
        if (cross_feature_x1_spatial_pool_adaptive_fusion
                and (cross_feature_x1_dual_resolution_spatial_pool
                     or cross_feature_x1_avg_max_spatial_pool)):
            raise ValueError(
                "cross_feature_x1_spatial_pool_adaptive_fusion cannot be "
                "combined with dual-resolution or Avg-Max pooling variants"
            )
        if (cross_feature_x1_spatial_pool
                or cross_feature_x1_half_resolution_pool_fusion
                or cross_feature_x1_half_resolution_pool_projected_fusion
                or cross_feature_x1_fixed8_pool_projected_fusion
                or cross_feature_group_weighted_max_pool_fusion
                or cross_feature_fusion_bottleneck_max_pool
                or cross_feature_x123_spatial_pool
                or cross_feature_x4_spatial_pool) and (
                cross_feature_postmix or cross_feature_local_postmix
                or cross_feature_residual_scaling or cross_feature_residual_fusion):
            raise ValueError(
                "cross-feature spatial pooling is defined for the plain "
                "cross-share fusion, without another post/fusion variant"
            )
        if cross_feature_postmix and not cross_feature_gate:
            raise ValueError(
                "cross_feature_postmix requires cross_feature_gate=True"
            )
        if cross_feature_postmix and not share_cross_feature_projector:
            raise ValueError(
                "cross_feature_postmix is defined for the shared gate"
            )
        if cross_feature_postmix and cross_feature_gate_kernel != 'pointwise':
            raise ValueError(
                "cross_feature_postmix requires the pointwise shared gate"
            )
        if cross_feature_postmix and cross_feature_gate_all_groups:
            raise ValueError(
                "cross_feature_postmix preserves the separate x4 branch; "
                "do not enable cross_feature_gate_all_groups"
            )
        if cross_feature_postmix and (
                cross_feature_residual_scaling or cross_feature_residual_fusion):
            raise ValueError(
                "cross_feature_postmix is mutually exclusive with other "
                "cross-feature fusion variants"
            )
        if cross_feature_local_postmix and not cross_feature_gate:
            raise ValueError(
                "cross_feature_local_postmix requires cross_feature_gate=True"
            )
        if cross_feature_local_postmix and not share_cross_feature_projector:
            raise ValueError(
                "cross_feature_local_postmix is defined for the shared gate"
            )
        if (cross_feature_local_postmix
                and cross_feature_gate_kernel != 'pointwise'):
            raise ValueError(
                "cross_feature_local_postmix requires the pointwise shared gate"
            )
        if cross_feature_local_postmix and cross_feature_gate_all_groups:
            raise ValueError(
                "cross_feature_local_postmix preserves the separate x4 branch; "
                "do not enable cross_feature_gate_all_groups"
            )
        if cross_feature_local_postmix and (
                cross_feature_postmix or cross_feature_residual_scaling
                or cross_feature_residual_fusion):
            raise ValueError(
                "cross_feature_local_postmix is mutually exclusive with other "
                "cross-feature fusion variants"
            )
        if cross_feature_residual_scaling and not cross_feature_gate:
            raise ValueError(
                "cross_feature_residual_scaling requires cross_feature_gate=True"
            )
        if cross_feature_residual_fusion and not cross_feature_gate:
            raise ValueError(
                "cross_feature_residual_fusion requires cross_feature_gate=True"
            )
        if cross_feature_residual_fusion and cross_feature_residual_scaling:
            raise ValueError(
                "cross_feature_residual_fusion and "
                "cross_feature_residual_scaling are mutually exclusive"
            )
        if (cross_feature_residual_fusion
                and cross_feature_gate_kernel != 'pointwise'):
            raise ValueError(
                "cross_feature_residual_fusion requires the pointwise "
                "shared cross-feature gate"
            )
        if cross_feature_gate_kernel not in ('pointwise', 'directional', 'spatial'):
            raise ValueError(
                "cross_feature_gate_kernel must be 'pointwise', 'directional', "
                "or 'spatial'"
            )

        c_dim_in = dim_in // 4
        self.use_spatial_prior = use_spatial_prior
        if self.use_spatial_prior:
            self.P = nn.Parameter(torch.ones(1, c_dim_in, x, y))
        self.feature_kernel_sizes = tuple(feature_kernel_sizes)
        self.feature_channel_mixing = feature_channel_mixing
        self.prior_channel_mixing = prior_channel_mixing
        self.gated_spatial_modulation = gated_spatial_modulation
        self.share_feature_projectors = share_feature_projectors
        self.cross_axis_modulation = cross_axis_modulation
        self.cross_feature_gate = cross_feature_gate
        self.share_cross_feature_projector = share_cross_feature_projector
        self.cross_feature_residual_scaling = cross_feature_residual_scaling
        self.cross_feature_residual_fusion = cross_feature_residual_fusion
        self.cross_feature_gate_all_groups = cross_feature_gate_all_groups
        self.cross_feature_all_groups_dilated_local = (
            cross_feature_all_groups_dilated_local
        )
        self.cross_feature_all_groups_dilation_rates = tuple(
            cross_feature_all_groups_dilation_rates
        )
        self.cross_feature_all_groups_x4_avg_pool = (
            cross_feature_all_groups_x4_avg_pool
        )
        self.cross_feature_all_groups_x4_avg_pool_stride = (
            cross_feature_all_groups_x4_avg_pool_stride
        )
        self.cross_feature_x234_local_projectors = (
            cross_feature_x234_local_projectors
        )
        self.cross_feature_postmix = cross_feature_postmix
        self.cross_feature_local_postmix = cross_feature_local_postmix
        self.cross_feature_qkv_attention = cross_feature_qkv_attention
        self.cross_feature_hybrid_avgpool_prior = (
            cross_feature_hybrid_avgpool_prior
        )
        self.cross_feature_hybrid_avgpool_stride = (
            cross_feature_hybrid_avgpool_stride
        )
        self.cross_feature_x1_spatial_pool = cross_feature_x1_spatial_pool
        self.cross_feature_x1_spatial_max_pool = (
            cross_feature_x1_spatial_max_pool
        )
        self.cross_feature_x1_spatial_max_pool_kernel = (
            cross_feature_x1_spatial_max_pool_kernel
        )
        self.cross_feature_x1_spatial_fixed_pool_mode = (
            cross_feature_x1_spatial_fixed_pool_mode
        )
        self.cross_feature_x1_spatial_low_rank_projection = (
            cross_feature_x1_spatial_low_rank_projection
        )
        self.cross_feature_x1_half_resolution_pool_fusion = (
            cross_feature_x1_half_resolution_pool_fusion
        )
        self.cross_feature_x1_half_resolution_pool_projected_fusion = (
            cross_feature_x1_half_resolution_pool_projected_fusion
        )
        self.cross_feature_x1_fixed8_pool_projected_fusion = (
            cross_feature_x1_fixed8_pool_projected_fusion
        )
        self.cross_feature_group_weighted_max_pool_fusion = (
            cross_feature_group_weighted_max_pool_fusion
        )
        self.cross_feature_fusion_bottleneck_max_pool = (
            cross_feature_fusion_bottleneck_max_pool
        )
        self.cross_feature_fusion_bottleneck_max_pool_kernel = (
            cross_feature_fusion_bottleneck_max_pool_kernel
        )
        self.cross_feature_x1_dual_resolution_spatial_pool = (
            cross_feature_x1_dual_resolution_spatial_pool
        )
        self.cross_feature_x1_avg_max_spatial_pool = (
            cross_feature_x1_avg_max_spatial_pool
        )
        self.cross_feature_x1_fixed_avg_max_pool_fusion = (
            cross_feature_x1_fixed_avg_max_pool_fusion
        )
        self.cross_feature_x1_spatial_pool_local_fusion = (
            cross_feature_x1_spatial_pool_local_fusion
        )
        self.cross_feature_x1_spatial_pool_axial_local_fusion = (
            cross_feature_x1_spatial_pool_axial_local_fusion
        )
        self.cross_feature_x1_spatial_pool_axial_weighted_sum = (
            cross_feature_x1_spatial_pool_axial_weighted_sum
        )
        self.cross_feature_x1_spatial_pool_adaptive_fusion = (
            cross_feature_x1_spatial_pool_adaptive_fusion
        )
        self.cross_feature_x1_spatial_pool_sobel_fusion = (
            cross_feature_x1_spatial_pool_sobel_fusion
        )
        self.cross_feature_x2_sobel_residual = cross_feature_x2_sobel_residual
        self.cross_feature_x123_spatial_pool = cross_feature_x123_spatial_pool
        self.cross_feature_x123_spatial_max_pool_kernel = (
            cross_feature_x123_spatial_max_pool_kernel
        )
        self.cross_feature_x123_spatial_alpha = cross_feature_x123_spatial_alpha
        self.cross_feature_x4_spatial_pool = cross_feature_x4_spatial_pool
        self.cross_feature_x1_spatial_pool_sigmoid = (
            cross_feature_x1_spatial_pool_sigmoid
        )
        self.cross_feature_x1_spatial_pool_alpha = (
            cross_feature_x1_spatial_pool_alpha
        )
        self.cross_feature_x1_spatial_pool_learnable_scale = (
            cross_feature_x1_spatial_pool_learnable_scale
        )
        self.pooled_cross_axis_gate = pooled_cross_axis_gate
        self.pooled_cross_axis_spatial_residual = (
            pooled_cross_axis_spatial_residual
        )
        self.cross_feature_gate_sigmoid = cross_feature_gate_sigmoid
        self.cross_feature_gate_kernel = cross_feature_gate_kernel
        self.cross_feature_group_count = (
            4 if self.cross_feature_gate_all_groups else 3
        )

        def directional_convs(kernel_size, orientation, channel_mixing,
                              pointwise_first=False):
            if orientation == 'horizontal':
                kernel = (1, kernel_size)
                padding = (0, kernel_size // 2)
            else:
                kernel = (kernel_size, 1)
                padding = (kernel_size // 2, 0)
            depthwise = nn.Conv2d(
                c_dim_in, c_dim_in, kernel_size=kernel, padding=padding,
                groups=c_dim_in, bias=True
            )
            if not channel_mixing:
                return depthwise
            pointwise = nn.Conv2d(
                c_dim_in, c_dim_in, kernel_size=1, bias=True
            )
            if pointwise_first:
                return nn.Sequential(
                    pointwise,
                    nn.GELU(),
                    depthwise,
                )
            return nn.Sequential(
                depthwise,
                nn.GELU(),
                pointwise,
            )

        # The X234-local ablation only needs directional H/V features for x1;
        # its x2/x3/x4 outputs use separate local 3x3 projectors below.
        # Otherwise, a shared projector reuses its weights across groups.
        feature_projector_count = (
            1 if (self.share_feature_projectors
                  or self.cross_feature_x234_local_projectors)
            else self.cross_feature_group_count
        )
        feature_projector_kernel_sizes = self.feature_kernel_sizes
        if self.cross_feature_gate_all_groups:
            # x4 receives the same directional processing as x1/x2/x3.  The
            # fourth feature projector uses the final configured kernel size.
            feature_projector_kernel_sizes += (self.feature_kernel_sizes[-1],)
        self.feature_conv_1x3 = nn.ModuleList([
            directional_convs(
                kernel_size, 'horizontal', feature_channel_mixing,
                pointwise_first=feature_pointwise_first,
            )
            for kernel_size in feature_projector_kernel_sizes[:feature_projector_count]
        ])
        self.feature_conv_3x1 = nn.ModuleList([
            directional_convs(
                kernel_size, 'vertical', feature_channel_mixing,
                pointwise_first=feature_pointwise_first,
            )
            for kernel_size in feature_projector_kernel_sizes[:feature_projector_count]
        ])
        if self.cross_feature_gate:
            # Projectors are either shared by x1/x2/x3 or independently
            # learned per group. ``directional`` keeps separate local
            # projectors for the two target directions: the 1x3 projector
            # receives F_3x1 and gates F_1x3, while the 3x1 projector receives
            # F_1x3 and gates F_3x1. ``spatial`` shares one local 3x3
            # projector across both directions.
            cross_feature_projector_count = (
                1 if (self.share_cross_feature_projector
                      or self.cross_feature_x234_local_projectors)
                else self.cross_feature_group_count
            )
            if self.cross_feature_gate_kernel == 'directional':
                self.cross_feature_projection_1x3 = nn.ModuleList([
                    directional_convs(3, 'horizontal', channel_mixing=True)
                    for _ in range(cross_feature_projector_count)
                ])
                self.cross_feature_projection_3x1 = nn.ModuleList([
                    directional_convs(3, 'vertical', channel_mixing=True)
                    for _ in range(cross_feature_projector_count)
                ])
            elif self.cross_feature_gate_kernel == 'spatial':
                self.cross_feature_projection = nn.ModuleList([
                    nn.Sequential(
                        nn.Conv2d(
                            c_dim_in, c_dim_in, kernel_size=3, padding=1,
                            groups=c_dim_in, bias=True,
                        ),
                        nn.GELU(),
                        nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
                    )
                    for _ in range(cross_feature_projector_count)
                ])
            else:
                # The original cross-shared gate: one 1x1 projector for both
                # directions (and, when selected, all three feature groups).
                self.cross_feature_projection = nn.ModuleList([
                    nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True)
                    for _ in range(cross_feature_projector_count)
                ])
            if self.cross_feature_residual_scaling:
                # One coefficient for each directional branch in x1, x2, x3.
                # Zero initialization makes this branch exactly feature-only at
                # the first forward pass.
                self.cross_feature_scale_1x3 = nn.Parameter(
                    torch.zeros(self.cross_feature_group_count)
                )
                self.cross_feature_scale_3x1 = nn.Parameter(
                    torch.zeros(self.cross_feature_group_count)
                )
            if self.cross_feature_residual_fusion:
                # Concat [H_i, V_i] has 2*c_dim_in channels.  In shared mode,
                # one 1x1 fusion projector is reused by x1/x2/x3.
                self.cross_feature_fusion_projection = nn.ModuleList([
                    nn.Conv2d(2 * c_dim_in, c_dim_in, kernel_size=1, bias=True)
                    for _ in range(cross_feature_projector_count)
                ])
            if self.cross_feature_postmix:
                # Unlike the gate projector, these mixers are deliberately
                # group-specific.  They are reset to identity after model-wide
                # initialization so this ablation starts as cross-share.
                self.cross_feature_postmix_projection = nn.ModuleList([
                    nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True)
                    for _ in range(3)
                ])
            if self.cross_feature_local_postmix:
                # Each group gets local spatial refinement after cross-feature
                # fusion; this mixer is deliberately not shared across groups.
                self.cross_feature_local_postmix_projection = nn.ModuleList([
                    nn.Sequential(
                        nn.Conv2d(
                            c_dim_in, c_dim_in, kernel_size=3, padding=1,
                            groups=c_dim_in, bias=True,
                        ),
                        nn.GELU(),
                        nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
                    )
                    for _ in range(3)
                ])
            if self.cross_feature_x1_spatial_pool:
                # A compact XY spatial branch for x1 only.  It restores
                # low-resolution spatial context without reintroducing the
                # learned spatial-prior tensor used by the paper GHPA.
                if self.cross_feature_x1_fixed_avg_max_pool_fusion:
                    kernel_size = self.cross_feature_x1_spatial_max_pool_kernel
                    self.x1_fixed_avg_pool = nn.AvgPool2d(
                        kernel_size=kernel_size, stride=kernel_size,
                    )
                    self.x1_fixed_max_pool = nn.MaxPool2d(
                        kernel_size=kernel_size, stride=kernel_size,
                    )
                    self.x1_fixed_avg_norm = LayerNorm(
                        c_dim_in, eps=1e-6, data_format='channels_first'
                    )
                    self.x1_fixed_max_norm = LayerNorm(
                        c_dim_in, eps=1e-6, data_format='channels_first'
                    )
                    self.x1_fixed_avg_max_fusion = nn.Conv2d(
                        2 * c_dim_in, c_dim_in, kernel_size=1, bias=True,
                    )
                elif self.cross_feature_x1_spatial_max_pool_kernel is None:
                    self.x1_spatial_pool = nn.AdaptiveAvgPool2d((8, 8))
                else:
                    # Fixed, non-overlapping context windows match EGE-UNet's
                    # encoder downsampling: kernel_size == stride, no padding.
                    kernel_size = self.cross_feature_x1_spatial_max_pool_kernel
                    pool_class = (
                        nn.MaxPool2d
                        if self.cross_feature_x1_spatial_fixed_pool_mode == 'max'
                        else nn.AvgPool2d
                    )
                    self.x1_spatial_pool = pool_class(
                        kernel_size=kernel_size, stride=kernel_size
                    )
                if (self.cross_feature_x1_spatial_max_pool
                        or self.cross_feature_x1_avg_max_spatial_pool):
                    self.x1_spatial_max_pool = nn.AdaptiveMaxPool2d((8, 8))
                if self.cross_feature_x1_spatial_low_rank_projection:
                    # Factor the original c-by-c pointwise projector without
                    # an intermediate activation, preserving a true rank-r
                    # linear projection after the existing DWConv + GELU.
                    low_rank_dim = math.ceil(c_dim_in / 4)
                    self.x1_spatial_projection = nn.Sequential(
                        nn.Conv2d(
                            c_dim_in, c_dim_in, kernel_size=3, padding=1,
                            groups=c_dim_in, bias=True,
                        ),
                        nn.GELU(),
                        nn.Conv2d(
                            c_dim_in, low_rank_dim, kernel_size=1, bias=True,
                        ),
                        nn.Conv2d(
                            low_rank_dim, c_dim_in, kernel_size=1, bias=True,
                        ),
                    )
                else:
                    self.x1_spatial_projection = nn.Sequential(
                        nn.Conv2d(
                            c_dim_in, c_dim_in, kernel_size=3, padding=1,
                            groups=c_dim_in, bias=True,
                        ),
                        nn.GELU(),
                        nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
                    )
                if self.cross_feature_x1_spatial_pool_sobel_fusion:
                    # Preserve fixed 3x3 Sobel boundary responses per channel.
                    # The learned 1x1 projection mixes Gx/Gy back to C before
                    # fusing them with the existing restored AvgPool map.
                    sobel_x = torch.tensor([
                        [-1.0, 0.0, 1.0],
                        [-2.0, 0.0, 2.0],
                        [-1.0, 0.0, 1.0],
                    ]).reshape(1, 1, 3, 3)
                    sobel_y = torch.tensor([
                        [-1.0, -2.0, -1.0],
                        [0.0, 0.0, 0.0],
                        [1.0, 2.0, 1.0],
                    ]).reshape(1, 1, 3, 3)
                    self.register_buffer(
                        'x1_sobel_kernel_x', sobel_x.repeat(c_dim_in, 1, 1, 1)
                    )
                    self.register_buffer(
                        'x1_sobel_kernel_y', sobel_y.repeat(c_dim_in, 1, 1, 1)
                    )
                    self.x1_sobel_projection = nn.Conv2d(
                        2 * c_dim_in, c_dim_in, kernel_size=1, bias=True,
                    )
                    self.x1_sobel_fusion = nn.Conv2d(
                        2 * c_dim_in, c_dim_in, kernel_size=1, bias=True,
                    )
            if self.cross_feature_x2_sobel_residual:
                # X2 keeps the original cross-share path. This parallel
                # residual converts fixed Gx/Gy responses to edge magnitude,
                # then refines the resulting C-channel mask locally.
                sobel_x = torch.tensor([
                    [-1.0, 0.0, 1.0],
                    [-2.0, 0.0, 2.0],
                    [-1.0, 0.0, 1.0],
                ]).reshape(1, 1, 3, 3)
                sobel_y = torch.tensor([
                    [-1.0, -2.0, -1.0],
                    [0.0, 0.0, 0.0],
                    [1.0, 2.0, 1.0],
                ]).reshape(1, 1, 3, 3)
                self.register_buffer(
                    'x2_sobel_kernel_x', sobel_x.repeat(c_dim_in, 1, 1, 1)
                )
                self.register_buffer(
                    'x2_sobel_kernel_y', sobel_y.repeat(c_dim_in, 1, 1, 1)
                )
                self.x2_sobel_projection = nn.Sequential(
                    nn.Conv2d(
                        c_dim_in, c_dim_in, kernel_size=3, padding=1,
                        groups=c_dim_in, bias=True,
                    ),
                    nn.GELU(),
                    nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
                )
            if self.cross_feature_x1_half_resolution_pool_fusion:
                # Fuse detail at X1's native resolution with a context map
                # produced at half resolution. Both paths are depth-wise to
                # isolate the impact of the two-resolution spatial fusion.
                self.x1_half_resolution_local_dwconv = nn.Conv2d(
                    c_dim_in, c_dim_in, kernel_size=3, padding=1,
                    groups=c_dim_in, bias=True,
                )
                self.x1_half_resolution_pool = nn.AvgPool2d(
                    kernel_size=2, stride=2
                )
                self.x1_half_resolution_pooled_dwconv = nn.Conv2d(
                    c_dim_in, c_dim_in, kernel_size=3, padding=1,
                    groups=c_dim_in, bias=True,
                )
                self.x1_half_resolution_local_norm = LayerNorm(
                    c_dim_in, eps=1e-6, data_format='channels_first'
                )
                self.x1_half_resolution_pooled_norm = LayerNorm(
                    c_dim_in, eps=1e-6, data_format='channels_first'
                )
                self.x1_half_resolution_fusion = nn.Conv2d(
                    2 * c_dim_in, c_dim_in, kernel_size=1, bias=True,
                )
            if self.cross_feature_x1_half_resolution_pool_projected_fusion:
                # This matched two-resolution branch adds a pointwise channel
                # projection after each depth-wise spatial transform.
                self.x1_half_projected_local_projection = nn.Sequential(
                    nn.Conv2d(
                        c_dim_in, c_dim_in, kernel_size=3, padding=1,
                        groups=c_dim_in, bias=True,
                    ),
                    nn.GELU(),
                    nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
                )
                self.x1_half_projected_pool = nn.AvgPool2d(
                    kernel_size=2, stride=2
                )
                self.x1_half_projected_pooled_projection = nn.Sequential(
                    nn.Conv2d(
                        c_dim_in, c_dim_in, kernel_size=3, padding=1,
                        groups=c_dim_in, bias=True,
                    ),
                    nn.GELU(),
                    nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
                )
                self.x1_half_projected_local_norm = LayerNorm(
                    c_dim_in, eps=1e-6, data_format='channels_first'
                )
                self.x1_half_projected_pooled_norm = LayerNorm(
                    c_dim_in, eps=1e-6, data_format='channels_first'
                )
                self.x1_half_projected_fusion = nn.Conv2d(
                    2 * c_dim_in, c_dim_in, kernel_size=1, bias=True,
                )
            if self.cross_feature_x1_fixed8_pool_projected_fusion:
                # This matches the projected half-resolution fusion, except
                # its context branch is always pooled to the 8x8 reference map.
                self.x1_fixed8_projected_local_projection = nn.Sequential(
                    nn.Conv2d(
                        c_dim_in, c_dim_in, kernel_size=3, padding=1,
                        groups=c_dim_in, bias=True,
                    ),
                    nn.GELU(),
                    nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
                )
                self.x1_fixed8_projected_pool = nn.AdaptiveAvgPool2d((8, 8))
                self.x1_fixed8_projected_pooled_projection = nn.Sequential(
                    nn.Conv2d(
                        c_dim_in, c_dim_in, kernel_size=3, padding=1,
                        groups=c_dim_in, bias=True,
                    ),
                    nn.GELU(),
                    nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
                )
                self.x1_fixed8_projected_local_norm = LayerNorm(
                    c_dim_in, eps=1e-6, data_format='channels_first'
                )
                self.x1_fixed8_projected_pooled_norm = LayerNorm(
                    c_dim_in, eps=1e-6, data_format='channels_first'
                )
                self.x1_fixed8_projected_fusion = nn.Conv2d(
                    2 * c_dim_in, c_dim_in, kernel_size=1, bias=True,
                )
            if self.cross_feature_group_weighted_max_pool_fusion:
                # Four processed group outputs are condensed to C/4 channels
                # with a convex learned sum. MaxPool keeps their strongest
                # spatial responses before expansion to the concatenated C map.
                self.group_weighted_max_pool = nn.AdaptiveMaxPool2d((8, 8))
                self.group_weighted_max_pool_weights = nn.Parameter(
                    torch.zeros(4)
                )
                self.group_weighted_max_pool_projection = nn.Sequential(
                    nn.Conv2d(
                        c_dim_in, c_dim_in, kernel_size=3, padding=1,
                        groups=c_dim_in, bias=True,
                    ),
                    nn.GELU(),
                    nn.Conv2d(c_dim_in, dim_in, kernel_size=1, bias=True),
                )
            if self.cross_feature_fusion_bottleneck_max_pool:
                # Fusion is compressed at native resolution before MaxPool.
                # The context branch is either adaptive 8x8 pooling or an
                # EGE-style fixed-window MaxPool, then returns to C channels.
                self.fusion_bottleneck_reduce = nn.Conv2d(
                    dim_in, c_dim_in, kernel_size=1, bias=True,
                )
                if self.cross_feature_fusion_bottleneck_max_pool_kernel is None:
                    self.fusion_bottleneck_max_pool = nn.AdaptiveMaxPool2d(
                        (8, 8)
                    )
                else:
                    kernel_size = self.cross_feature_fusion_bottleneck_max_pool_kernel
                    self.fusion_bottleneck_max_pool = nn.MaxPool2d(
                        kernel_size=kernel_size, stride=kernel_size,
                    )
                self.fusion_bottleneck_projection = nn.Sequential(
                    nn.Conv2d(
                        c_dim_in, c_dim_in, kernel_size=3, padding=1,
                        groups=c_dim_in, bias=True,
                    ),
                    nn.GELU(),
                    nn.Conv2d(c_dim_in, dim_in, kernel_size=1, bias=True),
                )
            if self.cross_feature_x1_dual_resolution_spatial_pool:
                # Only enabled in blocks whose X1 map is at least 16x16.
                # The existing 8x8 branch remains the coarse-context path.
                self.x1_spatial_pool_16 = nn.AdaptiveAvgPool2d((16, 16))
                self.x1_spatial_projection_16 = nn.Sequential(
                    nn.Conv2d(
                        c_dim_in, c_dim_in, kernel_size=3, padding=1,
                        groups=c_dim_in, bias=True,
                    ),
                    nn.GELU(),
                    nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
                )
                self.x1_spatial_norm_16 = LayerNorm(
                    c_dim_in, eps=1e-6, data_format='channels_first'
                )
                self.x1_spatial_norm_8 = LayerNorm(
                    c_dim_in, eps=1e-6, data_format='channels_first'
                )
                self.x1_spatial_dual_fusion = nn.Conv2d(
                    2 * c_dim_in, c_dim_in, kernel_size=1, bias=True,
                )
            if self.cross_feature_x1_avg_max_spatial_pool:
                # Reuse the original 8x8 projector for both pool statistics.
                # This isolates the effect of preserving sparse salient
                # activations with MaxPool, without adding a learned mixer.
                self.x1_spatial_avg_norm = LayerNorm(
                    c_dim_in, eps=1e-6, data_format='channels_first'
                )
                self.x1_spatial_max_norm = LayerNorm(
                    c_dim_in, eps=1e-6, data_format='channels_first'
                )
            if self.cross_feature_x1_spatial_pool_local_fusion:
                # The regular variant projects X1 locally. The axial variant
                # reuses H1 + V1 from cross-share, so it needs no local
                # convolutional projector.
                if not (
                        self.cross_feature_x1_spatial_pool_axial_local_fusion
                        or self.cross_feature_x1_spatial_pool_axial_weighted_sum
                ):
                    self.x1_local_projection = nn.Sequential(
                        nn.Conv2d(
                            c_dim_in, c_dim_in, kernel_size=3, padding=1,
                            groups=c_dim_in, bias=True,
                        ),
                        nn.GELU(),
                        nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
                    )
                # Normalize local and coarse maps separately before their
                # 1x1 fusion, regardless of the local-map source.
                self.x1_local_norm = LayerNorm(
                    c_dim_in, eps=1e-6, data_format='channels_first'
                )
                self.x1_spatial_norm = LayerNorm(
                    c_dim_in, eps=1e-6, data_format='channels_first'
                )
                self.x1_spatial_fusion = nn.Conv2d(
                    2 * c_dim_in, c_dim_in, kernel_size=1, bias=True,
                )
                if self.cross_feature_x1_spatial_pool_axial_weighted_sum:
                    # sigmoid(0) = 0.5 starts from the original H1 + V1
                    # direction after LayerNorm, while learning their ratio.
                    self.x1_axial_weight_logit = nn.Parameter(torch.zeros(1))
            if self.cross_feature_x1_spatial_pool_adaptive_fusion:
                # A per-image scalar chooses between the original coarse
                # residual M8 and the local-fusion residual R1.
                self.x1_spatial_scale_gate = nn.Conv2d(
                    2 * c_dim_in, 1, kernel_size=1, bias=True,
                )
            if self.cross_feature_x1_spatial_pool_alpha:
                # Keep the sigmoid variant functionally identical to
                # cross-share at initialization.  Alpha learns how much
                # of its bounded XY branch should be injected.
                self.x1_spatial_scale = nn.Parameter(torch.zeros(1))
            if self.cross_feature_x1_spatial_pool_learnable_scale:
                # A logit keeps the learned X1-residual coefficient strictly
                # in (0, 1).  sigmoid(12) is effectively the unscaled
                # residual at initialization while retaining a gradient.
                self.x1_spatial_residual_scale_logit = nn.Parameter(
                    torch.full((1,), 12.0)
                )
            if self.cross_feature_x123_spatial_pool:
                # x1/x2/x3 each receive their own coarse XY branch.  The
                # projectors deliberately remain group-specific, like the
                # directional feature projectors in the cross-share block.
                if self.cross_feature_x123_spatial_max_pool_kernel is None:
                    self.x123_spatial_pool = nn.AdaptiveAvgPool2d((8, 8))
                else:
                    kernel_size = self.cross_feature_x123_spatial_max_pool_kernel
                    self.x123_spatial_pool = nn.MaxPool2d(
                        kernel_size=kernel_size, stride=kernel_size,
                    )
                self.x123_spatial_projection = nn.ModuleList([
                    nn.Sequential(
                        nn.Conv2d(
                            c_dim_in, c_dim_in, kernel_size=3, padding=1,
                            groups=c_dim_in, bias=True,
                        ),
                        nn.GELU(),
                        nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
                    )
                    for _ in range(3)
                ])
                if self.cross_feature_x123_spatial_alpha:
                    # Begin as the successful X1-only spatial injection while
                    # allowing x2/x3 self-priors to grow from a negligible
                    # contribution independently in every GHPA block.
                    self.x123_spatial_scale = nn.Parameter(
                        torch.tensor([1.0, 1e-5, 1e-5])
                    )
            if self.cross_feature_x4_spatial_pool:
                # Preserve x4's paper branch and add one coarse XY residual.
                self.x4_spatial_pool = nn.AdaptiveAvgPool2d((8, 8))
                self.x4_spatial_projection = nn.Sequential(
                    nn.Conv2d(
                        c_dim_in, c_dim_in, kernel_size=3, padding=1,
                        groups=c_dim_in, bias=True,
                    ),
                    nn.GELU(),
                    nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
                )
            if self.cross_feature_x234_local_projectors:
                # x2, x3, and x4 have independent local XY projectors. The
                # order deliberately differs from the paper x4 branch:
                # DWConv3x3 -> GELU -> Conv1x1.
                self.x234_local_projection = nn.ModuleList([
                    nn.Sequential(
                        nn.Conv2d(
                            c_dim_in, c_dim_in, kernel_size=3, padding=1,
                            groups=c_dim_in, bias=True,
                        ),
                        nn.GELU(),
                        nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
                    )
                    for _ in range(3)
                ])
            if self.cross_feature_all_groups_dilated_local:
                # Every cross-shared group receives an additive local branch.
                # Its dilation is selected from the feature-map resolution.
                self.cross_feature_dilated_local_projection = nn.ModuleList([
                    nn.Sequential(
                        nn.Conv2d(
                            c_dim_in, c_dim_in, kernel_size=3,
                            padding=rate, dilation=rate, groups=c_dim_in,
                            bias=True,
                        ),
                        nn.GELU(),
                        nn.Conv2d(
                            c_dim_in, c_dim_in, kernel_size=1, bias=True,
                        ),
                    )
                    for rate in self.cross_feature_all_groups_dilation_rates
                ])
            if self.cross_feature_all_groups_x4_avg_pool:
                # X4 alone receives fixed-window average-pooled XY context.
                # The restored mask modulates X4 and is added after its
                # cross-share and local-dilated residuals.
                pool_stride = self.cross_feature_all_groups_x4_avg_pool_stride
                self.x4_all_groups_avg_pool = nn.AvgPool2d(
                    kernel_size=pool_stride, stride=pool_stride,
                )
                self.x4_all_groups_avg_projection = nn.Sequential(
                    nn.Conv2d(
                        c_dim_in, c_dim_in, kernel_size=3, padding=1,
                        groups=c_dim_in, bias=True,
                    ),
                    nn.GELU(),
                    nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
                )
        if self.pooled_cross_axis_gate:
            # Each directional group generates its own two raw cross-axis
            # gates from an 8x8 pooled version of its input.  The pointwise
            # projections and directional depthwise filters are intentionally
            # not shared between x1, x2, and x3.
            self.pooled_cross_axis_pool = nn.AdaptiveAvgPool2d((8, 8))

            def pooled_directional_gate(kernel_size, orientation):
                if orientation == 'horizontal':
                    kernel = (1, kernel_size)
                    padding = (0, kernel_size // 2)
                else:
                    kernel = (kernel_size, 1)
                    padding = (kernel_size // 2, 0)
                return nn.Sequential(
                    nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
                    nn.GELU(),
                    nn.Conv2d(
                        c_dim_in, c_dim_in, kernel_size=kernel,
                        padding=padding, groups=c_dim_in, bias=True,
                    ),
                )

            self.pooled_cross_axis_gate_1x3 = nn.ModuleList([
                pooled_directional_gate(3, 'horizontal') for _ in range(3)
            ])
            self.pooled_cross_axis_gate_3x1 = nn.ModuleList([
                pooled_directional_gate(3, 'vertical') for _ in range(3)
            ])
            if self.pooled_cross_axis_spatial_residual:
                # M_i is an independent coarse XY residual for each group.
                # It follows the original x1 spatial-pool branch: DWConv3x3
                # -> GELU -> Conv1x1.
                self.pooled_cross_axis_spatial_projection = nn.ModuleList([
                    nn.Sequential(
                        nn.Conv2d(
                            c_dim_in, c_dim_in, kernel_size=3, padding=1,
                            groups=c_dim_in, bias=True,
                        ),
                        nn.GELU(),
                        nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
                    )
                    for _ in range(3)
                ])
        if self.cross_feature_qkv_attention:
            # One-head, dual cross-axis attention.  The same Q/K/V/output
            # projectors are used by x1/x2/x3 when sharing is enabled.  There
            # are intentionally no multi-scale or local attention convolutions
            # in this ablation.
            cross_feature_projector_count = (
                1 if self.share_cross_feature_projector else 3
            )
            self.cross_feature_q_projection = nn.ModuleList([
                nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True)
                for _ in range(cross_feature_projector_count)
            ])
            self.cross_feature_k_projection = nn.ModuleList([
                nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True)
                for _ in range(cross_feature_projector_count)
            ])
            self.cross_feature_v_projection = nn.ModuleList([
                nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True)
                for _ in range(cross_feature_projector_count)
            ])
            self.cross_feature_out_projection = nn.ModuleList([
                nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True)
                for _ in range(cross_feature_projector_count)
            ])
            # One temperature and one residual scale per shared projector.
            # gamma=0 makes the initial forward pass exactly feature-only.
            self.cross_feature_qkv_temperature = nn.ParameterList([
                nn.Parameter(torch.ones(1))
                for _ in range(cross_feature_projector_count)
            ])
            self.cross_feature_qkv_gamma = nn.ParameterList([
                nn.Parameter(torch.zeros(1))
                for _ in range(cross_feature_projector_count)
            ])
        if self.cross_feature_hybrid_avgpool_prior:
            # Post-mix hybrid spatial fusion. The ordinary GSAB cross-share
            # forms four C/4-channel group outputs first. Their concatenation
            # is mixed, split into equal halves, and modulated respectively by
            # image-conditioned AvgPool context and a learned XY prior.
            hybrid_channels = dim_in // 2
            self.hybrid_mix_projection = nn.Conv2d(
                dim_in, dim_in, kernel_size=1, bias=True,
            )
            self.hybrid_avg_pool = nn.AvgPool2d(
                kernel_size=self.cross_feature_hybrid_avgpool_stride,
                stride=self.cross_feature_hybrid_avgpool_stride,
            )

            def hybrid_projection():
                return nn.Sequential(
                    nn.Conv2d(
                        hybrid_channels, hybrid_channels, kernel_size=3,
                        padding=1, groups=hybrid_channels, bias=True,
                    ),
                    nn.GELU(),
                    nn.Conv2d(
                        hybrid_channels, hybrid_channels, kernel_size=1,
                        bias=True,
                    ),
                )

            self.hybrid_avg_projection = hybrid_projection()
            self.hybrid_prior = nn.Parameter(
                torch.ones(1, hybrid_channels, x, y)
            )
            self.hybrid_prior_projection = hybrid_projection()
            self.hybrid_input_norm = LayerNorm(
                dim_in, eps=1e-6, data_format='channels_first'
            )
            self.hybrid_concat_norm = LayerNorm(
                dim_in, eps=1e-6, data_format='channels_first'
            )
            self.hybrid_fusion_projection = nn.Conv2d(
                dim_in, dim_in, kernel_size=1, bias=True,
            )
        if self.use_spatial_prior:
            self.prior_conv_3x1 = nn.ModuleList([
                directional_convs(3, 'vertical', prior_channel_mixing)
                for _ in range(3)
            ])
            self.prior_conv_1x3 = nn.ModuleList([
                directional_convs(3, 'horizontal', prior_channel_mixing)
                for _ in range(3)
            ])

        if self.gated_spatial_modulation and self.use_spatial_prior:
            # Normalize each prior before its sigmoid so that its scale cannot
            # directly amplify a feature branch.  The residual gates start at
            # zero, making the first forward pass feature-only; the model can
            # then learn how much each directional prior should contribute.
            self.prior_norm_3x1 = nn.ModuleList([
                LayerNorm(c_dim_in, eps=1e-6, data_format='channels_first')
                for _ in range(3)
            ])
            self.prior_norm_1x3 = nn.ModuleList([
                LayerNorm(c_dim_in, eps=1e-6, data_format='channels_first')
                for _ in range(3)
            ])
            self.gate_1x3 = nn.Parameter(torch.zeros(3))
            self.gate_3x1 = nn.Parameter(torch.zeros(3))

        # The original independent Group-4 branch is not present when x4
        # participates in the shared cross-feature gate.
        if (not self.cross_feature_gate_all_groups
                and not self.cross_feature_x234_local_projectors):
            self.dw = nn.Sequential(
                nn.Conv2d(c_dim_in, c_dim_in, 1),
                nn.GELU(),
                nn.Conv2d(c_dim_in, c_dim_in, kernel_size=3, padding=1,
                          groups=c_dim_in)
            )
        self.norm1 = LayerNorm(dim_in, eps=1e-6, data_format='channels_first')
        # The hybrid branch normalizes F and the concatenated two-branch
        # representation internally, so it intentionally has no final LN2.
        self.norm2 = (
            None if self.cross_feature_hybrid_avgpool_prior
            else LayerNorm(dim_in, eps=1e-6, data_format='channels_first')
        )
        self.ldw = nn.Sequential(
            nn.Conv2d(dim_in, dim_in, kernel_size=3, padding=1, groups=dim_in),
            nn.GELU(),
            nn.Conv2d(dim_in, dim_out, 1),
        )

    def _cross_axis_qkv_attention(self, feature_1x3, feature_3x1,
                                  projector_index):
        """Return one-head dual cross-axis attention for a directional pair.

        The height attention uses queries from the vertical branch and
        keys/values from the horizontal branch.  The width attention reverses
        this pairing.  Flattening the non-attended axis into the embedding
        dimension produces HxH and WxW attention maps, respectively.
        """
        b, c, h, w = feature_1x3.shape
        q_projector = self.cross_feature_q_projection[projector_index]
        k_projector = self.cross_feature_k_projection[projector_index]
        v_projector = self.cross_feature_v_projection[projector_index]

        # Height-axis: Q from vertical features, K/V from horizontal features.
        q_height = q_projector(feature_3x1).permute(0, 2, 1, 3).reshape(
            b, h, c * w
        )
        k_height = k_projector(feature_1x3).permute(0, 2, 1, 3).reshape(
            b, h, c * w
        )
        v_height = v_projector(feature_1x3).permute(0, 2, 1, 3).reshape(
            b, h, c * w
        )
        q_height = F.normalize(q_height, dim=-1)
        k_height = F.normalize(k_height, dim=-1)
        attention_height = torch.matmul(q_height, k_height.transpose(-2, -1))
        attention_height = (
            attention_height * self.cross_feature_qkv_temperature[projector_index]
        ).softmax(dim=-1)
        out_height = torch.matmul(attention_height, v_height)
        out_height = out_height.reshape(b, h, c, w).permute(0, 2, 1, 3)

        # Width-axis: Q from horizontal features, K/V from vertical features.
        q_width = q_projector(feature_1x3).permute(0, 3, 1, 2).reshape(
            b, w, c * h
        )
        k_width = k_projector(feature_3x1).permute(0, 3, 1, 2).reshape(
            b, w, c * h
        )
        v_width = v_projector(feature_3x1).permute(0, 3, 1, 2).reshape(
            b, w, c * h
        )
        q_width = F.normalize(q_width, dim=-1)
        k_width = F.normalize(k_width, dim=-1)
        attention_width = torch.matmul(q_width, k_width.transpose(-2, -1))
        attention_width = (
            attention_width * self.cross_feature_qkv_temperature[projector_index]
        ).softmax(dim=-1)
        out_width = torch.matmul(attention_width, v_width)
        out_width = out_width.reshape(b, w, c, h).permute(0, 2, 3, 1)

        attention_out = self.cross_feature_out_projection[projector_index](
            out_height + out_width
        )
        return self.cross_feature_qkv_gamma[projector_index] * attention_out

    def reset_cross_feature_postmix(self):
        """Make each post-fusion mixer an identity map at initialization."""
        if not self.cross_feature_postmix:
            return
        for projector in self.cross_feature_postmix_projection:
            nn.init.dirac_(projector.weight)
            if projector.bias is not None:
                nn.init.zeros_(projector.bias)

    def reset_x1_spatial_adaptive_fusion_gate(self):
        """Start adaptive coarse/local fusion from an equal 0.5 mixture."""
        if not self.cross_feature_x1_spatial_pool_adaptive_fusion:
            return
        nn.init.zeros_(self.x1_spatial_scale_gate.weight)
        if self.x1_spatial_scale_gate.bias is not None:
            nn.init.zeros_(self.x1_spatial_scale_gate.bias)

    def forward(self, x):
        x1, x2, x3, x4 = torch.chunk(self.norm1(x), 4, dim=1)
        if self.cross_feature_x234_local_projectors:
            groups = (x1,)
        elif self.cross_feature_gate_all_groups:
            groups = (x1, x2, x3, x4)
        else:
            groups = (x1, x2, x3)
        outputs = []
        x1_spatial = None
        x1_axial_coarse_map = None
        if self.cross_feature_x1_fixed8_pool_projected_fusion:
            local_map = self.x1_fixed8_projected_local_projection(x1)
            local_map = self.x1_fixed8_projected_local_norm(x1 * local_map)
            pooled_map = self.x1_fixed8_projected_pooled_projection(
                self.x1_fixed8_projected_pool(x1)
            )
            pooled_map = F.interpolate(
                pooled_map, size=x1.shape[2:], mode='bilinear',
                align_corners=True,
            )
            pooled_map = self.x1_fixed8_projected_pooled_norm(x1 * pooled_map)
            x1_spatial = self.x1_fixed8_projected_fusion(torch.cat(
                [local_map, pooled_map], dim=1,
            ))
        elif self.cross_feature_x1_half_resolution_pool_projected_fusion:
            local_map = self.x1_half_projected_local_projection(x1)
            local_map = self.x1_half_projected_local_norm(x1 * local_map)
            pooled_map = self.x1_half_projected_pooled_projection(
                self.x1_half_projected_pool(x1)
            )
            pooled_map = F.interpolate(
                pooled_map, size=x1.shape[2:], mode='bilinear',
                align_corners=True,
            )
            pooled_map = self.x1_half_projected_pooled_norm(x1 * pooled_map)
            x1_spatial = self.x1_half_projected_fusion(torch.cat(
                [local_map, pooled_map], dim=1,
            ))
        elif self.cross_feature_x1_half_resolution_pool_fusion:
            local_map = self.x1_half_resolution_local_dwconv(x1)
            local_map = self.x1_half_resolution_local_norm(
                x1 * local_map
            )
            pooled_map = self.x1_half_resolution_pooled_dwconv(
                self.x1_half_resolution_pool(x1)
            )
            pooled_map = F.interpolate(
                pooled_map, size=x1.shape[2:], mode='bilinear',
                align_corners=True,
            )
            pooled_map = self.x1_half_resolution_pooled_norm(
                x1 * pooled_map
            )
            x1_spatial = self.x1_half_resolution_fusion(torch.cat(
                [local_map, pooled_map], dim=1,
            ))
        elif self.cross_feature_x1_spatial_pool:
            if self.cross_feature_x1_fixed_avg_max_pool_fusion:
                avg_map = self.x1_fixed_avg_norm(self.x1_fixed_avg_pool(x1))
                max_map = self.x1_fixed_max_norm(self.x1_fixed_max_pool(x1))
                pooled_map = self.x1_fixed_avg_max_fusion(torch.cat(
                    [avg_map, max_map], dim=1,
                ))
            else:
                # Existing X1 ablations retain average pooling. The basic
                # max-pool variant selects the separately declared max branch.
                spatial_pool = (
                    self.x1_spatial_max_pool
                    if self.cross_feature_x1_spatial_max_pool
                    else self.x1_spatial_pool
                )
                pooled_map = spatial_pool(x1)
            spatial_map = self.x1_spatial_projection(pooled_map)
            spatial_map = F.interpolate(
                spatial_map, size=x1.shape[2:], mode='bilinear',
                align_corners=True,
            )
            if self.cross_feature_x1_spatial_pool_sobel_fusion:
                gx = F.conv2d(
                    x1, self.x1_sobel_kernel_x, padding=1, groups=x1.shape[1]
                )
                gy = F.conv2d(
                    x1, self.x1_sobel_kernel_y, padding=1, groups=x1.shape[1]
                )
                sobel_map = self.x1_sobel_projection(torch.cat([gx, gy], dim=1))
                residual_map = self.x1_sobel_fusion(torch.cat(
                    [sobel_map, spatial_map], dim=1,
                ))
                x1_spatial = x1 * residual_map
            elif self.cross_feature_x1_dual_resolution_spatial_pool:
                fine_map = self.x1_spatial_projection_16(
                    self.x1_spatial_pool_16(x1)
                )
                fine_map = F.interpolate(
                    fine_map, size=x1.shape[2:], mode='bilinear',
                    align_corners=True,
                )
                residual_map = self.x1_spatial_dual_fusion(torch.cat(
                    [self.x1_spatial_norm_16(fine_map),
                     self.x1_spatial_norm_8(spatial_map)],
                    dim=1,
                ))
                x1_spatial = x1 * residual_map
            elif self.cross_feature_x1_avg_max_spatial_pool:
                max_map = self.x1_spatial_projection(
                    self.x1_spatial_max_pool(x1)
                )
                max_map = F.interpolate(
                    max_map, size=x1.shape[2:], mode='bilinear',
                    align_corners=True,
                )
                residual_map = (
                    self.x1_spatial_avg_norm(spatial_map)
                    + self.x1_spatial_max_norm(max_map)
                )
                x1_spatial = x1 * residual_map
            elif self.cross_feature_x1_spatial_pool_local_fusion:
                if (self.cross_feature_x1_spatial_pool_axial_local_fusion
                        or self.cross_feature_x1_spatial_pool_axial_weighted_sum):
                    # H1/V1 are computed by the ordinary GSAB path below;
                    # delay local/coarse fusion until they are available.
                    x1_axial_coarse_map = spatial_map
                else:
                    local_map = self.x1_local_norm(
                        self.x1_local_projection(x1)
                    )
                    coarse_map = spatial_map
                    spatial_map = self.x1_spatial_norm(spatial_map)
                    residual_map = self.x1_spatial_fusion(torch.cat(
                        [local_map, spatial_map], dim=1,
                    ))
                    if self.cross_feature_x1_spatial_pool_adaptive_fusion:
                        magnitude = x1.abs()
                        scale_descriptor = torch.cat([
                            F.adaptive_avg_pool2d(magnitude, output_size=1),
                            F.adaptive_max_pool2d(magnitude, output_size=1),
                        ], dim=1)
                        gate = torch.sigmoid(
                            self.x1_spatial_scale_gate(scale_descriptor)
                        )
                        spatial_residual = (
                            gate * coarse_map + (1.0 - gate) * residual_map
                        )
                        x1_spatial = x1 * spatial_residual
                    else:
                        x1_spatial = x1 * residual_map
            elif self.cross_feature_x1_spatial_pool_sigmoid:
                spatial_map = torch.sigmoid(spatial_map)
                x1_spatial = x1 * spatial_map
            else:
                x1_spatial = x1 * spatial_map
            if (self.cross_feature_x1_spatial_pool_alpha
                    and not self.cross_feature_x1_spatial_pool_local_fusion):
                x1_spatial = self.x1_spatial_scale * x1_spatial
            if self.cross_feature_x1_spatial_pool_learnable_scale:
                x1_spatial = torch.sigmoid(
                    self.x1_spatial_residual_scale_logit
                ) * x1_spatial
        x2_sobel_residual = None
        if self.cross_feature_x2_sobel_residual:
            gx = F.conv2d(
                x2, self.x2_sobel_kernel_x, padding=1, groups=x2.shape[1]
            )
            gy = F.conv2d(
                x2, self.x2_sobel_kernel_y, padding=1, groups=x2.shape[1]
            )
            edge_magnitude = torch.sqrt(gx.square() + gy.square() + 1e-6)
            x2_mask = self.x2_sobel_projection(edge_magnitude)
            x2_sobel_residual = x2 * x2_mask
        x123_spatial = None
        if self.cross_feature_x123_spatial_pool:
            x123_spatial = []
            for i, (feature, projection) in enumerate(zip(
                    (x1, x2, x3), self.x123_spatial_projection)):
                spatial_map = projection(self.x123_spatial_pool(feature))
                spatial_map = F.interpolate(
                    spatial_map, size=feature.shape[2:], mode='bilinear',
                    align_corners=True,
                )
                spatial = feature * spatial_map
                if self.cross_feature_x123_spatial_alpha:
                    spatial = self.x123_spatial_scale[i] * spatial
                x123_spatial.append(spatial)
        x4_spatial = None
        if self.cross_feature_x4_spatial_pool:
            spatial_map = self.x4_spatial_projection(self.x4_spatial_pool(x4))
            spatial_map = F.interpolate(
                spatial_map, size=x4.shape[2:], mode='bilinear',
                align_corners=True,
            )
            x4_spatial = x4 * spatial_map
        x4_all_groups_spatial = None
        if self.cross_feature_all_groups_x4_avg_pool:
            spatial_map = self.x4_all_groups_avg_projection(
                self.x4_all_groups_avg_pool(x4)
            )
            spatial_map = F.interpolate(
                spatial_map, size=x4.shape[2:], mode='bilinear',
                align_corners=True,
            )
            x4_all_groups_spatial = x4 * spatial_map
        pooled_cross_axis_maps = None
        pooled_spatial_maps = None
        if self.pooled_cross_axis_gate:
            pooled_cross_axis_maps = []
            if self.pooled_cross_axis_spatial_residual:
                pooled_spatial_maps = []
            pooled_inputs = [
                self.pooled_cross_axis_pool(feature)
                for feature in (x1, x2, x3)
            ]
            for feature, pooled, gate_1x3, gate_3x1 in zip(
                    (x1, x2, x3), pooled_inputs,
                    self.pooled_cross_axis_gate_1x3,
                    self.pooled_cross_axis_gate_3x1):
                horizontal_map = F.interpolate(
                    gate_1x3(pooled), size=feature.shape[2:],
                    mode='bilinear', align_corners=True,
                )
                vertical_map = F.interpolate(
                    gate_3x1(pooled), size=feature.shape[2:],
                    mode='bilinear', align_corners=True,
                )
                pooled_cross_axis_maps.append((horizontal_map, vertical_map))
            if self.pooled_cross_axis_spatial_residual:
                for feature, pooled, projection in zip(
                        (x1, x2, x3), pooled_inputs,
                        self.pooled_cross_axis_spatial_projection):
                    spatial_map = projection(pooled)
                    spatial_map = F.interpolate(
                        spatial_map, size=feature.shape[2:], mode='bilinear',
                        align_corners=True,
                    )
                    pooled_spatial_maps.append(spatial_map)

        for i, feature in enumerate(groups):
            feature_index = 0 if self.share_feature_projectors else i
            feature_1x3 = self.feature_conv_1x3[feature_index](feature)
            feature_3x1 = self.feature_conv_3x1[feature_index](feature)

            if self.cross_feature_qkv_attention:
                projector_index = 0 if self.share_cross_feature_projector else i
                qkv_residual = self._cross_axis_qkv_attention(
                    feature_1x3, feature_3x1, projector_index
                )
                outputs.append(feature_1x3 + feature_3x1 + qkv_residual)
                continue

            if self.pooled_cross_axis_gate:
                horizontal_map, vertical_map = pooled_cross_axis_maps[i]
                # The horizontal pooled gate modulates the vertical feature,
                # and vice versa.  Gates are intentionally raw: there is no
                # sigmoid, tanh, or alpha scaling.
                fused = (
                    feature_1x3 + feature_3x1
                    + feature_3x1 * horizontal_map
                    + feature_1x3 * vertical_map
                )
                if pooled_spatial_maps is not None:
                    fused = fused + feature * pooled_spatial_maps[i]
                outputs.append(fused)
                continue

            if self.cross_feature_gate:
                projector_index = 0 if self.share_cross_feature_projector else i
                if self.cross_feature_gate_kernel == 'directional':
                    projector_for_1x3 = self.cross_feature_projection_1x3[
                        projector_index
                    ]
                    projector_for_3x1 = self.cross_feature_projection_3x1[
                        projector_index
                    ]
                    # Target-oriented cross gating: a horizontal (1x3) gate
                    # is generated from F_3x1 to modulate F_1x3, and vice
                    # versa for the vertical (3x1) gate.
                    gate_from_1x3 = projector_for_3x1(feature_1x3)
                    gate_from_3x1 = projector_for_1x3(feature_3x1)
                else:
                    projector = self.cross_feature_projection[projector_index]
                    gate_from_1x3 = projector(feature_1x3)
                    gate_from_3x1 = projector(feature_3x1)
                if self.cross_feature_gate_sigmoid:
                    gate_from_1x3 = torch.sigmoid(gate_from_1x3)
                    gate_from_3x1 = torch.sigmoid(gate_from_3x1)
                if self.cross_feature_postmix or self.cross_feature_local_postmix:
                    # Preserve the original cross-share arithmetic before the
                    # post-fusion mixer, including its addition order.
                    fused = (
                        feature_1x3 + feature_3x1
                        + feature_1x3 * gate_from_3x1
                        + feature_3x1 * gate_from_1x3
                    )
                    if self.cross_feature_postmix:
                        outputs.append(
                            self.cross_feature_postmix_projection[i](fused)
                        )
                    else:
                        outputs.append(
                            self.cross_feature_local_postmix_projection[i](fused)
                        )
                elif self.cross_feature_residual_fusion:
                    horizontal = feature_1x3 * (1 + gate_from_3x1)
                    vertical = feature_3x1 * (1 + gate_from_1x3)
                    fused = torch.cat([horizontal, vertical], dim=1)
                    fused = self.cross_feature_fusion_projection[projector_index](
                        fused
                    )
                    outputs.append(feature + fused)
                elif self.cross_feature_residual_scaling:
                    outputs.append(
                        feature_1x3 * (
                            1 + torch.tanh(self.cross_feature_scale_1x3[i])
                            * gate_from_3x1
                        )
                        + feature_3x1 * (
                            1 + torch.tanh(self.cross_feature_scale_3x1[i])
                            * gate_from_1x3
                        )
                    )
                else:
                    fused = (
                        feature_1x3 + feature_3x1
                        + feature_1x3 * gate_from_3x1
                        + feature_3x1 * gate_from_1x3
                    )
                    if i == 0:
                        if self.cross_feature_x1_spatial_pool_axial_local_fusion:
                            local_map = self.x1_local_norm(
                                feature_1x3 + feature_3x1
                            )
                            coarse_map = self.x1_spatial_norm(
                                x1_axial_coarse_map
                            )
                            residual_map = self.x1_spatial_fusion(torch.cat(
                                [local_map, coarse_map], dim=1,
                            ))
                            x1_spatial = x1 * residual_map
                        elif self.cross_feature_x1_spatial_pool_axial_weighted_sum:
                            horizontal_weight = torch.sigmoid(
                                self.x1_axial_weight_logit
                            )
                            local_map = self.x1_local_norm(
                                horizontal_weight * feature_1x3
                                + (1.0 - horizontal_weight) * feature_3x1
                            )
                            coarse_map = self.x1_spatial_norm(
                                x1_axial_coarse_map
                            )
                            residual_map = self.x1_spatial_fusion(torch.cat(
                                [local_map, coarse_map], dim=1,
                            ))
                            x1_spatial = x1 * residual_map
                        if x1_spatial is not None:
                            fused = fused + x1_spatial
                    elif i == 1 and x2_sobel_residual is not None:
                        fused = fused + x2_sobel_residual
                    elif x123_spatial is not None:
                        fused = fused + x123_spatial[i]
                    if self.cross_feature_all_groups_dilated_local:
                        fused = fused + self.cross_feature_dilated_local_projection[
                            i
                        ](feature)
                    if (i == 3 and x4_all_groups_spatial is not None):
                        fused = fused + x4_all_groups_spatial
                    outputs.append(fused)
                continue

            if not self.use_spatial_prior:
                outputs.append(feature_1x3 + feature_3x1)
                continue

            # Transform P at its native resolution before interpolation.
            prior_3x1 = self.prior_conv_3x1[i](self.P)
            prior_1x3 = self.prior_conv_1x3[i](self.P)
            modulation_3x1 = F.interpolate(
                prior_3x1, size=feature.shape[2:], mode='bilinear',
                align_corners=True)
            modulation_1x3 = F.interpolate(
                prior_1x3, size=feature.shape[2:], mode='bilinear',
                align_corners=True)

            # Cross-axis is the reference GSAB behaviour.  In same-axis mode,
            # each directional feature is instead modulated by its matching prior.
            if self.cross_axis_modulation:
                modulation_for_1x3 = modulation_3x1
                modulation_for_3x1 = modulation_1x3
                norm_for_1x3 = self.prior_norm_3x1 if self.gated_spatial_modulation else None
                norm_for_3x1 = self.prior_norm_1x3 if self.gated_spatial_modulation else None
            else:
                modulation_for_1x3 = modulation_1x3
                modulation_for_3x1 = modulation_3x1
                norm_for_1x3 = self.prior_norm_1x3 if self.gated_spatial_modulation else None
                norm_for_3x1 = self.prior_norm_3x1 if self.gated_spatial_modulation else None

            if self.gated_spatial_modulation:
                gated_modulation_for_1x3 = torch.sigmoid(
                    norm_for_1x3[i](modulation_for_1x3)
                )
                gated_modulation_for_3x1 = torch.sigmoid(
                    norm_for_3x1[i](modulation_for_3x1)
                )
                outputs.append(
                    feature_1x3 * (
                        1 + torch.tanh(self.gate_1x3[i]) * gated_modulation_for_1x3
                    )
                    + feature_3x1 * (
                        1 + torch.tanh(self.gate_3x1[i]) * gated_modulation_for_3x1
                    )
                )
            else:
                outputs.append(
                    feature_1x3 + feature_3x1
                    + feature_1x3 * modulation_for_1x3
                    + feature_3x1 * modulation_for_3x1
                )

        if self.cross_feature_x234_local_projectors:
            outputs.extend(
                projector(feature)
                for feature, projector in zip(
                    (x2, x3, x4), self.x234_local_projection
                )
            )
        elif not self.cross_feature_gate_all_groups:
            x4_output = self.dw(x4)
            if x4_spatial is not None:
                x4_output = x4_output + x4_spatial
            outputs.append(x4_output)
        fusion = torch.cat(outputs, dim=1)
        if self.cross_feature_hybrid_avgpool_prior:
            fusion = self.hybrid_input_norm(fusion)
            mixed = self.hybrid_mix_projection(fusion)
            avg_feature, prior_feature = torch.chunk(mixed, 2, dim=1)

            avg_map = self.hybrid_avg_projection(
                self.hybrid_avg_pool(avg_feature)
            )
            avg_map = F.interpolate(
                avg_map, size=avg_feature.shape[2:], mode='bilinear',
                align_corners=True,
            )
            prior_map = self.hybrid_prior_projection(self.hybrid_prior)
            prior_map = F.interpolate(
                prior_map, size=prior_feature.shape[2:], mode='bilinear',
                align_corners=True,
            )
            fusion = torch.cat([
                avg_feature + avg_feature * avg_map,
                prior_feature + prior_feature * prior_map,
            ], dim=1)
            fusion = self.hybrid_fusion_projection(
                self.hybrid_concat_norm(fusion)
            )
        elif self.cross_feature_group_weighted_max_pool_fusion:
            group_weights = self.group_weighted_max_pool_weights.softmax(dim=0)
            group_summary = sum(
                weight * output for weight, output in zip(group_weights, outputs)
            )
            spatial_map = self.group_weighted_max_pool_projection(
                self.group_weighted_max_pool(group_summary)
            )
            spatial_map = F.interpolate(
                spatial_map, size=fusion.shape[2:], mode='bilinear',
                align_corners=True,
            )
            fusion = fusion + fusion * spatial_map
        elif self.cross_feature_fusion_bottleneck_max_pool:
            bottleneck = self.fusion_bottleneck_reduce(fusion)
            spatial_map = self.fusion_bottleneck_projection(
                self.fusion_bottleneck_max_pool(bottleneck)
            )
            spatial_map = F.interpolate(
                spatial_map, size=fusion.shape[2:], mode='bilinear',
                align_corners=True,
            )
            fusion = fusion * (1.0 + spatial_map)
        if self.cross_feature_hybrid_avgpool_prior:
            return self.ldw(fusion)
        return self.ldw(self.norm2(fusion))


class DualPoolDownsampleMaskGHPA(nn.Module):
    """Four-group, half-resolution dual-pooling spatial-mask block.

    This intentionally does not run GSAB cross-share.  The normalized input
    groups are rejoined and mixed into Z, a mask M is generated from Z at
    half resolution, and the block outputs Z + Z * M. ``sigmoid_mask``
    optionally bounds the restored mask before that multiplication.  The
    learned stride-two branch normally normalizes its output before GELU; the
    ``learned_branch_norm`` switch exists solely for a controlled ablation of
    that normalization.
    """
    def __init__(self, dim_in, dim_out, sigmoid_mask=False,
                 learned_branch_norm=True):
        super().__init__()
        if dim_in % 4 != 0:
            raise ValueError("dim_in must be divisible by 4")

        half_dim = dim_in // 2
        self.sigmoid_mask = sigmoid_mask
        self.norm1 = LayerNorm(dim_in, eps=1e-6, data_format='channels_first')
        self.input_projection = nn.Conv2d(
            dim_in, dim_in, kernel_size=1, bias=True,
        )
        self.learned_dwconv = nn.Conv2d(
            half_dim, half_dim, kernel_size=3, stride=2, padding=1,
            groups=half_dim, bias=True,
        )
        self.learned_norm = (
            LayerNorm(half_dim, eps=1e-6, data_format='channels_first')
            if learned_branch_norm else nn.Identity()
        )
        self.learned_projection = nn.Conv2d(
            half_dim, half_dim, kernel_size=1, bias=True,
        )
        # ceil_mode matches the output shape of the stride-2 DWConv for odd
        # spatial dimensions as well as the usual even-sized feature maps.
        self.avg_pool = nn.AvgPool2d(2, 2, ceil_mode=True)
        self.max_pool = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.pool_norm = LayerNorm(
            half_dim, eps=1e-6, data_format='channels_first'
        )
        self.pool_projection = nn.Conv2d(
            half_dim, half_dim, kernel_size=1, bias=True,
        )
        self.fusion_norm = LayerNorm(
            dim_in, eps=1e-6, data_format='channels_first'
        )
        self.fusion_projection = nn.Conv2d(
            dim_in, dim_in, kernel_size=1, bias=True,
        )
        self.output_dwconv = nn.Conv2d(
            dim_in, dim_in, kernel_size=3, padding=1,
            groups=dim_in, bias=True,
        )
        self.norm2 = LayerNorm(dim_in, eps=1e-6, data_format='channels_first')
        self.ldw = nn.Sequential(
            nn.Conv2d(dim_in, dim_in, kernel_size=3, padding=1, groups=dim_in),
            nn.GELU(),
            nn.Conv2d(dim_in, dim_out, kernel_size=1),
        )

    def forward(self, x):
        x1, x2, x3, x4 = torch.chunk(self.norm1(x), 4, dim=1)
        z = self.input_projection(torch.cat((x1, x2, x3, x4), dim=1))
        learned_input, pooled_input = torch.chunk(z, 2, dim=1)

        learned_map = self.learned_projection(
            F.gelu(self.learned_norm(self.learned_dwconv(learned_input)))
        )
        avg_input, max_input = torch.chunk(pooled_input, 2, dim=1)
        pooled_map = self.pool_projection(self.pool_norm(torch.cat((
            self.avg_pool(avg_input), self.max_pool(max_input),
        ), dim=1)))

        mask = torch.cat((learned_map, pooled_map), dim=1)
        mask = self.output_dwconv(F.gelu(
            self.fusion_projection(self.fusion_norm(mask))
        ))
        mask = F.interpolate(
            mask, size=z.shape[2:], mode='bilinear', align_corners=True,
        )
        if self.sigmoid_mask:
            mask = torch.sigmoid(mask)
        return self.ldw(self.norm2(z + z * mask))


class TriDilatedDualPoolSigmoidGateGHPA(nn.Module):
    """Four-way half-resolution spatial gate with tri-dilated context.

    ``Z`` is normally first projected to ``dim_out`` so this block has the
    same input/output interface as GHPA. The tri-dilated-first ablation
    disables that projection when ``dim_in == dim_out`` and instead starts
    directly with LayerNorm followed by the four-way channel split. Three
    quarter-channel groups obtain
    learned stride-two context through depth-wise convolutions at dilation
    rates 1, 2, and 5. The fourth group is processed by both average and max
    pooling, then projected back to one quarter of the channels. Their
    concatenation produces a half-resolution mask which is restored,
    sigmoid-bounded, and applied as ``Z + Z * mask``.  Optionally, the
    dual-pool output from the fourth group routes the three dilated maps with
    a channel- and position-specific softmax gate before mask fusion.
    """
    def __init__(self, dim_in, dim_out, z4_dilation_router=False,
                 project_before_norm=False, use_input_projection=True):
        super().__init__()
        if dim_out % 4 != 0:
            raise ValueError("dim_out must be divisible by 4")
        if not use_input_projection and dim_in != dim_out:
            raise ValueError(
                "the projection-free tri-dilated gate requires dim_in == dim_out"
            )

        group_dim = dim_out // 4
        self.project_before_norm = project_before_norm
        self.use_input_projection = use_input_projection
        self.norm1 = LayerNorm(
            dim_out if project_before_norm else dim_in,
            eps=1e-6, data_format='channels_first',
        )
        self.input_projection = (
            nn.Conv2d(dim_in, dim_out, kernel_size=1, bias=True)
            if use_input_projection else nn.Identity()
        )
        self.dilated_branches = nn.ModuleList([
            nn.Conv2d(
                group_dim, group_dim, kernel_size=3, stride=2,
                padding=dilation, dilation=dilation, groups=group_dim,
                bias=True,
            )
            for dilation in (1, 2, 5)
        ])
        # ceil_mode keeps the pooling branch aligned with stride-two DWConv
        # when a feature map has an odd height or width.
        self.avg_pool = nn.AvgPool2d(2, 2, ceil_mode=True)
        self.max_pool = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.pool_norm = LayerNorm(
            dim_out // 2, eps=1e-6, data_format='channels_first'
        )
        self.pool_projection = nn.Conv2d(
            dim_out // 2, group_dim, kernel_size=1, bias=True,
        )
        self.z4_dilation_router = None
        if z4_dilation_router:
            # Constructing a Conv2d normally consumes RNG before EGEUNet's
            # model-wide initializer runs. Fork it so all shared parameters
            # retain the same seeded initialization as the base tri-dilated
            # block; _init_weights below then initializes this router to zero.
            with torch.random.fork_rng(devices=[]):
                self.z4_dilation_router = nn.Conv2d(
                    group_dim, 3 * group_dim, kernel_size=1, bias=True,
                )
            self.z4_dilation_router._zero_initialized_router = True
        self.fusion_norm = LayerNorm(
            dim_out, eps=1e-6, data_format='channels_first'
        )
        self.fusion_projection = nn.Conv2d(
            dim_out, dim_out, kernel_size=1, bias=True,
        )
        self.output_dwconv = nn.Conv2d(
            dim_out, dim_out, kernel_size=3, padding=1, groups=dim_out,
            bias=True,
        )

    def reset_z4_dilation_router(self):
        """Start routed blocks exactly as the ordinary tri-dilated block."""
        if self.z4_dilation_router is not None:
            nn.init.zeros_(self.z4_dilation_router.weight)
            if self.z4_dilation_router.bias is not None:
                nn.init.zeros_(self.z4_dilation_router.bias)

    def _spatial_mask(self, z):
        """Generate a full-resolution mask from a prepared C_out feature."""
        z1, z2, z3, z4 = torch.chunk(z, 4, dim=1)

        dilated_maps = [branch(group) for branch, group in zip(
            self.dilated_branches, (z1, z2, z3)
        )]
        pooled_map = self.pool_projection(self.pool_norm(torch.cat((
            self.avg_pool(z4), self.max_pool(z4),
        ), dim=1)))
        if self.z4_dilation_router is not None:
            batch_size, group_dim, height, width = pooled_map.shape
            routing_logits = self.z4_dilation_router(pooled_map)
            routing_weights = 3.0 * F.softmax(
                routing_logits.reshape(
                    batch_size, 3, group_dim, height, width
                ), dim=1,
            )
            dilated_maps = [
                feature * routing_weights[:, index]
                for index, feature in enumerate(dilated_maps)
            ]

        mask = torch.cat((*dilated_maps, pooled_map), dim=1)
        mask = self.output_dwconv(F.gelu(
            self.fusion_projection(self.fusion_norm(mask))
        ))
        mask = F.interpolate(
            mask, size=z.shape[2:], mode='bilinear', align_corners=True,
        )
        return mask

    def forward(self, x):
        if not self.use_input_projection:
            # Mirror GHPA's input preparation: normalize the original C_in
            # feature and split it immediately, without a pointwise mixer.
            z = self.norm1(x)
        elif self.project_before_norm:
            z = self.norm1(self.input_projection(x))
        else:
            z = self.input_projection(self.norm1(x))
        mask = self._spatial_mask(z)
        return z + z * torch.sigmoid(mask)


class StarPostFusionTriDilatedDualPoolRawResidualGHPA(nn.Module):
    """Star fusion with a dual-pool mask applied to its unnormalized output.

    Star first produces its usual raw ``Z`` through post-concatenation
    ``LN -> DWConv3x3 -> GELU -> PWConv`` fusion.  ``LN(Z)`` is only the
    descriptor processed by the tri-dilated dual-pool mask generator; the
    resulting mask modulates the original feature as
    ``Z + alpha * Z * sigmoid(M)``, where ``alpha`` is channel-wise and
    zero-initialized.  No ``C_out -> C_out`` pointwise projection is inserted
    between Star fusion and the four-way mask split.
    """

    def __init__(self, star, dim_out):
        super().__init__()
        if dim_out % 4 != 0:
            raise ValueError('dim_out must be divisible by 4')
        self.star = star
        self.tridilated_gate = TriDilatedDualPoolSigmoidGateGHPA(
            dim_out, dim_out, use_input_projection=False,
        )
        # Each output channel independently learns how strongly its Star
        # feature should receive the dual-pool residual.  Starting at zero
        # retains the exact Star output at initialization.
        self.residual_alpha = nn.Parameter(torch.zeros(1, dim_out, 1, 1))

    def forward(self, x):
        z = self.star(x)
        mask = self.tridilated_gate._spatial_mask(
            self.tridilated_gate.norm1(z)
        )
        return z + self.residual_alpha * z * torch.sigmoid(mask)


class CrossShareTriDilatedDualPoolGHPA(nn.Module):
    """Cross-share followed by the tri-dilated dual-pool sigmoid gate.

    The feature-only cross-share stage uses one shared cross gate for x1/x2/x3
    and retains x4's paper-local branch. Its directional feature projectors
    are either depth-wise-first or pointwise-first. The C_out feature is then
    refined by the tri-dilated dual-pool sigmoid gate. Optionally, its z4
    dual-pool feature routes the dilation-1/2/5 maps.
    """
    def __init__(self, dim_in, dim_out, feature_pointwise_first=False,
                 z4_dilation_router=False):
        super().__init__()
        self.cross_share = SharedPDirectionalGHPA(
            dim_in, dim_out,
            feature_kernel_sizes=(3, 3, 3),
            feature_channel_mixing=True,
            feature_pointwise_first=feature_pointwise_first,
            use_spatial_prior=False,
            cross_feature_gate=True,
            share_cross_feature_projector=True,
        )
        self.tridilated_gate = TriDilatedDualPoolSigmoidGateGHPA(
            dim_out, dim_out,
            z4_dilation_router=z4_dilation_router,
            project_before_norm=True,
        )

    def forward(self, x):
        return self.tridilated_gate(self.cross_share(x))


class CrossShareAvgPoolGateGHPA(nn.Module):
    """Pointwise-first cross-share followed by a whole-feature avg-pool gate.

    Cross-share retains its four internal directional groups. Its output Z,
    however, is deliberately not split again: one average-pooled, depth-wise
    spatial path creates a C_out-channel mask for all of Z. A raw, per-output
    channel residual scale starts at zero, making the gate an exact identity at
    initialization: Z + alpha * Z * sigmoid(M) = Z.
    """
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.cross_share = SharedPDirectionalGHPA(
            dim_in, dim_out,
            feature_kernel_sizes=(3, 3, 3),
            feature_channel_mixing=True,
            feature_pointwise_first=True,
            use_spatial_prior=False,
            cross_feature_gate=True,
            share_cross_feature_projector=True,
        )
        # ceil_mode matches the half-resolution convention of the preceding
        # dual-pool gates for odd-sized feature maps as well.
        self.avg_pool = nn.AvgPool2d(2, 2, ceil_mode=True)
        self.mask_dwconv = nn.Conv2d(
            dim_out, dim_out, kernel_size=3, padding=1,
            groups=dim_out, bias=True,
        )
        self.mask_projection = nn.Conv2d(
            dim_out, dim_out, kernel_size=1, bias=True,
        )
        # Distinct from EGAAgreement.alpha: raw, H/W-broadcast, and
        # zero-initialized so this residual gate starts as the identity.
        self.alpha = nn.Parameter(torch.zeros(1, dim_out, 1, 1))

    def forward(self, x):
        z = self.cross_share(x)
        mask = self.mask_projection(F.gelu(self.mask_dwconv(self.avg_pool(z))))
        mask = F.interpolate(
            mask, size=z.shape[2:], mode='bilinear', align_corners=True,
        )
        return z + self.alpha * z * torch.sigmoid(mask)


class TriDilatedFirstCrossSharePointwiseFirstGHPA(nn.Module):
    """Projection-free tri-dilated gate followed by pointwise-first cross-share.

    The tri-dilated stage preserves ``C_in`` and follows GHPA's input
    convention exactly: ``LayerNorm(C_in) -> split into four channel groups``.
    It produces ``Z + Z * sigmoid(mask)`` before feature-only cross-share
    performs the sole ``C_in -> C_out`` projection.

    The temporary reference gate is intentionally not registered. It only
    consumes the same constructor RNG sequence as the cross-share-then-tri
    reference, so later modules begin from the identical seeded state.
    """
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.dim_in = dim_in
        self.dim_out = dim_out
        # Keep this first, matching the reference wrapper's module order.
        # Forward intentionally applies the two modules in reverse.
        self.cross_share = SharedPDirectionalGHPA(
            dim_in, dim_out,
            feature_kernel_sizes=(3, 3, 3),
            feature_channel_mixing=True,
            feature_pointwise_first=True,
            use_spatial_prior=False,
            cross_feature_gate=True,
            share_cross_feature_projector=True,
        )
        with torch.random.fork_rng(devices=[]):
            self.tridilated_gate = TriDilatedDualPoolSigmoidGateGHPA(
                dim_in, dim_in,
                project_before_norm=True,
                use_input_projection=False,
            )
        # Consume the reference C_out tri-gate construction sequence outside
        # the fork. The temporary module is discarded immediately.
        TriDilatedDualPoolSigmoidGateGHPA(
            dim_out, dim_out, project_before_norm=True,
        )

    def forward(self, x):
        return self.cross_share(self.tridilated_gate(x))


class X123SpatialPoolOnlyGHPA(nn.Module):
    """Spatial-only GHPA ablation for x1/x2/x3.

    Each directional group is modulated by its own pooled XY map.  Unlike
    cross-share, no directional feature projector or cross-feature gate is
    instantiated: Y_i is exactly S_i for i in {1, 2, 3}.
    """
    def __init__(self, dim_in, dim_out):
        super().__init__()
        if dim_in % 4 != 0:
            raise ValueError("dim_in must be divisible by 4")

        c_dim_in = dim_in // 4
        self.norm1 = LayerNorm(dim_in, eps=1e-6, data_format='channels_first')
        self.norm2 = LayerNorm(dim_in, eps=1e-6, data_format='channels_first')
        self.spatial_pool = nn.AdaptiveAvgPool2d((8, 8))
        self.spatial_projection = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(
                    c_dim_in, c_dim_in, kernel_size=3, padding=1,
                    groups=c_dim_in, bias=True,
                ),
                nn.GELU(),
                nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
            )
            for _ in range(3)
        ])
        self.dw = nn.Sequential(
            nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(
                c_dim_in, c_dim_in, kernel_size=3, padding=1,
                groups=c_dim_in,
            ),
        )
        self.ldw = nn.Sequential(
            nn.Conv2d(dim_in, dim_in, kernel_size=3, padding=1, groups=dim_in),
            nn.GELU(),
            nn.Conv2d(dim_in, dim_out, kernel_size=1),
        )

    def forward(self, x):
        x1, x2, x3, x4 = torch.chunk(self.norm1(x), 4, dim=1)
        outputs = []
        for feature, projection in zip(
                (x1, x2, x3), self.spatial_projection):
            spatial_map = projection(self.spatial_pool(feature))
            spatial_map = F.interpolate(
                spatial_map, size=feature.shape[2:], mode='bilinear',
                align_corners=True,
            )
            outputs.append(feature * spatial_map)
        outputs.append(self.dw(x4))
        return self.ldw(self.norm2(torch.cat(outputs, dim=1)))


class X123SpatialPoolFeatureOnlyGHPA(nn.Module):
    """Self-prior plus independent directional feature paths for x1/x2/x3.

    For every directional group i, this block computes
    Y_i = F_i,1x3 + F_i,3x1 + S_i.  The three groups use independent
    feature and spatial projectors; there is no cross-feature gate, learned
    spatial-prior tensor, or sharing between x1/x2/x3.
    """
    def __init__(self, dim_in, dim_out):
        super().__init__()
        if dim_in % 4 != 0:
            raise ValueError("dim_in must be divisible by 4")

        c_dim_in = dim_in // 4
        self.norm1 = LayerNorm(dim_in, eps=1e-6, data_format='channels_first')
        self.norm2 = LayerNorm(dim_in, eps=1e-6, data_format='channels_first')

        def directional_projection(kernel_size, orientation):
            if orientation == 'horizontal':
                kernel = (1, kernel_size)
                padding = (0, kernel_size // 2)
            else:
                kernel = (kernel_size, 1)
                padding = (kernel_size // 2, 0)
            return nn.Sequential(
                nn.Conv2d(
                    c_dim_in, c_dim_in, kernel_size=kernel, padding=padding,
                    groups=c_dim_in, bias=True,
                ),
                nn.GELU(),
                nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
            )

        # One independent horizontal and vertical feature projector per group.
        self.feature_conv_1x3 = nn.ModuleList([
            directional_projection(3, 'horizontal') for _ in range(3)
        ])
        self.feature_conv_3x1 = nn.ModuleList([
            directional_projection(3, 'vertical') for _ in range(3)
        ])
        self.spatial_pool = nn.AdaptiveAvgPool2d((8, 8))
        self.spatial_projection = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(
                    c_dim_in, c_dim_in, kernel_size=3, padding=1,
                    groups=c_dim_in, bias=True,
                ),
                nn.GELU(),
                nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
            )
            for _ in range(3)
        ])
        self.dw = nn.Sequential(
            nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(
                c_dim_in, c_dim_in, kernel_size=3, padding=1,
                groups=c_dim_in,
            ),
        )
        self.ldw = nn.Sequential(
            nn.Conv2d(dim_in, dim_in, kernel_size=3, padding=1, groups=dim_in),
            nn.GELU(),
            nn.Conv2d(dim_in, dim_out, kernel_size=1),
        )

    def forward(self, x):
        x1, x2, x3, x4 = torch.chunk(self.norm1(x), 4, dim=1)
        outputs = []
        for feature, feature_1x3, feature_3x1, spatial_projection in zip(
                (x1, x2, x3), self.feature_conv_1x3, self.feature_conv_3x1,
                self.spatial_projection):
            spatial_map = spatial_projection(self.spatial_pool(feature))
            spatial_map = F.interpolate(
                spatial_map, size=feature.shape[2:], mode='bilinear',
                align_corners=True,
            )
            outputs.append(feature_1x3(feature) + feature_3x1(feature)
                           + feature * spatial_map)
        outputs.append(self.dw(x4))
        return self.ldw(self.norm2(torch.cat(outputs, dim=1)))


class HaarWaveletDownsample(nn.Module):
    """One-level, channel-wise 2D Haar analysis transform.

    The four fixed filters preserve the LL, LH, HL, and HH subbands while
    halving the spatial dimensions.  They are registered as a buffer rather
    than learned parameters.  Right/bottom replication makes the transform
    well-defined for an occasional odd-sized feature map; normal EGE-UNet
    stages are even-sized, where this is exactly the usual Haar transform.
    """
    def __init__(self, channels):
        super().__init__()
        if channels <= 0:
            raise ValueError("HaarWaveletDownsample requires positive channels")
        filters = torch.tensor([
            [[1.0, 1.0], [1.0, 1.0]],    # LL
            [[1.0, -1.0], [1.0, -1.0]],  # LH
            [[1.0, 1.0], [-1.0, -1.0]],  # HL
            [[1.0, -1.0], [-1.0, 1.0]],  # HH
        ]).unsqueeze(1) / 2.0
        self.register_buffer('filters', filters.repeat(channels, 1, 1, 1))
        self.channels = channels

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(
                f"expected [B, {self.channels}, H, W], got {tuple(x.shape)}"
            )
        pad_h = x.shape[-2] % 2
        pad_w = x.shape[-1] % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='replicate')
        return F.conv2d(x, self.filters, stride=2, groups=self.channels)


class HaarWaveletDownsampling(nn.Module):
    """Official HWD replacement for a stride-two pooling operation.

    This is the ``Down_wt`` logic released by Xu et al.: one Haar analysis
    level produces LL/HL/LH/HH at half resolution, then a 1x1 Conv-BN-ReLU
    learns which information from the four subbands to retain.  The fixed
    transform above emits subbands channel-major for grouped convolution;
    rearrange it to the official subband-major concatenation before the 1x1
    projection.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.wt = HaarWaveletDownsample(in_channels)
        self.conv_bn_relu = nn.Sequential(
            nn.Conv2d(in_channels * 4, out_channels, kernel_size=1, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        subbands = self.wt(x)
        batch, _, height, width = subbands.shape
        # [B, C, (LL, LH, HL, HH), H/2, W/2] ->
        # [B, (LL channels, LH channels, HL channels, HH channels), H/2, W/2].
        subbands = subbands.reshape(batch, self.wt.channels, 4, height, width)
        subbands = subbands.transpose(1, 2).reshape(
            batch, self.wt.channels * 4, height, width
        )
        return self.conv_bn_relu(subbands)


class SharedPXYThreeBranchGHPA(nn.Module):
    """GHPA with one shared 2D prior and three independent 2D projectors.

    ``x1``, ``x2``, and ``x3`` retain the original GHPA multiplication form,
    but each is modulated by a branch-specific transformation of the same
    learned Pxy tensor.  ``x4`` and the concatenation/output path are copied
    unchanged from the paper GHPA.
    """
    def __init__(self, dim_in, dim_out, x=8, y=8):
        super().__init__()
        if dim_in % 4 != 0:
            raise ValueError("dim_in must be divisible by 4")

        c_dim_in = dim_in // 4
        self.norm1 = LayerNorm(dim_in, eps=1e-6, data_format='channels_first')
        self.norm2 = LayerNorm(dim_in, eps=1e-6, data_format='channels_first')
        # One native-resolution Pxy is shared by all three active groups.
        self.P = nn.Parameter(torch.ones(1, c_dim_in, x, y))
        # Each group learns its own 2D interpretation of Pxy.
        self.prior_projection = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(
                    c_dim_in, c_dim_in, kernel_size=3, padding=1,
                    groups=c_dim_in, bias=True,
                ),
                nn.GELU(),
                nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
            )
            for _ in range(3)
        ])
        # Keep the paper's x4 local branch exactly unchanged.
        self.dw = nn.Sequential(
            nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(
                c_dim_in, c_dim_in, kernel_size=3, padding=1,
                groups=c_dim_in,
            ),
        )
        self.ldw = nn.Sequential(
            nn.Conv2d(dim_in, dim_in, kernel_size=3, padding=1, groups=dim_in),
            nn.GELU(),
            nn.Conv2d(dim_in, dim_out, kernel_size=1),
        )

    def forward(self, x):
        x1, x2, x3, x4 = torch.chunk(self.norm1(x), 4, dim=1)
        outputs = []
        for branch_index, (feature, projection) in enumerate(zip(
                (x1, x2, x3), self.prior_projection)):
            spatial_map = projection(self._prior_for_branch(branch_index))
            spatial_map = F.interpolate(
                spatial_map, size=feature.shape[-2:], mode='bilinear',
                align_corners=True,
            )
            outputs.append(feature * spatial_map)
        outputs.append(self.dw(x4))
        return self.ldw(self.norm2(torch.cat(outputs, dim=1)))

    def _prior_for_branch(self, branch_index):
        """Return the shared Pxy prior for an x1/x2/x3 branch."""
        return self.P


class IndependentPXYThreeBranchGHPA(SharedPXYThreeBranchGHPA):
    """Shared-Pxy GHPA control with an independent Pxy per active group.

    This changes only the learned prior tensors: x1, x2, and x3 retain the
    same independent DWConv3x3 -> GELU -> Conv1x1 projectors, x4 branch, and
    output fusion as :class:`SharedPXYThreeBranchGHPA`.
    """
    def __init__(self, dim_in, dim_out, x=8, y=8):
        super().__init__(dim_in, dim_out, x=x, y=y)
        c_dim_in = dim_in // 4
        del self.P
        self.P = nn.ParameterList([
            nn.Parameter(torch.ones(1, c_dim_in, x, y)) for _ in range(3)
        ])

    def _prior_for_branch(self, branch_index):
        return self.P[branch_index]


class SharedPResidualSigmoidGHPA(nn.Module):
    """Shared-Pxy residual sigmoid gates for the first three GHPA groups.

    A single learned ``P`` at 8x8 is interpreted by three independent
    depth-wise prior projectors.  Each projected mask is sigmoid-bounded and
    injected through a zero-initialized, channel-wise residual scale.  The
    paper's x4 branch and the final GHPA fusion are retained unchanged.
    """
    def __init__(self, dim_in, dim_out, x=8, y=8):
        super().__init__()
        if dim_in % 4 != 0:
            raise ValueError("dim_in must be divisible by 4")

        group_dim = dim_in // 4
        self.norm1 = LayerNorm(dim_in, eps=1e-6, data_format='channels_first')
        self.norm2 = LayerNorm(dim_in, eps=1e-6, data_format='channels_first')
        self.P = nn.Parameter(torch.ones(1, group_dim, x, y))
        self.prior_projection = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(
                    group_dim, group_dim, kernel_size=3, padding=1,
                    groups=group_dim, bias=True,
                ),
                nn.GELU(),
                nn.Conv2d(group_dim, group_dim, kernel_size=1, bias=True),
            )
            for _ in range(3)
        ])
        # alpha[i] is dedicated to xi and begins at the exact identity.
        self.alpha = nn.Parameter(torch.zeros(3, group_dim, 1, 1))
        self.dw = nn.Sequential(
            nn.Conv2d(group_dim, group_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(
                group_dim, group_dim, kernel_size=3, padding=1,
                groups=group_dim,
            ),
        )
        self.ldw = nn.Sequential(
            nn.Conv2d(dim_in, dim_in, kernel_size=3, padding=1, groups=dim_in),
            nn.GELU(),
            nn.Conv2d(dim_in, dim_out, kernel_size=1),
        )

    def _mask_source(self, branch_index, feature):
        """Return the native 8x8 source for one x1/x2/x3 mask."""
        return self.P

    def forward(self, x):
        x1, x2, x3, x4 = torch.chunk(self.norm1(x), 4, dim=1)
        outputs = []
        for branch_index, (feature, projection, alpha) in enumerate(zip(
                (x1, x2, x3), self.prior_projection, self.alpha)):
            mask = projection(self._mask_source(branch_index, feature))
            mask = F.interpolate(
                mask, size=feature.shape[-2:], mode='bilinear',
                align_corners=True,
            )
            outputs.append(feature + alpha * feature * torch.sigmoid(mask))
        outputs.append(self.dw(x4))
        return self.ldw(self.norm2(torch.cat(outputs, dim=1)))


class SharedPX12AdaptiveX3ResidualSigmoidGHPA(SharedPResidualSigmoidGHPA):
    """Use the shared Pxy gate for x1/x2 and input-adaptive gating for x3.

    The only change from :class:`SharedPResidualSigmoidGHPA` is x3's mask
    source: it is its own AdaptiveAvgPool2d(8x8) descriptor rather than P.
    Its projector, sigmoid gate, residual alpha, x4 path, and output fusion
    remain identical, making the source of x3's mask the sole ablation.
    """
    def __init__(self, dim_in, dim_out, x=8, y=8):
        super().__init__(dim_in, dim_out, x=x, y=y)
        self.x3_adaptive_pool = nn.AdaptiveAvgPool2d((x, y))

    def _mask_source(self, branch_index, feature):
        if branch_index == 2:
            return self.x3_adaptive_pool(feature)
        return self.P


class HWDX123IndependentGHPA(nn.Module):
    """Independent HWD sigmoid priors for x1/x2/x3 with the paper x4 path.

    Each active group has an independent HWD encoder
    ``HWT -> Conv1x1 -> BatchNorm -> ReLU`` followed by an independent
    ``DWConv3x3 -> GELU -> Conv1x1`` mask projector.  The first pointwise
    convolution mixes HWT's 4C subbands back to C channels.  A
    zero-initialized channel-wise alpha keeps every prior branch an identity
    residual at initialization: ``y_i = x_i + alpha_i * x_i * sigmoid(mask_i)``.
    """
    def __init__(self, dim_in, dim_out):
        super().__init__()
        if dim_in % 4 != 0:
            raise ValueError("dim_in must be divisible by 4")

        c_dim_in = dim_in // 4
        hwt_channels = 4 * c_dim_in
        self.norm1 = LayerNorm(dim_in, eps=1e-6, data_format='channels_first')
        self.norm2 = LayerNorm(dim_in, eps=1e-6, data_format='channels_first')
        # Separate module instances make the three HWD paths explicit. Their
        # Haar filters are fixed, while their subband-mixing HWD blocks and
        # mask projectors are independently learned.
        self.haar = nn.ModuleList([
            HaarWaveletDownsample(c_dim_in) for _ in range(3)
        ])
        self.hwd_projection = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hwt_channels, c_dim_in, kernel_size=1, bias=False),
                nn.BatchNorm2d(c_dim_in),
                nn.ReLU(inplace=True),
            )
            for _ in range(3)
        ])
        self.prior_projection = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(
                    c_dim_in, c_dim_in, kernel_size=3, padding=1,
                    groups=c_dim_in, bias=True,
                ),
                nn.GELU(),
                nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
            )
            for _ in range(3)
        ])
        self.alpha = nn.Parameter(torch.zeros(3, c_dim_in, 1, 1))
        # Preserve x4's original local pointwise-first/depth-wise logic.
        self.dw = nn.Sequential(
            nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(
                c_dim_in, c_dim_in, kernel_size=3, padding=1,
                groups=c_dim_in,
            ),
        )
        self.ldw = nn.Sequential(
            nn.Conv2d(dim_in, dim_in, kernel_size=3, padding=1, groups=dim_in),
            nn.GELU(),
            nn.Conv2d(dim_in, dim_out, kernel_size=1),
        )

    def forward(self, x):
        x1, x2, x3, x4 = torch.chunk(self.norm1(x), 4, dim=1)
        outputs = []
        for feature, haar, hwd_projection, projection, alpha in zip(
                (x1, x2, x3), self.haar, self.hwd_projection,
                self.prior_projection, self.alpha):
            mask = projection(hwd_projection(haar(feature)))
            mask = F.interpolate(
                mask, size=feature.shape[-2:], mode='bilinear',
                align_corners=True,
            )
            outputs.append(feature + alpha * feature * torch.sigmoid(mask))
        outputs.append(self.dw(x4))
        return self.ldw(self.norm2(torch.cat(outputs, dim=1)))


class EGEUNet(nn.Module):
    
    def __init__(self, num_classes=1, input_channels=3, c_list=[8,16,24,32,48,64],
                 bridge=True, gt_ds=True, encoder4_feature_kernel_sizes=(3, 3, 3),
                 x1_spatial_max_pool_strides=None,
                 fusion_bottleneck_max_pool_strides=None,
                 gab_pooled_pyramid_stages=(),
                 gab_mode='independent',
                 gab_dilation_lists=((1, 2, 5, 7),) * 5,
                 feature_channel_mixing=False, prior_channel_mixing=False,
                 feature_pointwise_first=False,
                 gated_spatial_modulation=False,
                 share_feature_projectors=False,
                 use_spatial_prior=True,
                 cross_axis_modulation=True,
                 cross_feature_gate=False,
                 share_cross_feature_projector=True,
                 cross_feature_residual_scaling=False,
                 cross_feature_residual_fusion=False,
                 cross_feature_gate_all_groups=False,
                 cross_feature_all_groups_dilated_local=False,
                 cross_feature_all_groups_dilation_rate_schedule=(
                     (7, 5, 2, 1), (3, 2, 1, 1), (1, 1, 1, 1),
                 ),
                 cross_feature_all_groups_x4_avg_pool=False,
                 cross_feature_all_groups_x4_avg_pool_strides=(3, 2, 1),
                 cross_feature_x234_local_projectors=False,
                 cross_feature_postmix=False,
                 cross_feature_local_postmix=False,
                 cross_feature_qkv_attention=False,
                 cross_feature_hybrid_avgpool_prior=False,
                 cross_feature_x1_spatial_pool=False,
                 cross_feature_x1_spatial_max_pool=False,
                 cross_feature_x1_spatial_low_rank_projection=False,
                 cross_feature_x1_half_resolution_pool_fusion=False,
                 cross_feature_x1_half_resolution_pool_projected_fusion=False,
                 cross_feature_x1_fixed8_pool_projected_fusion=False,
                 cross_feature_group_weighted_max_pool_fusion=False,
                 cross_feature_fusion_bottleneck_max_pool=False,
                 cross_feature_fusion_dual_pool_downsample_mask=False,
                 cross_feature_fusion_dual_pool_downsample_mask_sigmoid=False,
                 cross_feature_fusion_dual_pool_learned_branch_norm=True,
                 cross_feature_fusion_cross_share_avgpool_gate_channelwise_alpha=False,
                 cross_feature_fusion_tridilated_dual_pool_sigmoid_gate=False,
                 cross_feature_fusion_tridilated_dual_pool_z4_router=False,
                 cross_feature_fusion_tridilated_dual_pool_cross_share_pointwise_first=False,
                 cross_feature_fusion_tridilated_dual_pool_sigmoid_first_cross_share_pointwise_first=False,
                 cross_feature_fusion_tridilated_dual_pool_cross_share_pointwise_first_encoder4_only=False,
                 cross_feature_fusion_tridilated_dual_pool_z4_router_cross_share_pointwise_first=False,
                 cross_feature_x1_dual_resolution_spatial_pool=False,
                 cross_feature_x1_avg_max_spatial_pool=False,
                 cross_feature_x1_fixed_avg_max_pool_fusion=False,
                 cross_feature_x1_spatial_pool_local_fusion=False,
                 cross_feature_x1_spatial_pool_axial_local_fusion=False,
                 cross_feature_x1_spatial_pool_axial_weighted_sum=False,
                 cross_feature_x1_spatial_pool_adaptive_fusion=False,
                 cross_feature_x1_spatial_pool_sobel_fusion=False,
                 cross_feature_x2_sobel_residual=False,
                 cross_feature_x123_spatial_pool=False,
                 cross_feature_x123_spatial_alpha=False,
                 cross_feature_x4_spatial_pool=False,
                 cross_feature_x123_spatial_only=False,
                 cross_feature_x123_spatial_feature_only=False,
                 hwd_x123_independent_prior=False,
                 shared_pxy_three_branch_prior=False,
                 independent_pxy_three_branch_prior=False,
                 shared_pxy_residual_sigmoid_prior=False,
                 shared_pxy_x12_adaptive_x3_residual_sigmoid_prior=False,
                 cross_feature_x1_spatial_pool_sigmoid=False,
                 cross_feature_x1_spatial_pool_alpha=False,
                 cross_feature_x1_spatial_pool_learnable_scale=False,
                 pooled_cross_axis_gate=False,
                 pooled_cross_axis_spatial_residual=False,
                 use_original_ghpa=False,
                 use_four_group_mca=False,
                 use_four_group_ema_ghpa=False,
                 use_four_group_ema_ghpa_deepest_two_encoder_stages_only=False,
                 use_four_group_ema_ghpa_deepest_two_symmetric_stages=False,
                 use_eight_group_ema_ghpa=False,
                 use_eight_group_ema_ghpa_highest_channel_stage=False,
                 use_two_group_ema_ghpa_low_channel_stages=False,
                 use_four_group_ema_ghpa_residual_gates=False,
                 use_four_group_ema_ghpa_residual_spatial_addition=False,
                 use_four_group_ema_ghpa_group_scalar_residual_alpha=False,
                 use_four_group_ema_ghpa_spatial_residual_alpha=False,
                 use_four_group_ema_ghpa_shared_spatial_residual_alpha=False,
                 use_four_group_ema_ghpa_residual_value_projection=False,
                 use_four_group_ema_ghpa_masked_value_pw_gelu_dw=False,
                 use_four_group_ema_ghpa_dynamic_channel_residual_amplitude=False,
                 use_four_group_ema_ghpa_pre_group_projection=False,
                 use_four_group_ema_ghpa_pre_group_pw_gelu_dw_projection=False,
                 use_four_group_ema_ghpa_shared_p_prior_interaction_channel_mask=False,
                 use_four_group_ema_ghpa_pairwise_group_projection=False,
                 use_four_group_ema_ghpa_pairwise_group_projection_deepest_two_encoder_stages=False,
                 use_four_group_ema_ghpa_pairwise_group_projection_deepest_three_encoder_stages=False,
                 use_four_group_ema_ghpa_pairwise_group_projection_without_norm=False,
                 use_four_group_ema_ghpa_pairwise_group_projection_preserve_channels=False,
                 use_four_group_ema_ghpa_centered_residual_gates=False,
                 use_four_group_ema_ghpa_local_depthwise_first=False,
                 use_four_group_ema_ghpa_local_dense_conv3x3=False,
                 use_four_group_ema_ghpa_local_kernel5=False,
                 use_four_group_ema_ghpa_pre_dilated_1257=False,
                 use_four_group_ema_ghpa_pre_dilated_stage_aware=False,
                 use_four_group_ema_ghpa_stage_aware_dilation=False,
                 use_four_group_ema_ghpa_original_x4_local_branch=False,
                 use_four_group_ema_ghpa_residual_pxy_last_group=False,
                 use_four_group_ema_ghpa_direct_pxy_last_group=False,
                 use_four_group_ema_ghpa_residual_shared_pxy_last_two_groups=False,
                 use_four_group_ema_ghpa_direct_shared_pxy_last_two_groups=False,
                 use_four_group_ema_ghpa_direct_shared_pxy_last_two_groups_shared_projector=False,
                 use_four_group_ema_ghpa_direct_shared_pxy_last_three_groups=False,
                 use_four_group_ema_ghpa_pooled_residual_last_group=False,
                 use_four_group_ema_ghpa_pooled_residual_last_group_sigmoid=False,
                 use_four_group_ema_ghpa_x4_local_dualpool_residual=False,
                 use_four_group_ema_ghpa_x4_local_dualpool_downsample_residual=False,
                 use_four_group_ema_ghpa_x4_multidilated_concat_branch=False,
                 use_four_group_ema_ghpa_pooled_residual_parallel_last_group=False,
                 use_four_group_ema_ghpa_paired_ema_pxy_fusion=False,
                 use_four_group_ema_ghpa_post_fusion_dilated_1257=False,
                 use_four_group_ema_ghpa_post_fusion_dilated_1257_dw_gelu_pw=False,
                 use_four_group_ema_ghpa_serial_post_fusion_stage_aware=False,
                 use_four_group_ema_ghpa_pw_gelu_dw_gelu_pw_fusion=False,
                 use_four_group_ema_ghpa_pw_gelu_dw_fusion=False,
                 use_four_group_ema_ghpa_selective_ldw_fusion=False,
                 use_four_group_ema_ghpa_two_group_pooled_residual_post_fusion=False,
                 use_four_group_ema_ghpa_post_fusion_pooled_residual_gate=False,
                 use_four_group_ema_ghpa_post_fusion_pooled_residual_dw_only=False,
                 use_four_group_ema_ghpa_post_fusion_tridilated_dualpool_raw_residual=False,
                 use_four_group_ema_ghpa_shuffle_2413=False,
                 use_four_group_ema_ghpa_shuffle_1234_interleaved_halves=False,
                 use_four_group_ema_ghpa_ema_local_shuffle_dense_fusion=False,
                 use_four_group_ema_ghpa_ema_local_shuffle_group_output_fusion=False,
                 use_four_group_ema_ghpa_ema_local_pw_gelu_dw_pw_dense_fusion=False,
                 use_four_group_ema_ghpa_ema_local_pw_gelu_dilated_dw_1257_pw_dense_fusion=False,
                 use_four_group_ema_ghpa_ema_local_pw_gelu_dw_pw_dense_gelu_dw_fusion=False,
                 use_four_group_ema_ghpa_post_residual_group_pw=False,
                 use_four_group_ema_ghpa_pooled_preview_residual_gain=False,
                 star_preview_loss_weight=0.0,
                 use_mca_bridge=False,
                 input_adaptive_multi_axis_ghpa=False,
                 input_adaptive_multi_axis_residual_gates=False,
                 input_adaptive_multi_axis_x1_cross_share=False,
                 input_adaptive_multi_axis_x23_descriptor_cross_share=False,
                 cross_feature_gate_sigmoid=True,
                 cross_feature_gate_kernel='pointwise',
                 use_ega_v2=False,
                 use_ega_v4=False,
                 use_ega_v4_e2_only=False,
                 use_ega_v4_e3=False,
                 use_ega_v4_channelwise_alpha=False,
                 use_ega_v4_post_residual_cbam=False,
                 use_ega_bridge_all_stages=False,
                 use_bottleneck_residual_channel_attention=False,
                 use_bottleneck_residual_cbam3_attention=False,
                 use_bottleneck_residual_pointwise_spatial_gate=False,
                 use_bottleneck_residual_full_width_ema=False,
                 use_bottleneck_residual_full_width_ema_coordinate_attention=False,
                 use_bottleneck_residual_full_width_ema_pre_ln=False,
                 use_bottleneck_residual_full_width_ema_pre_ln_post_dw=False,
                 use_bottleneck_residual_global_fusion=False,
                 use_ega_v4_area_adaptive_residual_router=False,
                 use_ega_v4_size_mask=False,
                 use_ega_v4_three_cue_fusion=False,
                 use_ega_v4_four_cue_high_encoder_fusion=False,
                 use_ega_v4_three_cue_local_fusion=False,
                 use_ega_v4_three_cue_pw_decoder_local_fusion_sigmoid_residual=False,
                 use_ega_v4_three_cue_pw_reduce_ln_dw_sigmoid_residual=False,
                 use_ega_v4_three_cue_pw_gelu_dw_decoder_mask=False,
                 use_ega_v4_dw_gelu_pw_mask=False,
                 use_ega_v4_pw_gelu_dw_mask=False,
                 use_ega_v4_full_width_mask=False,
                 use_ega_v4_full_decoder_cue_mask=False,
                 use_ega_v4_full_decoder_cue_encoder_width_mask=False,
                 use_ega_v4_decoder_dw_gelu_pw_mask_context=False,
                 use_ega_v4_full_decoder_dw_gelu_pw_mask_context=False,
                 use_ega_v4_concat_norm=False,
                 use_ega_v4_direct_decoder_context=False,
                 use_ega_v4_direct_skip_value=False,
                 use_ega_v4_high_encoder_mask_context=False,
                 use_ega_v4_high_encoder_full_width_mask=False,
                 use_ega_v4_dual_context_mask_mixer=False,
                 use_ega_v4_dynamic_dual_context_mask_mixer=False,
                 use_ega_v4_dynamic_logit_dual_context_mask_mixer=False,
                 use_ega_v4_separate_value_dual_context_mask_mixer=False,
                 use_ega_v4_high_encoder_decoder_mask_context=False,
                 use_ega_v4_high_encoder_decoder_ln_dw_mask_context=False,
                 use_ega_v4_two_group_mask_q4=False,
                 use_ega_v4_two_group_encoder_decoder_postmix=False,
                 use_ega_v4_two_group_mask_c2=False,
                 use_ega_decoder_multidilation_fusion=False,
                 use_ega_split_sequential_context=False,
                 use_ega_split_post_cbam_dilation=False,
                 use_simple_xh_xl_fusion=False,
                 use_decoder_context_gab=False,
                 ghpa_feature_kernel_sizes=None,
                 x1_spatial_fixed_pool_mode='max',
                 encoder_dilated_mixer_rates=None,
                 use_hwd_first_two_maxpool=False,
                 use_lip_first_two_maxpool=False,
                 use_dual_pool_residual_downsample=False):
        super().__init__()

        self.bridge = bridge
        self.gt_ds = gt_ds
        self.use_mca_bridge = use_mca_bridge
        self.use_ega_v2 = use_ega_v2
        self.use_ega_v4 = use_ega_v4
        self.use_ega_v4_e2_only = use_ega_v4_e2_only
        self.use_ega_v4_e3 = use_ega_v4_e3
        self.use_ega_v4_channelwise_alpha = use_ega_v4_channelwise_alpha
        self.use_ega_v4_post_residual_cbam = use_ega_v4_post_residual_cbam
        self.use_ega_bridge_all_stages = use_ega_bridge_all_stages
        self.use_bottleneck_residual_channel_attention = (
            use_bottleneck_residual_channel_attention
        )
        self.use_bottleneck_residual_cbam3_attention = (
            use_bottleneck_residual_cbam3_attention
        )
        self.use_bottleneck_residual_pointwise_spatial_gate = (
            use_bottleneck_residual_pointwise_spatial_gate
        )
        self.use_bottleneck_residual_full_width_ema = (
            use_bottleneck_residual_full_width_ema
        )
        self.use_bottleneck_residual_full_width_ema_coordinate_attention = (
            use_bottleneck_residual_full_width_ema_coordinate_attention
        )
        self.use_bottleneck_residual_full_width_ema_pre_ln = (
            use_bottleneck_residual_full_width_ema_pre_ln
        )
        self.use_bottleneck_residual_full_width_ema_pre_ln_post_dw = (
            use_bottleneck_residual_full_width_ema_pre_ln_post_dw
        )
        self.use_bottleneck_residual_global_fusion = (
            use_bottleneck_residual_global_fusion
        )
        self.use_ega_v4_area_adaptive_residual_router = (
            use_ega_v4_area_adaptive_residual_router
        )
        self.use_ega_v4_size_mask = (
            use_ega_v4_size_mask
        )
        self.use_ega_v4_three_cue_fusion = (
            use_ega_v4_three_cue_fusion
        )
        self.use_ega_v4_four_cue_high_encoder_fusion = (
            use_ega_v4_four_cue_high_encoder_fusion
        )
        self.use_ega_v4_three_cue_local_fusion = (
            use_ega_v4_three_cue_local_fusion
        )
        self.use_ega_v4_three_cue_pw_decoder_local_fusion_sigmoid_residual = (
            use_ega_v4_three_cue_pw_decoder_local_fusion_sigmoid_residual
        )
        self.use_ega_v4_three_cue_pw_reduce_ln_dw_sigmoid_residual = (
            use_ega_v4_three_cue_pw_reduce_ln_dw_sigmoid_residual
        )
        self.use_ega_v4_three_cue_pw_gelu_dw_decoder_mask = (
            use_ega_v4_three_cue_pw_gelu_dw_decoder_mask
        )
        self.use_ega_v4_dw_gelu_pw_mask = use_ega_v4_dw_gelu_pw_mask
        self.use_ega_v4_pw_gelu_dw_mask = use_ega_v4_pw_gelu_dw_mask
        self.use_ega_v4_full_width_mask = use_ega_v4_full_width_mask
        self.use_ega_v4_full_decoder_cue_mask = (
            use_ega_v4_full_decoder_cue_mask
        )
        self.use_ega_v4_full_decoder_cue_encoder_width_mask = (
            use_ega_v4_full_decoder_cue_encoder_width_mask
        )
        self.use_ega_v4_decoder_dw_gelu_pw_mask_context = (
            use_ega_v4_decoder_dw_gelu_pw_mask_context
        )
        self.use_ega_v4_full_decoder_dw_gelu_pw_mask_context = (
            use_ega_v4_full_decoder_dw_gelu_pw_mask_context
        )
        self.use_ega_v4_concat_norm = use_ega_v4_concat_norm
        self.use_ega_v4_direct_decoder_context = (
            use_ega_v4_direct_decoder_context
        )
        self.use_ega_v4_direct_skip_value = use_ega_v4_direct_skip_value
        self.use_ega_v4_high_encoder_mask_context = (
            use_ega_v4_high_encoder_mask_context
        )
        self.use_ega_v4_high_encoder_full_width_mask = (
            use_ega_v4_high_encoder_full_width_mask
        )
        self.use_ega_v4_dual_context_mask_mixer = (
            use_ega_v4_dual_context_mask_mixer
        )
        self.use_ega_v4_dynamic_dual_context_mask_mixer = (
            use_ega_v4_dynamic_dual_context_mask_mixer
        )
        self.use_ega_v4_dynamic_logit_dual_context_mask_mixer = (
            use_ega_v4_dynamic_logit_dual_context_mask_mixer
        )
        self.use_ega_v4_separate_value_dual_context_mask_mixer = (
            use_ega_v4_separate_value_dual_context_mask_mixer
        )
        self.use_ega_v4_any_dual_context_mask_mixer = (
            self.use_ega_v4_dual_context_mask_mixer
            or self.use_ega_v4_dynamic_dual_context_mask_mixer
            or self.use_ega_v4_dynamic_logit_dual_context_mask_mixer
            or self.use_ega_v4_separate_value_dual_context_mask_mixer
        )
        self.use_ega_v4_high_encoder_decoder_mask_context = (
            use_ega_v4_high_encoder_decoder_mask_context
        )
        self.use_ega_v4_high_encoder_decoder_ln_dw_mask_context = (
            use_ega_v4_high_encoder_decoder_ln_dw_mask_context
        )
        self.use_ega_v4_two_group_mask_q4 = (
            use_ega_v4_two_group_mask_q4
        )
        self.use_ega_v4_two_group_encoder_decoder_postmix = (
            use_ega_v4_two_group_encoder_decoder_postmix
        )
        self.use_ega_v4_two_group_mask_c2 = (
            use_ega_v4_two_group_mask_c2
        )
        self.use_ega_decoder_multidilation_fusion = (
            use_ega_decoder_multidilation_fusion
        )
        self.use_ega_split_sequential_context = (
            use_ega_split_sequential_context
        )
        self.use_ega_split_post_cbam_dilation = (
            use_ega_split_post_cbam_dilation
        )
        self.use_simple_xh_xl_fusion = use_simple_xh_xl_fusion
        self.use_decoder_context_gab = use_decoder_context_gab
        self.use_ega_split_replacement = (
            self.use_ega_split_sequential_context
            or self.use_ega_split_post_cbam_dilation
        )
        bottleneck_attention_variants = sum((
            self.use_bottleneck_residual_channel_attention,
            self.use_bottleneck_residual_cbam3_attention,
            self.use_bottleneck_residual_pointwise_spatial_gate,
            self.use_bottleneck_residual_full_width_ema,
            self.use_bottleneck_residual_full_width_ema_coordinate_attention,
            self.use_bottleneck_residual_full_width_ema_pre_ln,
            self.use_bottleneck_residual_full_width_ema_pre_ln_post_dw,
            self.use_bottleneck_residual_global_fusion,
        ))
        if bottleneck_attention_variants > 1:
            raise ValueError(
                'Select only one bottleneck residual attention variant'
            )
        if (self.use_ega_v4_area_adaptive_residual_router
                and not self.use_ega_v4):
            raise ValueError(
                'use_ega_v4_area_adaptive_residual_router requires use_ega_v4=True'
            )
        if (self.use_ega_v4_area_adaptive_residual_router
                and self.use_ega_v4_e2_only):
            raise ValueError(
                'use_ega_v4_area_adaptive_residual_router requires EGA at E1'
            )
        if (self.use_ega_v4_area_adaptive_residual_router
                and not self.gt_ds):
            raise ValueError(
                'use_ega_v4_area_adaptive_residual_router requires gt_ds=True'
            )
        if (self.use_ega_v4_full_width_mask
                and not self.use_ega_v4):
            raise ValueError(
                'use_ega_v4_full_width_mask requires use_ega_v4=True'
            )
        if (self.use_ega_v4_full_width_mask
                and self.use_ega_v4_e2_only):
            raise ValueError(
                'use_ega_v4_full_width_mask requires EGA at E1 and E2'
            )
        if (self.use_ega_v4_full_width_mask
                and self.use_ega_v4_e3):
            raise ValueError(
                'use_ega_v4_full_width_mask supports E1 and E2 only'
            )
        if (self.use_ega_v4_full_width_mask
                and not self.use_ega_v4_channelwise_alpha):
            raise ValueError(
                'use_ega_v4_full_width_mask requires channel-wise alpha'
            )
        if (self.use_ega_v4_full_width_mask
                and (self.use_ega_v4_post_residual_cbam
                     or self.use_ega_v4_area_adaptive_residual_router
                     or self.use_ega_v4_size_mask
                     or self.use_ega_v4_three_cue_fusion
                     or self.use_ega_v4_three_cue_local_fusion
                     or self.use_ega_v4_three_cue_pw_decoder_local_fusion_sigmoid_residual
                     or self.use_ega_v4_three_cue_pw_reduce_ln_dw_sigmoid_residual
                     or self.use_ega_v4_three_cue_pw_gelu_dw_decoder_mask
                     or self.use_ega_v4_dw_gelu_pw_mask
                     or self.use_ega_v4_pw_gelu_dw_mask
                     or self.use_ega_v4_decoder_dw_gelu_pw_mask_context
                     or self.use_ega_v4_concat_norm
                     or self.use_ega_v4_direct_decoder_context
                     or self.use_ega_v4_direct_skip_value
                     or self.use_ega_v4_high_encoder_mask_context
                     or self.use_ega_v4_high_encoder_decoder_mask_context
                     or self.use_ega_v4_two_group_mask_q4
                     or self.use_ega_v4_two_group_mask_c2
                     or self.use_ega_v4_two_group_encoder_decoder_postmix)):
            raise ValueError(
                'use_ega_v4_full_width_mask is a standalone EGA v4 replacement'
            )
        if (self.use_ega_v4_full_decoder_cue_mask
                and not self.use_ega_v4):
            raise ValueError(
                'use_ega_v4_full_decoder_cue_mask requires use_ega_v4=True'
            )
        if (self.use_ega_v4_full_decoder_cue_mask
                and self.use_ega_v4_e2_only):
            raise ValueError(
                'use_ega_v4_full_decoder_cue_mask requires EGA at E1 and E2'
            )
        if (self.use_ega_v4_full_decoder_cue_mask
                and self.use_ega_v4_e3):
            raise ValueError(
                'use_ega_v4_full_decoder_cue_mask supports E1 and E2 only'
            )
        if (self.use_ega_v4_full_decoder_cue_mask
                and not self.use_ega_v4_channelwise_alpha):
            raise ValueError(
                'use_ega_v4_full_decoder_cue_mask requires channel-wise alpha'
            )
        if (self.use_ega_v4_full_decoder_cue_mask
                and (self.use_ega_v4_post_residual_cbam
                     or self.use_ega_v4_area_adaptive_residual_router
                     or self.use_ega_v4_size_mask
                     or self.use_ega_v4_three_cue_fusion
                     or self.use_ega_v4_three_cue_local_fusion
                     or self.use_ega_v4_three_cue_pw_decoder_local_fusion_sigmoid_residual
                     or self.use_ega_v4_three_cue_pw_reduce_ln_dw_sigmoid_residual
                     or self.use_ega_v4_three_cue_pw_gelu_dw_decoder_mask
                     or self.use_ega_v4_dw_gelu_pw_mask
                     or self.use_ega_v4_pw_gelu_dw_mask
                     or self.use_ega_v4_full_width_mask
                     or self.use_ega_v4_decoder_dw_gelu_pw_mask_context
                     or self.use_ega_v4_concat_norm
                     or self.use_ega_v4_direct_decoder_context
                     or self.use_ega_v4_direct_skip_value
                     or self.use_ega_v4_high_encoder_mask_context
                     or self.use_ega_v4_high_encoder_full_width_mask
                     or self.use_ega_v4_high_encoder_decoder_mask_context
                     or self.use_ega_v4_two_group_mask_q4
                     or self.use_ega_v4_two_group_mask_c2
                     or self.use_ega_v4_two_group_encoder_decoder_postmix)):
            raise ValueError(
                'use_ega_v4_full_decoder_cue_mask is a standalone EGA v4 '
                'replacement'
            )
        if (self.use_ega_v4_full_decoder_cue_encoder_width_mask
                and not self.use_ega_v4):
            raise ValueError(
                'use_ega_v4_full_decoder_cue_encoder_width_mask requires '
                'use_ega_v4=True'
            )
        if (self.use_ega_v4_full_decoder_cue_encoder_width_mask
                and self.use_ega_v4_e2_only):
            raise ValueError(
                'use_ega_v4_full_decoder_cue_encoder_width_mask requires '
                'EGA at E1 and E2'
            )
        if (self.use_ega_v4_full_decoder_cue_encoder_width_mask
                and self.use_ega_v4_e3):
            raise ValueError(
                'use_ega_v4_full_decoder_cue_encoder_width_mask supports '
                'E1 and E2 only'
            )
        if (self.use_ega_v4_full_decoder_cue_encoder_width_mask
                and not self.use_ega_v4_channelwise_alpha):
            raise ValueError(
                'use_ega_v4_full_decoder_cue_encoder_width_mask requires '
                'channel-wise alpha'
            )
        if (self.use_ega_v4_full_decoder_cue_encoder_width_mask
                and (self.use_ega_v4_post_residual_cbam
                     or self.use_ega_v4_area_adaptive_residual_router
                     or self.use_ega_v4_size_mask
                     or self.use_ega_v4_three_cue_fusion
                     or self.use_ega_v4_three_cue_local_fusion
                     or self.use_ega_v4_three_cue_pw_decoder_local_fusion_sigmoid_residual
                     or self.use_ega_v4_three_cue_pw_reduce_ln_dw_sigmoid_residual
                     or self.use_ega_v4_three_cue_pw_gelu_dw_decoder_mask
                     or self.use_ega_v4_dw_gelu_pw_mask
                     or self.use_ega_v4_pw_gelu_dw_mask
                     or self.use_ega_v4_full_width_mask
                     or self.use_ega_v4_full_decoder_cue_mask
                     or self.use_ega_v4_decoder_dw_gelu_pw_mask_context
                     or self.use_ega_v4_concat_norm
                     or self.use_ega_v4_direct_decoder_context
                     or self.use_ega_v4_direct_skip_value
                     or self.use_ega_v4_high_encoder_mask_context
                     or self.use_ega_v4_high_encoder_full_width_mask
                     or self.use_ega_v4_high_encoder_decoder_mask_context
                     or self.use_ega_v4_two_group_mask_q4
                     or self.use_ega_v4_two_group_mask_c2
                     or self.use_ega_v4_two_group_encoder_decoder_postmix)):
            raise ValueError(
                'use_ega_v4_full_decoder_cue_encoder_width_mask is a '
                'standalone EGA v4 replacement'
            )
        if (self.use_ega_v4_high_encoder_full_width_mask
                and not self.use_ega_v4):
            raise ValueError(
                'use_ega_v4_high_encoder_full_width_mask requires '
                'use_ega_v4=True'
            )
        if (self.use_ega_v4_high_encoder_full_width_mask
                and self.use_ega_v4_e2_only):
            raise ValueError(
                'use_ega_v4_high_encoder_full_width_mask requires EGA at '
                'E1 and E2'
            )
        if (self.use_ega_v4_high_encoder_full_width_mask
                and self.use_ega_v4_e3):
            raise ValueError(
                'use_ega_v4_high_encoder_full_width_mask supports E1 and '
                'E2 only'
            )
        if (self.use_ega_v4_high_encoder_full_width_mask
                and not self.use_ega_v4_channelwise_alpha):
            raise ValueError(
                'use_ega_v4_high_encoder_full_width_mask requires '
                'channel-wise alpha'
            )
        if (self.use_ega_v4_high_encoder_full_width_mask
                and (self.use_ega_v4_post_residual_cbam
                     or self.use_ega_v4_area_adaptive_residual_router
                     or self.use_ega_v4_size_mask
                     or self.use_ega_v4_three_cue_fusion
                     or self.use_ega_v4_three_cue_local_fusion
                     or self.use_ega_v4_three_cue_pw_decoder_local_fusion_sigmoid_residual
                     or self.use_ega_v4_three_cue_pw_reduce_ln_dw_sigmoid_residual
                     or self.use_ega_v4_three_cue_pw_gelu_dw_decoder_mask
                     or self.use_ega_v4_dw_gelu_pw_mask
                     or self.use_ega_v4_pw_gelu_dw_mask
                     or self.use_ega_v4_full_width_mask
                     or self.use_ega_v4_decoder_dw_gelu_pw_mask_context
                     or self.use_ega_v4_concat_norm
                     or self.use_ega_v4_direct_decoder_context
                     or self.use_ega_v4_direct_skip_value
                     or self.use_ega_v4_high_encoder_mask_context
                     or self.use_ega_v4_high_encoder_decoder_mask_context
                     or self.use_ega_v4_two_group_mask_q4
                     or self.use_ega_v4_two_group_mask_c2
                     or self.use_ega_v4_two_group_encoder_decoder_postmix)):
            raise ValueError(
                'use_ega_v4_high_encoder_full_width_mask is a standalone '
                'EGA v4 replacement'
            )
        if sum((
                self.use_ega_v4_dual_context_mask_mixer,
                self.use_ega_v4_dynamic_dual_context_mask_mixer,
                self.use_ega_v4_dynamic_logit_dual_context_mask_mixer,
                self.use_ega_v4_separate_value_dual_context_mask_mixer,
        )) > 1:
            raise ValueError(
                'Select only one dual-context mask mixer variant'
            )
        if (self.use_ega_v4_any_dual_context_mask_mixer
                and not self.use_ega_v4):
            raise ValueError(
                'Dual-context mask mixer requires use_ega_v4=True'
            )
        if (self.use_ega_v4_any_dual_context_mask_mixer
                and (self.use_ega_v4_e2_only or self.use_ega_v4_e3)):
            raise ValueError(
                'Dual-context mask mixer supports E1 and E2 only'
            )
        if (self.use_ega_v4_any_dual_context_mask_mixer
                and not self.use_ega_v4_channelwise_alpha):
            raise ValueError(
                'Dual-context mask mixer requires channel-wise alpha'
            )
        if (self.use_ega_v4_any_dual_context_mask_mixer
                and (self.use_ega_v4_post_residual_cbam
                     or self.use_ega_v4_area_adaptive_residual_router
                     or self.use_ega_v4_size_mask
                     or self.use_ega_v4_three_cue_fusion
                     or self.use_ega_v4_three_cue_local_fusion
                     or self.use_ega_v4_three_cue_pw_decoder_local_fusion_sigmoid_residual
                     or self.use_ega_v4_three_cue_pw_reduce_ln_dw_sigmoid_residual
                     or self.use_ega_v4_three_cue_pw_gelu_dw_decoder_mask
                     or self.use_ega_v4_dw_gelu_pw_mask
                     or self.use_ega_v4_pw_gelu_dw_mask
                     or self.use_ega_v4_full_width_mask
                     or self.use_ega_v4_full_decoder_cue_mask
                     or self.use_ega_v4_full_decoder_cue_encoder_width_mask
                     or self.use_ega_v4_decoder_dw_gelu_pw_mask_context
                     or self.use_ega_v4_full_decoder_dw_gelu_pw_mask_context
                     or self.use_ega_v4_concat_norm
                     or self.use_ega_v4_direct_decoder_context
                     or self.use_ega_v4_direct_skip_value
                     or self.use_ega_v4_high_encoder_mask_context
                     or self.use_ega_v4_high_encoder_full_width_mask
                     or self.use_ega_v4_high_encoder_decoder_mask_context
                     or self.use_ega_v4_high_encoder_decoder_ln_dw_mask_context
                     or self.use_ega_v4_two_group_mask_q4
                     or self.use_ega_v4_two_group_mask_c2
                     or self.use_ega_v4_two_group_encoder_decoder_postmix)):
            raise ValueError(
                'Dual-context mask mixer is a standalone EGA v4 replacement'
            )
        if (self.use_ega_v4_size_mask
                and not self.use_ega_v4):
            raise ValueError(
                'use_ega_v4_size_mask requires use_ega_v4=True'
            )
        if (self.use_ega_v4_size_mask
                and self.use_ega_v4_e2_only):
            raise ValueError(
                'use_ega_v4_size_mask requires EGA at E1 and E2'
            )
        if (self.use_ega_v4_size_mask
                and self.use_ega_v4_e3):
            raise ValueError(
                'use_ega_v4_size_mask supports E1 and E2 only'
            )
        if (self.use_ega_v4_size_mask
                and (self.use_ega_v4_two_group_mask_q4
                     or self.use_ega_v4_two_group_mask_c2
                     or self.use_ega_v4_two_group_encoder_decoder_postmix)):
            raise ValueError(
                'use_ega_v4_size_mask requires standard EGA v4'
            )
        if (self.use_ega_v4_size_mask
                and self.use_ega_v4_area_adaptive_residual_router):
            raise ValueError(
                'Select either size-masked EGA or the E1 residual router'
            )
        if (self.use_ega_v4_three_cue_fusion
                and not self.use_ega_v4):
            raise ValueError(
                'use_ega_v4_three_cue_fusion requires use_ega_v4=True'
            )
        if (self.use_ega_v4_three_cue_fusion
                and self.use_ega_v4_e2_only):
            raise ValueError(
                'use_ega_v4_three_cue_fusion requires EGA at E1 and E2'
            )
        if (self.use_ega_v4_three_cue_fusion
                and self.use_ega_v4_e3):
            raise ValueError(
                'use_ega_v4_three_cue_fusion supports E1 and E2 only'
            )
        if (self.use_ega_v4_three_cue_fusion
                and not self.use_ega_v4_channelwise_alpha):
            raise ValueError(
                'use_ega_v4_three_cue_fusion requires channel-wise alpha'
            )
        if (self.use_ega_v4_three_cue_fusion
                and (self.use_ega_v4_size_mask
                     or self.use_ega_v4_area_adaptive_residual_router
                     or self.use_ega_v4_direct_decoder_context
                     or self.use_ega_v4_direct_skip_value
                     or self.use_ega_v4_two_group_mask_q4
                     or self.use_ega_v4_two_group_mask_c2
                     or self.use_ega_v4_two_group_encoder_decoder_postmix)):
            raise ValueError(
                'use_ega_v4_three_cue_fusion is a standalone EGA v4 replacement'
            )
        if (self.use_ega_v4_four_cue_high_encoder_fusion
                and not self.use_ega_v4):
            raise ValueError(
                'use_ega_v4_four_cue_high_encoder_fusion requires '
                'use_ega_v4=True'
            )
        if (self.use_ega_v4_four_cue_high_encoder_fusion
                and self.use_ega_v4_e2_only):
            raise ValueError(
                'use_ega_v4_four_cue_high_encoder_fusion requires EGA at '
                'E1 and E2'
            )
        if (self.use_ega_v4_four_cue_high_encoder_fusion
                and self.use_ega_v4_e3):
            raise ValueError(
                'use_ega_v4_four_cue_high_encoder_fusion supports E1 and '
                'E2 only'
            )
        if (self.use_ega_v4_four_cue_high_encoder_fusion
                and not self.use_ega_v4_channelwise_alpha):
            raise ValueError(
                'use_ega_v4_four_cue_high_encoder_fusion requires '
                'channel-wise alpha'
            )
        if (self.use_ega_v4_four_cue_high_encoder_fusion
                and any((
                    self.use_ega_v4_post_residual_cbam,
                    self.use_ega_v4_area_adaptive_residual_router,
                    self.use_ega_v4_size_mask,
                    self.use_ega_v4_three_cue_fusion,
                    self.use_ega_v4_three_cue_local_fusion,
                    self.use_ega_v4_three_cue_pw_decoder_local_fusion_sigmoid_residual,
                    self.use_ega_v4_three_cue_pw_reduce_ln_dw_sigmoid_residual,
                    self.use_ega_v4_three_cue_pw_gelu_dw_decoder_mask,
                    self.use_ega_v4_dw_gelu_pw_mask,
                    self.use_ega_v4_pw_gelu_dw_mask,
                    self.use_ega_v4_full_width_mask,
                    self.use_ega_v4_full_decoder_cue_mask,
                    self.use_ega_v4_full_decoder_cue_encoder_width_mask,
                    self.use_ega_v4_decoder_dw_gelu_pw_mask_context,
                    self.use_ega_v4_full_decoder_dw_gelu_pw_mask_context,
                    self.use_ega_v4_concat_norm,
                    self.use_ega_v4_direct_decoder_context,
                    self.use_ega_v4_direct_skip_value,
                    self.use_ega_v4_high_encoder_mask_context,
                    self.use_ega_v4_high_encoder_full_width_mask,
                    self.use_ega_v4_any_dual_context_mask_mixer,
                    self.use_ega_v4_high_encoder_decoder_mask_context,
                    self.use_ega_v4_high_encoder_decoder_ln_dw_mask_context,
                    self.use_ega_v4_two_group_mask_q4,
                    self.use_ega_v4_two_group_mask_c2,
                    self.use_ega_v4_two_group_encoder_decoder_postmix,
                ))):
            raise ValueError(
                'use_ega_v4_four_cue_high_encoder_fusion is a standalone '
                'EGA v4 replacement'
            )
        if (self.use_ega_v4_three_cue_local_fusion
                and not self.use_ega_v4):
            raise ValueError(
                'use_ega_v4_three_cue_local_fusion requires use_ega_v4=True'
            )
        if (self.use_ega_v4_three_cue_local_fusion
                and self.use_ega_v4_e2_only):
            raise ValueError(
                'use_ega_v4_three_cue_local_fusion requires EGA at E1 and E2'
            )
        if (self.use_ega_v4_three_cue_local_fusion
                and self.use_ega_v4_e3):
            raise ValueError(
                'use_ega_v4_three_cue_local_fusion supports E1 and E2 only'
            )
        if (self.use_ega_v4_three_cue_local_fusion
                and not self.use_ega_v4_channelwise_alpha):
            raise ValueError(
                'use_ega_v4_three_cue_local_fusion requires channel-wise alpha'
            )
        if (self.use_ega_v4_three_cue_local_fusion
                and (self.use_ega_v4_size_mask
                     or self.use_ega_v4_three_cue_fusion
                     or self.use_ega_v4_dw_gelu_pw_mask
                     or self.use_ega_v4_pw_gelu_dw_mask
                     or self.use_ega_v4_area_adaptive_residual_router
                     or self.use_ega_v4_direct_decoder_context
                     or self.use_ega_v4_direct_skip_value
                     or self.use_ega_v4_two_group_mask_q4
                     or self.use_ega_v4_two_group_mask_c2
                     or self.use_ega_v4_two_group_encoder_decoder_postmix)):
            raise ValueError(
                'use_ega_v4_three_cue_local_fusion is a standalone EGA '
                'v4 replacement'
            )
        if (self.use_ega_v4_three_cue_pw_decoder_local_fusion_sigmoid_residual
                and not self.use_ega_v4):
            raise ValueError(
                'use_ega_v4_three_cue_pw_decoder_local_fusion_sigmoid_residual '
                'requires use_ega_v4=True'
            )
        if (self.use_ega_v4_three_cue_pw_decoder_local_fusion_sigmoid_residual
                and self.use_ega_v4_e2_only):
            raise ValueError(
                'use_ega_v4_three_cue_pw_decoder_local_fusion_sigmoid_residual '
                'requires EGA at E1 and E2'
            )
        if (self.use_ega_v4_three_cue_pw_decoder_local_fusion_sigmoid_residual
                and self.use_ega_v4_e3):
            raise ValueError(
                'use_ega_v4_three_cue_pw_decoder_local_fusion_sigmoid_residual '
                'supports E1 and E2 only'
            )
        if (self.use_ega_v4_three_cue_pw_decoder_local_fusion_sigmoid_residual
                and not self.use_ega_v4_channelwise_alpha):
            raise ValueError(
                'use_ega_v4_three_cue_pw_decoder_local_fusion_sigmoid_residual '
                'requires channel-wise alpha'
            )
        if (self.use_ega_v4_three_cue_pw_decoder_local_fusion_sigmoid_residual
                and (self.use_ega_v4_size_mask
                     or self.use_ega_v4_three_cue_fusion
                     or self.use_ega_v4_three_cue_local_fusion
                     or self.use_ega_v4_three_cue_pw_gelu_dw_decoder_mask
                     or self.use_ega_v4_dw_gelu_pw_mask
                     or self.use_ega_v4_pw_gelu_dw_mask
                     or self.use_ega_v4_decoder_dw_gelu_pw_mask_context
                     or self.use_ega_v4_concat_norm
                     or self.use_ega_v4_area_adaptive_residual_router
                     or self.use_ega_v4_direct_decoder_context
                     or self.use_ega_v4_direct_skip_value
                     or self.use_ega_v4_two_group_mask_q4
                     or self.use_ega_v4_two_group_mask_c2
                     or self.use_ega_v4_two_group_encoder_decoder_postmix)):
            raise ValueError(
                'use_ega_v4_three_cue_pw_decoder_local_fusion_sigmoid_residual '
                'is a standalone EGA v4 replacement'
            )
        if (self.use_ega_v4_three_cue_pw_reduce_ln_dw_sigmoid_residual
                and not self.use_ega_v4):
            raise ValueError(
                'use_ega_v4_three_cue_pw_reduce_ln_dw_sigmoid_residual '
                'requires use_ega_v4=True'
            )
        if (self.use_ega_v4_three_cue_pw_reduce_ln_dw_sigmoid_residual
                and self.use_ega_v4_e2_only):
            raise ValueError(
                'use_ega_v4_three_cue_pw_reduce_ln_dw_sigmoid_residual '
                'requires EGA at E1 and E2'
            )
        if (self.use_ega_v4_three_cue_pw_reduce_ln_dw_sigmoid_residual
                and self.use_ega_v4_e3):
            raise ValueError(
                'use_ega_v4_three_cue_pw_reduce_ln_dw_sigmoid_residual '
                'supports E1 and E2 only'
            )
        if (self.use_ega_v4_three_cue_pw_reduce_ln_dw_sigmoid_residual
                and not self.use_ega_v4_channelwise_alpha):
            raise ValueError(
                'use_ega_v4_three_cue_pw_reduce_ln_dw_sigmoid_residual '
                'requires channel-wise alpha'
            )
        if (self.use_ega_v4_three_cue_pw_reduce_ln_dw_sigmoid_residual
                and (self.use_ega_v4_size_mask
                     or self.use_ega_v4_three_cue_fusion
                     or self.use_ega_v4_three_cue_local_fusion
                     or self.use_ega_v4_three_cue_pw_decoder_local_fusion_sigmoid_residual
                     or self.use_ega_v4_three_cue_pw_gelu_dw_decoder_mask
                     or self.use_ega_v4_dw_gelu_pw_mask
                     or self.use_ega_v4_pw_gelu_dw_mask
                     or self.use_ega_v4_decoder_dw_gelu_pw_mask_context
                     or self.use_ega_v4_concat_norm
                     or self.use_ega_v4_area_adaptive_residual_router
                     or self.use_ega_v4_direct_decoder_context
                     or self.use_ega_v4_direct_skip_value
                     or self.use_ega_v4_two_group_mask_q4
                     or self.use_ega_v4_two_group_mask_c2
                     or self.use_ega_v4_two_group_encoder_decoder_postmix)):
            raise ValueError(
                'use_ega_v4_three_cue_pw_reduce_ln_dw_sigmoid_residual is '
                'a standalone EGA v4 replacement'
            )
        if (self.use_ega_v4_three_cue_pw_gelu_dw_decoder_mask
                and not self.use_ega_v4):
            raise ValueError(
                'use_ega_v4_three_cue_pw_gelu_dw_decoder_mask requires '
                'use_ega_v4=True'
            )
        if (self.use_ega_v4_three_cue_pw_gelu_dw_decoder_mask
                and self.use_ega_v4_e2_only):
            raise ValueError(
                'use_ega_v4_three_cue_pw_gelu_dw_decoder_mask requires '
                'EGA at E1 and E2'
            )
        if (self.use_ega_v4_three_cue_pw_gelu_dw_decoder_mask
                and self.use_ega_v4_e3):
            raise ValueError(
                'use_ega_v4_three_cue_pw_gelu_dw_decoder_mask supports '
                'E1 and E2 only'
            )
        if (self.use_ega_v4_three_cue_pw_gelu_dw_decoder_mask
                and not self.use_ega_v4_channelwise_alpha):
            raise ValueError(
                'use_ega_v4_three_cue_pw_gelu_dw_decoder_mask requires '
                'channel-wise alpha'
            )
        if (self.use_ega_v4_three_cue_pw_gelu_dw_decoder_mask
                and (self.use_ega_v4_size_mask
                     or self.use_ega_v4_three_cue_fusion
                     or self.use_ega_v4_three_cue_local_fusion
                     or self.use_ega_v4_dw_gelu_pw_mask
                     or self.use_ega_v4_pw_gelu_dw_mask
                     or self.use_ega_v4_decoder_dw_gelu_pw_mask_context
                     or self.use_ega_v4_concat_norm
                     or self.use_ega_v4_area_adaptive_residual_router
                     or self.use_ega_v4_direct_decoder_context
                     or self.use_ega_v4_direct_skip_value
                     or self.use_ega_v4_two_group_mask_q4
                     or self.use_ega_v4_two_group_mask_c2
                     or self.use_ega_v4_two_group_encoder_decoder_postmix)):
            raise ValueError(
                'use_ega_v4_three_cue_pw_gelu_dw_decoder_mask is a '
                'standalone EGA v4 replacement'
            )
        if (self.use_ega_v4_dw_gelu_pw_mask
                and not self.use_ega_v4):
            raise ValueError(
                'use_ega_v4_dw_gelu_pw_mask requires use_ega_v4=True'
            )
        if (self.use_ega_v4_dw_gelu_pw_mask
                and self.use_ega_v4_e2_only):
            raise ValueError(
                'use_ega_v4_dw_gelu_pw_mask requires EGA at E1 and E2'
            )
        if (self.use_ega_v4_dw_gelu_pw_mask
                and self.use_ega_v4_e3):
            raise ValueError(
                'use_ega_v4_dw_gelu_pw_mask supports E1 and E2 only'
            )
        if (self.use_ega_v4_dw_gelu_pw_mask
                and not self.use_ega_v4_channelwise_alpha):
            raise ValueError(
                'use_ega_v4_dw_gelu_pw_mask requires channel-wise alpha'
            )
        if (self.use_ega_v4_dw_gelu_pw_mask
                and (self.use_ega_v4_size_mask
                     or self.use_ega_v4_three_cue_fusion
                     or self.use_ega_v4_area_adaptive_residual_router
                     or self.use_ega_v4_direct_decoder_context
                     or self.use_ega_v4_direct_skip_value
                     or self.use_ega_v4_two_group_mask_q4
                     or self.use_ega_v4_two_group_mask_c2
                     or self.use_ega_v4_two_group_encoder_decoder_postmix)):
            raise ValueError(
                'use_ega_v4_dw_gelu_pw_mask is a standalone EGA v4 replacement'
            )
        if (self.use_ega_v4_pw_gelu_dw_mask
                and not self.use_ega_v4):
            raise ValueError(
                'use_ega_v4_pw_gelu_dw_mask requires use_ega_v4=True'
            )
        if (self.use_ega_v4_pw_gelu_dw_mask
                and self.use_ega_v4_e2_only):
            raise ValueError(
                'use_ega_v4_pw_gelu_dw_mask requires EGA at E1 and E2'
            )
        if (self.use_ega_v4_pw_gelu_dw_mask
                and self.use_ega_v4_e3):
            raise ValueError(
                'use_ega_v4_pw_gelu_dw_mask supports E1 and E2 only'
            )
        if (self.use_ega_v4_pw_gelu_dw_mask
                and not self.use_ega_v4_channelwise_alpha):
            raise ValueError(
                'use_ega_v4_pw_gelu_dw_mask requires channel-wise alpha'
            )
        if (self.use_ega_v4_pw_gelu_dw_mask
                and (self.use_ega_v4_size_mask
                     or self.use_ega_v4_three_cue_fusion
                     or self.use_ega_v4_dw_gelu_pw_mask
                     or self.use_ega_v4_area_adaptive_residual_router
                     or self.use_ega_v4_direct_decoder_context
                     or self.use_ega_v4_direct_skip_value
                     or self.use_ega_v4_two_group_mask_q4
                     or self.use_ega_v4_two_group_mask_c2
                     or self.use_ega_v4_two_group_encoder_decoder_postmix)):
            raise ValueError(
                'use_ega_v4_pw_gelu_dw_mask is a standalone EGA v4 replacement'
            )
        if (self.use_ega_v4_decoder_dw_gelu_pw_mask_context
                and not self.use_ega_v4):
            raise ValueError(
                'use_ega_v4_decoder_dw_gelu_pw_mask_context requires '
                'use_ega_v4=True'
            )
        if (self.use_ega_v4_decoder_dw_gelu_pw_mask_context
                and self.use_ega_v4_e2_only):
            raise ValueError(
                'use_ega_v4_decoder_dw_gelu_pw_mask_context requires EGA '
                'at E1 and E2'
            )
        if (self.use_ega_v4_decoder_dw_gelu_pw_mask_context
                and self.use_ega_v4_e3):
            raise ValueError(
                'use_ega_v4_decoder_dw_gelu_pw_mask_context supports E1 '
                'and E2 only'
            )
        if (self.use_ega_v4_decoder_dw_gelu_pw_mask_context
                and not self.use_ega_v4_channelwise_alpha):
            raise ValueError(
                'use_ega_v4_decoder_dw_gelu_pw_mask_context requires '
                'channel-wise alpha'
            )
        if (self.use_ega_v4_decoder_dw_gelu_pw_mask_context
                and (self.use_ega_v4_size_mask
                     or self.use_ega_v4_three_cue_fusion
                     or self.use_ega_v4_three_cue_local_fusion
                     or self.use_ega_v4_dw_gelu_pw_mask
                     or self.use_ega_v4_pw_gelu_dw_mask
                     or self.use_ega_v4_area_adaptive_residual_router
                     or self.use_ega_v4_direct_decoder_context
                     or self.use_ega_v4_direct_skip_value
                     or self.use_ega_v4_two_group_mask_q4
                     or self.use_ega_v4_two_group_mask_c2
                     or self.use_ega_v4_two_group_encoder_decoder_postmix)):
            raise ValueError(
                'use_ega_v4_decoder_dw_gelu_pw_mask_context is a standalone '
                'EGA v4 replacement'
            )
        if (self.use_ega_v4_full_decoder_dw_gelu_pw_mask_context
                and not self.use_ega_v4):
            raise ValueError(
                'use_ega_v4_full_decoder_dw_gelu_pw_mask_context requires '
                'use_ega_v4=True'
            )
        if (self.use_ega_v4_full_decoder_dw_gelu_pw_mask_context
                and self.use_ega_v4_e2_only):
            raise ValueError(
                'use_ega_v4_full_decoder_dw_gelu_pw_mask_context requires '
                'EGA at E1 and E2'
            )
        if (self.use_ega_v4_full_decoder_dw_gelu_pw_mask_context
                and self.use_ega_v4_e3):
            raise ValueError(
                'use_ega_v4_full_decoder_dw_gelu_pw_mask_context supports '
                'E1 and E2 only'
            )
        if (self.use_ega_v4_full_decoder_dw_gelu_pw_mask_context
                and not self.use_ega_v4_channelwise_alpha):
            raise ValueError(
                'use_ega_v4_full_decoder_dw_gelu_pw_mask_context requires '
                'channel-wise alpha'
            )
        if (self.use_ega_v4_full_decoder_dw_gelu_pw_mask_context
                and (self.use_ega_v4_post_residual_cbam
                     or self.use_ega_v4_area_adaptive_residual_router
                     or self.use_ega_v4_size_mask
                     or self.use_ega_v4_three_cue_fusion
                     or self.use_ega_v4_three_cue_local_fusion
                     or self.use_ega_v4_three_cue_pw_decoder_local_fusion_sigmoid_residual
                     or self.use_ega_v4_three_cue_pw_reduce_ln_dw_sigmoid_residual
                     or self.use_ega_v4_three_cue_pw_gelu_dw_decoder_mask
                     or self.use_ega_v4_dw_gelu_pw_mask
                     or self.use_ega_v4_pw_gelu_dw_mask
                     or self.use_ega_v4_full_width_mask
                     or self.use_ega_v4_full_decoder_cue_mask
                     or self.use_ega_v4_full_decoder_cue_encoder_width_mask
                     or self.use_ega_v4_decoder_dw_gelu_pw_mask_context
                     or self.use_ega_v4_concat_norm
                     or self.use_ega_v4_direct_decoder_context
                     or self.use_ega_v4_direct_skip_value
                     or self.use_ega_v4_high_encoder_mask_context
                     or self.use_ega_v4_high_encoder_full_width_mask
                     or self.use_ega_v4_high_encoder_decoder_mask_context
                     or self.use_ega_v4_high_encoder_decoder_ln_dw_mask_context
                     or self.use_ega_v4_two_group_mask_q4
                     or self.use_ega_v4_two_group_mask_c2
                     or self.use_ega_v4_two_group_encoder_decoder_postmix)):
            raise ValueError(
                'use_ega_v4_full_decoder_dw_gelu_pw_mask_context is a '
                'standalone EGA v4 replacement'
            )
        if self.use_ega_v4_concat_norm and not self.use_ega_v4:
            raise ValueError('use_ega_v4_concat_norm requires use_ega_v4=True')
        if self.use_ega_v4_concat_norm and self.use_ega_v4_e2_only:
            raise ValueError('use_ega_v4_concat_norm requires EGA at E1 and E2')
        if self.use_ega_v4_concat_norm and self.use_ega_v4_e3:
            raise ValueError('use_ega_v4_concat_norm supports E1 and E2 only')
        if (self.use_ega_v4_concat_norm
                and not self.use_ega_v4_channelwise_alpha):
            raise ValueError(
                'use_ega_v4_concat_norm requires channel-wise alpha'
            )
        if (self.use_ega_v4_concat_norm
                and (self.use_ega_v4_size_mask
                     or self.use_ega_v4_three_cue_fusion
                     or self.use_ega_v4_three_cue_local_fusion
                     or self.use_ega_v4_dw_gelu_pw_mask
                     or self.use_ega_v4_pw_gelu_dw_mask
                     or self.use_ega_v4_decoder_dw_gelu_pw_mask_context
                     or self.use_ega_v4_area_adaptive_residual_router
                     or self.use_ega_v4_direct_decoder_context
                     or self.use_ega_v4_direct_skip_value
                     or self.use_ega_v4_two_group_mask_q4
                     or self.use_ega_v4_two_group_mask_c2
                     or self.use_ega_v4_two_group_encoder_decoder_postmix)):
            raise ValueError(
                'use_ega_v4_concat_norm is a standalone EGA v4 replacement'
            )
        self.use_hwd_first_two_maxpool = use_hwd_first_two_maxpool
        self.use_lip_first_two_maxpool = use_lip_first_two_maxpool
        self.use_dual_pool_residual_downsample = (
            use_dual_pool_residual_downsample
        )
        if sum((
                self.use_hwd_first_two_maxpool,
                self.use_lip_first_two_maxpool,
                self.use_dual_pool_residual_downsample,
        )) > 1:
            raise ValueError(
                'Select only one encoder downsampling replacement'
            )
        if encoder_dilated_mixer_rates is not None:
            try:
                encoder_dilated_mixer_rates = tuple(
                    tuple(rates) for rates in encoder_dilated_mixer_rates
                )
            except TypeError as error:
                raise ValueError(
                    'encoder_dilated_mixer_rates must contain three dilation pairs'
                ) from error
            if (len(encoder_dilated_mixer_rates) != 3
                    or any(
                        len(rates) != 2
                        or any(not isinstance(rate, int) or rate <= 0
                               for rate in rates)
                        for rates in encoder_dilated_mixer_rates
                    )):
                raise ValueError(
                    'encoder_dilated_mixer_rates must contain three pairs of '
                    'positive integer dilation rates for encoder4, encoder5, '
                    'and encoder6'
                )
        self.encoder_dilated_mixer_rates = encoder_dilated_mixer_rates
        ega_replacement_count = sum((
            self.use_ega_decoder_multidilation_fusion,
            self.use_ega_split_sequential_context,
            self.use_ega_split_post_cbam_dilation,
            self.use_simple_xh_xl_fusion,
            self.use_decoder_context_gab,
        ))
        if ega_replacement_count > 1:
            raise ValueError('Select at most one decoder fusion replacement variant')
        if self.use_ega_split_replacement and (self.use_ega_v2 or self.use_ega_v4):
            raise ValueError(
                'Channel-split EGA replacements cannot be combined with EGA v2/v4'
            )
        if self.use_decoder_context_gab and gab_mode != 'independent':
            raise ValueError(
                'use_decoder_context_gab supports only gab_mode="independent"'
            )
        if self.use_ega_v2 and self.use_ega_v4:
            raise ValueError('use_ega_v2 and use_ega_v4 cannot be combined')
        if (self.use_ega_bridge_all_stages
                and (self.use_ega_v2 or self.use_ega_v4
                     or self.use_ega_decoder_multidilation_fusion
                     or self.use_ega_split_replacement
                     or self.use_simple_xh_xl_fusion
                     or self.use_decoder_context_gab)):
            raise ValueError(
                'use_ega_bridge_all_stages is a standalone replacement for '
                'GAB1--GAB5 and cannot be combined with another EGA or GAB '
                'variant'
            )
        if self.use_ega_bridge_all_stages and not bridge:
            raise ValueError('use_ega_bridge_all_stages=True requires bridge=True')
        if self.use_ega_bridge_all_stages and not gt_ds:
            raise ValueError(
                'use_ega_bridge_all_stages=True requires gt_ds=True for '
                'same-scale decoder predictions'
            )
        if (self.use_ega_v2
                and self.use_ega_decoder_multidilation_fusion):
            raise ValueError(
                'use_ega_v2 cannot be combined with '
                'use_ega_decoder_multidilation_fusion'
            )
        if self.use_ega_v4_e2_only and not self.use_ega_v4:
            raise ValueError(
                'use_ega_v4_e2_only=True requires use_ega_v4=True'
            )
        if self.use_ega_v4_e3 and not self.use_ega_v4:
            raise ValueError('use_ega_v4_e3=True requires use_ega_v4=True')
        if self.use_ega_v4_e3 and self.use_ega_v4_e2_only:
            raise ValueError(
                'use_ega_v4_e3=True cannot be combined with '
                'use_ega_v4_e2_only=True'
            )
        if self.use_ega_v4_channelwise_alpha and not self.use_ega_v4:
            raise ValueError(
                'use_ega_v4_channelwise_alpha=True requires use_ega_v4=True'
            )
        if self.use_ega_v4_post_residual_cbam and not self.use_ega_v4:
            raise ValueError(
                'use_ega_v4_post_residual_cbam=True requires use_ega_v4=True'
            )
        if (self.use_ega_v4_post_residual_cbam
                and (self.use_ega_v4_e2_only or self.use_ega_v4_e3
                     or self.use_ega_v4_area_adaptive_residual_router
                     or self.use_ega_v4_size_mask
                     or self.use_ega_v4_three_cue_fusion
                     or self.use_ega_v4_three_cue_local_fusion
                     or self.use_ega_v4_three_cue_pw_decoder_local_fusion_sigmoid_residual
                     or self.use_ega_v4_three_cue_pw_reduce_ln_dw_sigmoid_residual
                     or self.use_ega_v4_three_cue_pw_gelu_dw_decoder_mask
                     or self.use_ega_v4_dw_gelu_pw_mask
                     or self.use_ega_v4_pw_gelu_dw_mask
                     or self.use_ega_v4_decoder_dw_gelu_pw_mask_context
                     or self.use_ega_v4_concat_norm
                     or self.use_ega_v4_direct_decoder_context
                     or self.use_ega_v4_direct_skip_value
                     or self.use_ega_v4_two_group_mask_q4
                     or self.use_ega_v4_two_group_encoder_decoder_postmix
                     or self.use_ega_v4_two_group_mask_c2)):
            raise ValueError(
                'use_ega_v4_post_residual_cbam supports only standard EGA v4 '
                'at E1 and E2'
            )
        if (self.use_ega_v4_direct_decoder_context
                and not self.use_ega_v4):
            raise ValueError(
                'use_ega_v4_direct_decoder_context=True requires '
                'use_ega_v4=True'
            )
        if self.use_ega_v4_direct_skip_value and not self.use_ega_v4:
            raise ValueError(
                'use_ega_v4_direct_skip_value=True requires use_ega_v4=True'
            )
        if ((self.use_ega_v4_high_encoder_mask_context
             or self.use_ega_v4_any_dual_context_mask_mixer
             or self.use_ega_v4_high_encoder_decoder_mask_context
             or self.use_ega_v4_high_encoder_decoder_ln_dw_mask_context)
                and not self.use_ega_v4):
            raise ValueError(
                'High-encoder EGA mask context requires '
                'use_ega_v4=True'
            )
        if sum((
                self.use_ega_v4_high_encoder_mask_context,
                self.use_ega_v4_any_dual_context_mask_mixer,
                self.use_ega_v4_high_encoder_decoder_mask_context,
                self.use_ega_v4_high_encoder_decoder_ln_dw_mask_context,
        )) > 1:
            raise ValueError(
                'Select only one high-encoder EGA mask context variant'
            )
        if (self.use_ega_v4_high_encoder_decoder_ln_dw_mask_context
                and (self.use_ega_v4_high_encoder_full_width_mask
                     or self.use_ega_v4_full_width_mask
                     or self.use_ega_v4_full_decoder_cue_mask
                     or self.use_ega_v4_full_decoder_cue_encoder_width_mask)):
            raise ValueError(
                'use_ega_v4_high_encoder_decoder_ln_dw_mask_context is a '
                'standalone EGA v4 replacement'
            )
        if ((self.use_ega_v4_high_encoder_mask_context
             or self.use_ega_v4_any_dual_context_mask_mixer
             or self.use_ega_v4_high_encoder_decoder_mask_context
             or self.use_ega_v4_high_encoder_decoder_ln_dw_mask_context)
                and (self.use_ega_v4_e2_only
                     or self.use_ega_v4_e3
                     or not self.use_ega_v4_channelwise_alpha
                     or self.use_ega_v4_post_residual_cbam
                     or self.use_ega_v4_area_adaptive_residual_router
                     or self.use_ega_v4_size_mask
                     or self.use_ega_v4_three_cue_fusion
                     or self.use_ega_v4_three_cue_local_fusion
                     or self.use_ega_v4_three_cue_pw_decoder_local_fusion_sigmoid_residual
                     or self.use_ega_v4_three_cue_pw_reduce_ln_dw_sigmoid_residual
                     or self.use_ega_v4_three_cue_pw_gelu_dw_decoder_mask
                     or self.use_ega_v4_dw_gelu_pw_mask
                     or self.use_ega_v4_pw_gelu_dw_mask
                     or self.use_ega_v4_decoder_dw_gelu_pw_mask_context
                     or self.use_ega_v4_concat_norm
                     or self.use_ega_v4_direct_decoder_context
                     or self.use_ega_v4_direct_skip_value
                     or self.use_ega_v4_two_group_mask_q4
                     or self.use_ega_v4_two_group_mask_c2
                     or self.use_ega_v4_two_group_encoder_decoder_postmix)):
            raise ValueError(
                'High-encoder EGA mask contexts support only standalone '
                'channel-wise-alpha EGA v4 at E1 and E2'
            )
        if (self.use_ega_v4_two_group_mask_q4
                and not self.use_ega_v4):
            raise ValueError(
                'use_ega_v4_two_group_mask_q4=True requires '
                'use_ega_v4=True'
            )
        if (self.use_ega_v4_two_group_encoder_decoder_postmix
                and not self.use_ega_v4):
            raise ValueError(
                'use_ega_v4_two_group_encoder_decoder_postmix=True requires '
                'use_ega_v4=True'
            )
        if (self.use_ega_v4_two_group_mask_c2
                and not self.use_ega_v4):
            raise ValueError(
                'use_ega_v4_two_group_mask_c2=True requires '
                'use_ega_v4=True'
            )
        if sum((
                self.use_ega_v4_two_group_mask_q4,
                self.use_ega_v4_two_group_mask_c2,
                self.use_ega_v4_two_group_encoder_decoder_postmix,
        )) > 1:
            raise ValueError('Select only one two-group EGA variant')
        if (self.use_ega_v4_e3
                and (self.use_ega_v4_two_group_mask_q4
                     or self.use_ega_v4_two_group_mask_c2
                     or self.use_ega_v4_two_group_encoder_decoder_postmix)):
            raise ValueError(
                'use_ega_v4_e3 is currently supported only by the standard '
                'EGA v4 mask'
            )
        if (self.use_ega_v4_two_group_mask_q4
                and (self.use_ega_v4_direct_decoder_context
                     or self.use_ega_v4_direct_skip_value)):
            raise ValueError(
                'use_ega_v4_two_group_mask_q4 cannot be combined with '
                'the direct EGA v4 context/value flags'
            )
        if (self.use_ega_v4_two_group_mask_c2
                and (self.use_ega_v4_direct_decoder_context
                     or self.use_ega_v4_direct_skip_value)):
            raise ValueError(
                'use_ega_v4_two_group_mask_c2 cannot be combined '
                'with the direct EGA v4 context/value flags'
            )
        if (self.use_ega_v4_two_group_encoder_decoder_postmix
                and (self.use_ega_v4_direct_decoder_context
                     or self.use_ega_v4_direct_skip_value)):
            raise ValueError(
                'use_ega_v4_two_group_encoder_decoder_postmix cannot be '
                'combined with the direct EGA v4 context/value flags'
            )
        if (self.use_ega_decoder_multidilation_fusion
                and self.use_ega_v4):
            raise ValueError(
                'use_ega_decoder_multidilation_fusion cannot be combined '
                'with use_ega_v4'
            )
        if self.use_ega_v4 and not bridge:
            raise ValueError('use_ega_v4=True requires bridge=True')
        if self.use_ega_v4 and not gt_ds:
            raise ValueError(
                'use_ega_v4=True requires gt_ds=True to provide prediction logits'
            )
        if self.use_ega_v4 and input_channels not in (1, 3):
            raise ValueError('use_ega_v4=True requires input_channels to be 1 or 3')
        if (self.use_ega_v4_two_group_mask_q4
                and any(channel % 4 for channel in c_list[:2])):
            raise ValueError(
                'use_ega_v4_two_group_mask_q4=True requires E1/E2 '
                'channel counts divisible by 4'
            )
        if (self.use_ega_v4_two_group_mask_c2
                and any(channel % 2 for channel in c_list[:2])):
            raise ValueError(
                'use_ega_v4_two_group_mask_c2=True requires E1/E2 '
                'channel counts divisible by 2'
            )
        if (self.use_ega_v4_two_group_encoder_decoder_postmix
                and any(channel % 2 for channel in c_list[:2])):
            raise ValueError(
                'use_ega_v4_two_group_encoder_decoder_postmix=True requires '
                'E1/E2 channel counts divisible by 2'
            )
        if self.use_ega_v2 and not bridge:
            raise ValueError('use_ega_v2=True requires bridge=True')
        if self.use_ega_v2 and not gt_ds:
            raise ValueError(
                'use_ega_v2=True requires gt_ds=True to provide prediction logits'
            )
        if self.use_ega_v2 and input_channels not in (1, 3):
            raise ValueError('use_ega_v2=True requires input_channels to be 1 or 3')
        if (self.use_ega_decoder_multidilation_fusion
                and not gt_ds):
            raise ValueError(
                'use_ega_decoder_multidilation_fusion=True requires gt_ds=True'
            )
        if (self.use_ega_decoder_multidilation_fusion
                and input_channels not in (1, 3)):
            raise ValueError(
                'use_ega_decoder_multidilation_fusion=True requires '
                'input_channels to be 1 or 3'
            )
        if self.use_ega_split_replacement and not gt_ds:
            raise ValueError(
                'Channel-split EGA replacements require gt_ds=True for '
                'deep prediction guidance'
            )
        if self.use_ega_split_replacement and not bridge:
            raise ValueError(
                'Channel-split EGA replacements require bridge=True to retain GAB5'
            )
        if self.use_ega_split_replacement and input_channels not in (1, 3):
            raise ValueError(
                'Channel-split EGA replacements require input_channels to be 1 or 3'
            )
        if self.use_ega_split_replacement and any(channel % 4 for channel in c_list[:4]):
            raise ValueError(
                'Channel-split EGA replacements require c_list[0:4] to be '
                'divisible by 4'
            )
        if gab_mode not in ('independent', 'gridding_gab', 'sequential_concat'):
            raise ValueError(
                "gab_mode must be 'independent', 'gridding_gab', or "
                "'sequential_concat', "
                f"got {gab_mode!r}"
            )
        if len(gab_dilation_lists) != 5 or any(
                len(dilation_list) != 4 for dilation_list in gab_dilation_lists):
            raise ValueError(
                'gab_dilation_lists must contain five four-element dilation lists'
            )
        self.gab_mode = gab_mode
        self.gab_dilation_lists = tuple(
            tuple(dilation_list) for dilation_list in gab_dilation_lists
        )
        # ``encoder4_feature_kernel_sizes`` is retained for prior ablations
        # that intentionally change only the first GHPA.  A non-None global
        # setting applies the same x1/x2/x3 axial kernels to every GHPA.
        if ghpa_feature_kernel_sizes is not None:
            ghpa_feature_kernel_sizes = tuple(ghpa_feature_kernel_sizes)
        self.ghpa_feature_kernel_sizes = ghpa_feature_kernel_sizes
        encoder4_feature_kernel_sizes = tuple(encoder4_feature_kernel_sizes)
        default_feature_kernel_sizes = (3, 3, 3)
        if self.ghpa_feature_kernel_sizes is None:
            other_ghpa_feature_kernel_sizes = default_feature_kernel_sizes
        else:
            encoder4_feature_kernel_sizes = self.ghpa_feature_kernel_sizes
            other_ghpa_feature_kernel_sizes = self.ghpa_feature_kernel_sizes
        if x1_spatial_max_pool_strides is not None:
            x1_spatial_max_pool_strides = tuple(x1_spatial_max_pool_strides)
            if (len(x1_spatial_max_pool_strides) != 3
                    or any(not isinstance(stride, int) or stride <= 0
                           for stride in x1_spatial_max_pool_strides)):
                raise ValueError(
                    "x1_spatial_max_pool_strides must contain three positive "
                    "integer strides for 32x32, 16x16, and H/32 blocks"
                )
        self.x1_spatial_max_pool_strides = x1_spatial_max_pool_strides
        try:
            cross_feature_all_groups_dilation_rate_schedule = tuple(
                tuple(rates)
                for rates in cross_feature_all_groups_dilation_rate_schedule
            )
        except TypeError as error:
            raise ValueError(
                "cross_feature_all_groups_dilation_rate_schedule must contain "
                "three four-element dilation-rate tuples"
            ) from error
        if (len(cross_feature_all_groups_dilation_rate_schedule) != 3
                or any(
                    len(rates) != 4
                    or any(not isinstance(rate, int) or rate <= 0
                           for rate in rates)
                    for rates in cross_feature_all_groups_dilation_rate_schedule
                )):
            raise ValueError(
                "cross_feature_all_groups_dilation_rate_schedule must contain "
                "three four-element positive-integer tuples for 32x32, "
                "16x16, and 8x8 GHPA blocks"
            )
        self.cross_feature_all_groups_dilation_rate_schedule = (
            cross_feature_all_groups_dilation_rate_schedule
        )
        try:
            cross_feature_all_groups_x4_avg_pool_strides = tuple(
                cross_feature_all_groups_x4_avg_pool_strides
            )
        except TypeError as error:
            raise ValueError(
                "cross_feature_all_groups_x4_avg_pool_strides must contain "
                "three fixed AvgPool strides"
            ) from error
        if (len(cross_feature_all_groups_x4_avg_pool_strides) != 3
                or any(not isinstance(stride, int) or stride <= 0
                       for stride in cross_feature_all_groups_x4_avg_pool_strides)):
            raise ValueError(
                "cross_feature_all_groups_x4_avg_pool_strides must contain "
                "three positive integer strides for 32x32, 16x16, and "
                "8x8 GHPA blocks"
            )
        self.cross_feature_all_groups_x4_avg_pool_strides = (
            cross_feature_all_groups_x4_avg_pool_strides
        )
        if fusion_bottleneck_max_pool_strides is not None:
            fusion_bottleneck_max_pool_strides = tuple(
                fusion_bottleneck_max_pool_strides
            )
            if (len(fusion_bottleneck_max_pool_strides) != 3
                    or any(not isinstance(stride, int) or stride <= 0
                           for stride in fusion_bottleneck_max_pool_strides)):
                raise ValueError(
                    "fusion_bottleneck_max_pool_strides must contain three "
                    "positive integer strides for 32x32, 16x16, and H/32 "
                    "blocks"
                )
        self.fusion_bottleneck_max_pool_strides = (
            fusion_bottleneck_max_pool_strides
        )
        if x1_spatial_fixed_pool_mode not in ('avg', 'max'):
            raise ValueError(
                "x1_spatial_fixed_pool_mode must be 'avg' or 'max'"
            )
        self.x1_spatial_fixed_pool_mode = x1_spatial_fixed_pool_mode
        if (self.fusion_bottleneck_max_pool_strides is not None
                and not cross_feature_fusion_bottleneck_max_pool):
            raise ValueError(
                "fusion_bottleneck_max_pool_strides requires "
                "cross_feature_fusion_bottleneck_max_pool=True"
            )
        if sum((
                use_four_group_ema_ghpa,
                cross_feature_fusion_dual_pool_downsample_mask,
                cross_feature_fusion_dual_pool_downsample_mask_sigmoid,
                cross_feature_fusion_cross_share_avgpool_gate_channelwise_alpha,
                cross_feature_fusion_tridilated_dual_pool_sigmoid_gate,
                hwd_x123_independent_prior,
                shared_pxy_three_branch_prior,
                independent_pxy_three_branch_prior,
                shared_pxy_residual_sigmoid_prior,
                shared_pxy_x12_adaptive_x3_residual_sigmoid_prior,
        )) > 1:
            raise ValueError(
                "select only one whole-GHPA replacement"
            )
        if (cross_feature_fusion_tridilated_dual_pool_z4_router
                and not cross_feature_fusion_tridilated_dual_pool_sigmoid_gate):
            raise ValueError(
                "cross_feature_fusion_tridilated_dual_pool_z4_router requires "
                "cross_feature_fusion_tridilated_dual_pool_sigmoid_gate=True"
            )
        if (cross_feature_fusion_tridilated_dual_pool_cross_share_pointwise_first
                and not cross_feature_fusion_tridilated_dual_pool_sigmoid_gate):
            raise ValueError(
                "cross_feature_fusion_tridilated_dual_pool_cross_share_pointwise_first "
                "requires cross_feature_fusion_tridilated_dual_pool_sigmoid_gate=True"
            )
        if (
                cross_feature_fusion_tridilated_dual_pool_sigmoid_first_cross_share_pointwise_first
                and not cross_feature_fusion_tridilated_dual_pool_sigmoid_gate
        ):
            raise ValueError(
                "cross_feature_fusion_tridilated_dual_pool_sigmoid_first_cross_share_pointwise_first "
                "requires cross_feature_fusion_tridilated_dual_pool_sigmoid_gate=True"
            )
        if (
                cross_feature_fusion_tridilated_dual_pool_cross_share_pointwise_first_encoder4_only
                and not cross_feature_fusion_tridilated_dual_pool_sigmoid_gate
        ):
            raise ValueError(
                "cross_feature_fusion_tridilated_dual_pool_cross_share_pointwise_first_encoder4_only "
                "requires cross_feature_fusion_tridilated_dual_pool_sigmoid_gate=True"
            )
        if (
                cross_feature_fusion_tridilated_dual_pool_cross_share_pointwise_first_encoder4_only
                and (
                    cross_feature_fusion_tridilated_dual_pool_cross_share_pointwise_first
                    or cross_feature_fusion_tridilated_dual_pool_sigmoid_first_cross_share_pointwise_first
                    or cross_feature_fusion_tridilated_dual_pool_z4_router
                    or cross_feature_fusion_tridilated_dual_pool_z4_router_cross_share_pointwise_first
                )
        ):
            raise ValueError(
                "cross_feature_fusion_tridilated_dual_pool_cross_share_pointwise_first_encoder4_only "
                "cannot be combined with a global cross-share or z4-router variant"
            )
        if (
                cross_feature_fusion_tridilated_dual_pool_sigmoid_first_cross_share_pointwise_first
                and (
                    cross_feature_fusion_tridilated_dual_pool_cross_share_pointwise_first
                    or cross_feature_fusion_tridilated_dual_pool_z4_router
                    or cross_feature_fusion_tridilated_dual_pool_z4_router_cross_share_pointwise_first
                )
        ):
            raise ValueError(
                "cross_feature_fusion_tridilated_dual_pool_sigmoid_first_cross_share_pointwise_first "
                "cannot be combined with another cross-share or z4-router variant"
            )
        if (
                cross_feature_fusion_tridilated_dual_pool_z4_router_cross_share_pointwise_first
                and not (
                    cross_feature_fusion_tridilated_dual_pool_sigmoid_gate
                    and cross_feature_fusion_tridilated_dual_pool_z4_router
                )):
            raise ValueError(
                "cross_feature_fusion_tridilated_dual_pool_z4_router_cross_share_pointwise_first "
                "requires both the tri-dilated sigmoid gate and z4 router"
            )
        invalid_gab_stages = set(gab_pooled_pyramid_stages).difference({1, 2, 3, 4, 5})
        if invalid_gab_stages:
            raise ValueError(
                "gab_pooled_pyramid_stages contains invalid stages: "
                f"{sorted(invalid_gab_stages)}"
            )
        self.gab_pooled_pyramid_stages = frozenset(gab_pooled_pyramid_stages)
        if self.gab_mode != 'independent' and self.gab_pooled_pyramid_stages:
            raise ValueError(
                'non-independent gab_mode cannot be combined with '
                'gab_pooled_pyramid_stages'
            )
        if sum((
                cross_feature_x123_spatial_only,
                cross_feature_x123_spatial_feature_only,
                hwd_x123_independent_prior,
                shared_pxy_three_branch_prior,
                independent_pxy_three_branch_prior,
                shared_pxy_residual_sigmoid_prior,
                shared_pxy_x12_adaptive_x3_residual_sigmoid_prior,
        )) > 1:
            raise ValueError(
                "select only one x123 whole-GHPA replacement"
            )
        if use_original_ghpa and any((
                use_four_group_mca,
                use_four_group_ema_ghpa,
                input_adaptive_multi_axis_ghpa,
                cross_feature_x123_spatial_only,
                cross_feature_x123_spatial_feature_only,
                hwd_x123_independent_prior,
                shared_pxy_three_branch_prior,
                independent_pxy_three_branch_prior,
                shared_pxy_residual_sigmoid_prior,
                shared_pxy_x12_adaptive_x3_residual_sigmoid_prior,
                cross_feature_gate,
                cross_feature_qkv_attention,
                cross_feature_x1_spatial_pool,
                cross_feature_x1_half_resolution_pool_fusion,
                cross_feature_x1_half_resolution_pool_projected_fusion,
                cross_feature_x1_fixed8_pool_projected_fusion,
                cross_feature_group_weighted_max_pool_fusion,
                cross_feature_fusion_bottleneck_max_pool,
                cross_feature_fusion_dual_pool_downsample_mask,
                cross_feature_fusion_dual_pool_downsample_mask_sigmoid,
                cross_feature_fusion_cross_share_avgpool_gate_channelwise_alpha,
                cross_feature_fusion_tridilated_dual_pool_sigmoid_gate,
                cross_feature_x123_spatial_pool,
                cross_feature_x4_spatial_pool,
                cross_feature_hybrid_avgpool_prior,
        )):
            raise ValueError(
                'use_original_ghpa cannot be combined with a GHPA/GSAB ablation'
            )
        if use_four_group_mca and any((
                use_four_group_ema_ghpa,
                input_adaptive_multi_axis_ghpa,
                cross_feature_x123_spatial_only,
                cross_feature_x123_spatial_feature_only,
                hwd_x123_independent_prior,
                shared_pxy_three_branch_prior,
                independent_pxy_three_branch_prior,
                shared_pxy_residual_sigmoid_prior,
                shared_pxy_x12_adaptive_x3_residual_sigmoid_prior,
                cross_feature_fusion_dual_pool_downsample_mask,
                cross_feature_fusion_dual_pool_downsample_mask_sigmoid,
                cross_feature_fusion_cross_share_avgpool_gate_channelwise_alpha,
                cross_feature_fusion_tridilated_dual_pool_sigmoid_gate,
        )):
            raise ValueError(
                'use_four_group_mca cannot be combined with another '
                'whole-GHPA replacement'
            )
        if use_four_group_ema_ghpa and any((
                input_adaptive_multi_axis_ghpa,
                cross_feature_x123_spatial_only,
                cross_feature_x123_spatial_feature_only,
                hwd_x123_independent_prior,
                shared_pxy_three_branch_prior,
                independent_pxy_three_branch_prior,
                shared_pxy_residual_sigmoid_prior,
                shared_pxy_x12_adaptive_x3_residual_sigmoid_prior,
                cross_feature_fusion_dual_pool_downsample_mask,
                cross_feature_fusion_dual_pool_downsample_mask_sigmoid,
                cross_feature_fusion_cross_share_avgpool_gate_channelwise_alpha,
                cross_feature_fusion_tridilated_dual_pool_sigmoid_gate,
        )):
            raise ValueError(
                'use_four_group_ema_ghpa cannot be combined with another '
                'whole-GHPA replacement'
            )
        if (use_four_group_ema_ghpa_deepest_two_encoder_stages_only
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_deepest_two_encoder_stages_only '
                'requires use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_deepest_two_encoder_stages_only
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_deepest_two_encoder_stages_only '
                'requires use_four_group_ema_ghpa_residual_gates=True'
            )
        if (use_four_group_ema_ghpa_deepest_two_symmetric_stages
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_deepest_two_symmetric_stages '
                'requires use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_deepest_two_symmetric_stages
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_deepest_two_symmetric_stages '
                'requires use_four_group_ema_ghpa_residual_gates=True'
            )
        if (use_four_group_ema_ghpa_deepest_two_encoder_stages_only
                and use_four_group_ema_ghpa_deepest_two_symmetric_stages):
            raise ValueError(
                'Select either encoder-only or symmetric deepest-two EMA '
                'stage routing, not both'
            )
        if (use_four_group_ema_ghpa_post_fusion_tridilated_dualpool_raw_residual
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_post_fusion_tridilated_dualpool_raw_residual '
                'requires use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_post_fusion_tridilated_dualpool_raw_residual
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_post_fusion_tridilated_dualpool_raw_residual '
                'requires residual EMA gates'
            )
        if (use_four_group_ema_ghpa_post_residual_group_pw
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_post_residual_group_pw requires '
                'use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_post_residual_group_pw
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_post_residual_group_pw requires '
                'residual EMA gates'
            )
        if (use_four_group_ema_ghpa_post_residual_group_pw
                and use_four_group_ema_ghpa_post_fusion_tridilated_dualpool_raw_residual):
            raise ValueError(
                'use_four_group_ema_ghpa_post_residual_group_pw cannot be '
                'combined with the post-fusion tri-dilated residual'
            )
        if (use_four_group_ema_ghpa_pooled_preview_residual_gain
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_pooled_preview_residual_gain '
                'requires use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_pooled_preview_residual_gain
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_pooled_preview_residual_gain '
                'requires residual EMA gates'
            )
        if star_preview_loss_weight < 0:
            raise ValueError('star_preview_loss_weight must be non-negative')
        if (use_four_group_ema_ghpa_residual_gates
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_residual_gates requires '
                'use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_residual_spatial_addition
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_residual_spatial_addition requires '
                'use_four_group_ema_ghpa_residual_gates=True'
            )
        if (use_four_group_ema_ghpa_residual_spatial_addition
                and use_four_group_ema_ghpa_centered_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_residual_spatial_addition cannot be '
                'combined with use_four_group_ema_ghpa_centered_residual_gates'
            )
        if (use_four_group_ema_ghpa_group_scalar_residual_alpha
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_group_scalar_residual_alpha '
                'requires use_four_group_ema_ghpa_residual_gates=True'
            )
        if (use_four_group_ema_ghpa_group_scalar_residual_alpha
                and (use_four_group_ema_ghpa_spatial_residual_alpha
                     or use_four_group_ema_ghpa_shared_spatial_residual_alpha)):
            raise ValueError(
                'use_four_group_ema_ghpa_group_scalar_residual_alpha '
                'cannot be combined with a spatial residual alpha'
            )
        if (use_four_group_ema_ghpa_spatial_residual_alpha
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_spatial_residual_alpha requires '
                'use_four_group_ema_ghpa_residual_gates=True'
            )
        if (use_four_group_ema_ghpa_shared_spatial_residual_alpha
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_shared_spatial_residual_alpha '
                'requires use_four_group_ema_ghpa_residual_gates=True'
            )
        if (use_four_group_ema_ghpa_spatial_residual_alpha
                and use_four_group_ema_ghpa_shared_spatial_residual_alpha):
            raise ValueError(
                'Select only one spatial residual-alpha EMA variant'
            )
        if (use_four_group_ema_ghpa_residual_value_projection
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_residual_value_projection requires '
                'use_four_group_ema_ghpa_residual_gates=True'
            )
        if (use_four_group_ema_ghpa_residual_value_projection
                and use_four_group_ema_ghpa_centered_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_residual_value_projection cannot be '
                'combined with use_four_group_ema_ghpa_centered_residual_gates'
            )
        if (use_four_group_ema_ghpa_masked_value_pw_gelu_dw
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_masked_value_pw_gelu_dw requires '
                'use_four_group_ema_ghpa_residual_gates=True'
            )
        if (use_four_group_ema_ghpa_masked_value_pw_gelu_dw
                and use_four_group_ema_ghpa_residual_value_projection):
            raise ValueError(
                'use_four_group_ema_ghpa_masked_value_pw_gelu_dw and '
                'use_four_group_ema_ghpa_residual_value_projection are '
                'mutually exclusive'
            )
        if (use_four_group_ema_ghpa_masked_value_pw_gelu_dw
                and use_four_group_ema_ghpa_centered_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_masked_value_pw_gelu_dw cannot be '
                'combined with use_four_group_ema_ghpa_centered_residual_gates'
            )
        if (use_four_group_ema_ghpa_pre_group_projection
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_pre_group_projection requires '
                'use_four_group_ema_ghpa_residual_gates=True'
            )
        if (use_four_group_ema_ghpa_pre_group_projection
                and use_four_group_ema_ghpa_centered_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_pre_group_projection cannot be '
                'combined with use_four_group_ema_ghpa_centered_residual_gates'
            )
        if (use_four_group_ema_ghpa_pre_group_projection
                and use_four_group_ema_ghpa_residual_value_projection):
            raise ValueError(
                'use_four_group_ema_ghpa_pre_group_projection cannot be '
                'combined with use_four_group_ema_ghpa_residual_value_projection'
            )
        if (use_four_group_ema_ghpa_pre_group_pw_gelu_dw_projection
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_pre_group_pw_gelu_dw_projection '
                'requires use_four_group_ema_ghpa_residual_gates=True'
            )
        if (use_four_group_ema_ghpa_pre_group_pw_gelu_dw_projection
                and any((
                    use_four_group_ema_ghpa_pre_group_projection,
                    use_four_group_ema_ghpa_residual_value_projection,
                    use_four_group_ema_ghpa_centered_residual_gates,
                ))):
            raise ValueError(
                'use_four_group_ema_ghpa_pre_group_pw_gelu_dw_projection '
                'cannot be combined with another pre/residual-value projection'
            )
        if (use_four_group_ema_ghpa_shared_p_prior_interaction_channel_mask
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_shared_p_prior_interaction_channel_mask '
                'requires use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_shared_p_prior_interaction_channel_mask
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_shared_p_prior_interaction_channel_mask '
                'requires use_four_group_ema_ghpa_residual_gates=True'
            )
        if (use_four_group_ema_ghpa_pairwise_group_projection
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_pairwise_group_projection requires '
                'use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_pairwise_group_projection
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_pairwise_group_projection requires '
                'use_four_group_ema_ghpa_residual_gates=True'
            )
        if (use_four_group_ema_ghpa_pairwise_group_projection_deepest_two_encoder_stages
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_pairwise_group_projection_deepest_two_encoder_stages '
                'requires use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_pairwise_group_projection_deepest_two_encoder_stages
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_pairwise_group_projection_deepest_two_encoder_stages '
                'requires use_four_group_ema_ghpa_residual_gates=True'
            )
        if (use_four_group_ema_ghpa_pairwise_group_projection_deepest_two_encoder_stages
                and use_four_group_ema_ghpa_pairwise_group_projection):
            raise ValueError(
                'select either pairwise EMA at every GHPA stage or only at '
                'the two deepest encoder stages'
            )
        if (use_four_group_ema_ghpa_pairwise_group_projection_deepest_three_encoder_stages
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_pairwise_group_projection_deepest_three_encoder_stages '
                'requires use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_pairwise_group_projection_deepest_three_encoder_stages
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_pairwise_group_projection_deepest_three_encoder_stages '
                'requires use_four_group_ema_ghpa_residual_gates=True'
            )
        if (use_four_group_ema_ghpa_pairwise_group_projection_deepest_three_encoder_stages
                and any((
                    use_four_group_ema_ghpa_pairwise_group_projection,
                    use_four_group_ema_ghpa_pairwise_group_projection_deepest_two_encoder_stages,
                ))):
            raise ValueError(
                'select exactly one pairwise EMA stage scope'
            )
        if (use_four_group_ema_ghpa_pairwise_group_projection_without_norm
                and not use_four_group_ema_ghpa_pairwise_group_projection):
            raise ValueError(
                'use_four_group_ema_ghpa_pairwise_group_projection_without_norm '
                'requires '
                'use_four_group_ema_ghpa_pairwise_group_projection=True'
            )
        if (use_four_group_ema_ghpa_pairwise_group_projection_preserve_channels
                and not use_four_group_ema_ghpa_pairwise_group_projection):
            raise ValueError(
                'use_four_group_ema_ghpa_pairwise_group_projection_preserve_channels '
                'requires use_four_group_ema_ghpa_pairwise_group_projection=True'
            )
        if (use_four_group_ema_ghpa_pairwise_group_projection_preserve_channels
                and any((
                    use_four_group_ema_ghpa_post_fusion_dilated_1257,
                    use_four_group_ema_ghpa_serial_post_fusion_stage_aware,
                    use_four_group_ema_ghpa_pw_gelu_dw_gelu_pw_fusion,
                    use_four_group_ema_ghpa_pw_gelu_dw_fusion,
                ))):
            raise ValueError(
                'use_four_group_ema_ghpa_pairwise_group_projection_preserve_channels '
                'cannot be combined with a post-fusion EMA replacement'
            )
        if (use_four_group_ema_ghpa_pairwise_group_projection and any((
                use_eight_group_ema_ghpa,
                use_eight_group_ema_ghpa_highest_channel_stage,
                use_four_group_ema_ghpa_residual_value_projection,
                use_four_group_ema_ghpa_pre_group_projection,
                use_four_group_ema_ghpa_pre_group_pw_gelu_dw_projection,
                use_four_group_ema_ghpa_centered_residual_gates,
                use_four_group_ema_ghpa_original_x4_local_branch,
                use_four_group_ema_ghpa_x4_local_dualpool_residual,
                use_four_group_ema_ghpa_residual_pxy_last_group,
                use_four_group_ema_ghpa_residual_shared_pxy_last_two_groups,
                use_four_group_ema_ghpa_paired_ema_pxy_fusion,
        ))):
            raise ValueError(
                'use_four_group_ema_ghpa_pairwise_group_projection cannot '
                'be combined with another EMA group replacement variant'
            )
        if (use_eight_group_ema_ghpa and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_eight_group_ema_ghpa requires '
                'use_four_group_ema_ghpa=True'
            )
        if (use_eight_group_ema_ghpa_highest_channel_stage
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_eight_group_ema_ghpa_highest_channel_stage requires '
                'use_four_group_ema_ghpa=True'
            )
        if (use_two_group_ema_ghpa_low_channel_stages
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_two_group_ema_ghpa_low_channel_stages requires '
                'use_four_group_ema_ghpa=True'
            )
        if (use_eight_group_ema_ghpa
                and use_eight_group_ema_ghpa_highest_channel_stage):
            raise ValueError(
                'use_eight_group_ema_ghpa and '
                'use_eight_group_ema_ghpa_highest_channel_stage are '
                'mutually exclusive'
            )
        if (use_two_group_ema_ghpa_low_channel_stages and any((
                use_eight_group_ema_ghpa,
                use_eight_group_ema_ghpa_highest_channel_stage,
                use_four_group_ema_ghpa_pairwise_group_projection,
                use_four_group_ema_ghpa_original_x4_local_branch,
                use_four_group_ema_ghpa_x4_local_dualpool_residual,
                use_four_group_ema_ghpa_residual_pxy_last_group,
                use_four_group_ema_ghpa_residual_shared_pxy_last_two_groups,
                use_four_group_ema_ghpa_paired_ema_pxy_fusion,
                use_four_group_ema_ghpa_post_fusion_dilated_1257,
                use_four_group_ema_ghpa_post_fusion_dilated_1257_dw_gelu_pw,
                use_four_group_ema_ghpa_pre_dilated_1257,
                use_four_group_ema_ghpa_pre_dilated_stage_aware,
                use_four_group_ema_ghpa_stage_aware_dilation,
                use_four_group_ema_ghpa_serial_post_fusion_stage_aware,
        ))):
            raise ValueError(
                'use_two_group_ema_ghpa_low_channel_stages cannot be '
                'combined with an EMA variant that requires four groups at '
                'every GHPA stage'
            )
        if (use_eight_group_ema_ghpa and any((
                use_four_group_ema_ghpa_original_x4_local_branch,
                use_four_group_ema_ghpa_residual_pxy_last_group,
                use_four_group_ema_ghpa_residual_shared_pxy_last_two_groups,
                use_four_group_ema_ghpa_paired_ema_pxy_fusion,
                use_four_group_ema_ghpa_post_fusion_dilated_1257,
                use_four_group_ema_ghpa_post_fusion_dilated_1257_dw_gelu_pw,
                use_four_group_ema_ghpa_pre_dilated_1257,
                use_four_group_ema_ghpa_pre_dilated_stage_aware,
                use_four_group_ema_ghpa_stage_aware_dilation,
        ))):
            raise ValueError(
                'use_eight_group_ema_ghpa cannot be combined with a '
                'four-group-only EMA variant'
            )
        if (use_eight_group_ema_ghpa_highest_channel_stage and any((
                use_four_group_ema_ghpa_original_x4_local_branch,
                use_four_group_ema_ghpa_residual_pxy_last_group,
                use_four_group_ema_ghpa_residual_shared_pxy_last_two_groups,
                use_four_group_ema_ghpa_paired_ema_pxy_fusion,
                use_four_group_ema_ghpa_post_fusion_dilated_1257,
                use_four_group_ema_ghpa_post_fusion_dilated_1257_dw_gelu_pw,
                use_four_group_ema_ghpa_pre_dilated_1257,
                use_four_group_ema_ghpa_pre_dilated_stage_aware,
                use_four_group_ema_ghpa_stage_aware_dilation,
        ))):
            raise ValueError(
                'use_eight_group_ema_ghpa_highest_channel_stage cannot be '
                'combined with a four-group-only EMA variant'
            )
        if (use_four_group_ema_ghpa_original_x4_local_branch
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_original_x4_local_branch requires '
                'use_four_group_ema_ghpa_residual_gates=True'
            )
        if (use_four_group_ema_ghpa_x4_local_dualpool_residual
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_x4_local_dualpool_residual '
                'requires use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_x4_local_dualpool_residual
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_x4_local_dualpool_residual '
                'requires use_four_group_ema_ghpa_residual_gates=True '
                'for EMA groups 1--3'
            )
        if (use_four_group_ema_ghpa_x4_local_dualpool_downsample_residual
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_x4_local_dualpool_downsample_residual '
                'requires use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_x4_local_dualpool_downsample_residual
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_x4_local_dualpool_downsample_residual '
                'requires use_four_group_ema_ghpa_residual_gates=True '
                'for EMA groups 1--3'
            )
        if (use_four_group_ema_ghpa_x4_local_dualpool_downsample_residual and any((
                use_four_group_ema_ghpa_original_x4_local_branch,
                use_four_group_ema_ghpa_x4_local_dualpool_residual,
                use_four_group_ema_ghpa_residual_pxy_last_group,
                use_four_group_ema_ghpa_direct_pxy_last_group,
                use_four_group_ema_ghpa_residual_shared_pxy_last_two_groups,
                use_four_group_ema_ghpa_direct_shared_pxy_last_two_groups,
                use_four_group_ema_ghpa_direct_shared_pxy_last_two_groups_shared_projector,
                use_four_group_ema_ghpa_direct_shared_pxy_last_three_groups,
                use_four_group_ema_ghpa_pooled_residual_last_group,
                use_four_group_ema_ghpa_pooled_residual_parallel_last_group,
        ))):
            raise ValueError(
                'use_four_group_ema_ghpa_x4_local_dualpool_downsample_residual '
                'cannot be combined with another x4/Pxy/pooled hybrid branch'
            )
        if (use_four_group_ema_ghpa_x4_multidilated_concat_branch
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_x4_multidilated_concat_branch '
                'requires use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_x4_multidilated_concat_branch
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_x4_multidilated_concat_branch '
                'requires use_four_group_ema_ghpa_residual_gates=True '
                'for EMA groups 1--3'
            )
        if (use_four_group_ema_ghpa_x4_multidilated_concat_branch and any((
                use_four_group_ema_ghpa_original_x4_local_branch,
                use_four_group_ema_ghpa_x4_local_dualpool_residual,
                use_four_group_ema_ghpa_x4_local_dualpool_downsample_residual,
                use_four_group_ema_ghpa_residual_pxy_last_group,
                use_four_group_ema_ghpa_direct_pxy_last_group,
                use_four_group_ema_ghpa_residual_shared_pxy_last_two_groups,
                use_four_group_ema_ghpa_direct_shared_pxy_last_two_groups,
                use_four_group_ema_ghpa_direct_shared_pxy_last_two_groups_shared_projector,
                use_four_group_ema_ghpa_direct_shared_pxy_last_three_groups,
                use_four_group_ema_ghpa_pooled_residual_last_group,
                use_four_group_ema_ghpa_pooled_residual_parallel_last_group,
        ))):
            raise ValueError(
                'use_four_group_ema_ghpa_x4_multidilated_concat_branch '
                'cannot be combined with another x4/Pxy/pooled hybrid branch'
            )
        if (use_four_group_ema_ghpa_x4_local_dualpool_residual and any((
                use_four_group_ema_ghpa_original_x4_local_branch,
                use_four_group_ema_ghpa_residual_pxy_last_group,
                use_four_group_ema_ghpa_direct_pxy_last_group,
                use_four_group_ema_ghpa_residual_shared_pxy_last_two_groups,
                use_four_group_ema_ghpa_direct_shared_pxy_last_two_groups,
                use_four_group_ema_ghpa_direct_shared_pxy_last_two_groups_shared_projector,
                use_four_group_ema_ghpa_direct_shared_pxy_last_three_groups,
                use_four_group_ema_ghpa_pooled_residual_last_group,
                use_four_group_ema_ghpa_pooled_residual_parallel_last_group,
        ))):
            raise ValueError(
                'use_four_group_ema_ghpa_x4_local_dualpool_residual cannot '
                'be combined with another x4/Pxy/pooled hybrid branch'
            )
        if (use_four_group_ema_ghpa_residual_pxy_last_group
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_residual_pxy_last_group requires '
                'use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_residual_pxy_last_group
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_residual_pxy_last_group requires '
                'use_four_group_ema_ghpa_residual_gates=True'
            )
        if (use_four_group_ema_ghpa_residual_pxy_last_group
                and use_four_group_ema_ghpa_original_x4_local_branch):
            raise ValueError(
                'use_four_group_ema_ghpa_residual_pxy_last_group cannot be '
                'combined with use_four_group_ema_ghpa_original_x4_local_branch'
            )
        if (use_four_group_ema_ghpa_direct_pxy_last_group
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_direct_pxy_last_group requires '
                'use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_direct_pxy_last_group
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_direct_pxy_last_group requires '
                'use_four_group_ema_ghpa_residual_gates=True for groups 1--3'
            )
        if (use_four_group_ema_ghpa_direct_pxy_last_group and any((
                use_four_group_ema_ghpa_original_x4_local_branch,
                use_four_group_ema_ghpa_residual_pxy_last_group,
                use_four_group_ema_ghpa_residual_shared_pxy_last_two_groups,
        ))):
            raise ValueError(
                'use_four_group_ema_ghpa_direct_pxy_last_group cannot be '
                'combined with another x4/Pxy hybrid branch'
            )
        if (use_four_group_ema_ghpa_direct_shared_pxy_last_two_groups
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_direct_shared_pxy_last_two_groups '
                'requires use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_direct_shared_pxy_last_two_groups
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_direct_shared_pxy_last_two_groups '
                'requires use_four_group_ema_ghpa_residual_gates=True for '
                'groups 1--2'
            )
        if (use_four_group_ema_ghpa_direct_shared_pxy_last_two_groups and any((
                use_four_group_ema_ghpa_original_x4_local_branch,
                use_four_group_ema_ghpa_residual_pxy_last_group,
                use_four_group_ema_ghpa_direct_pxy_last_group,
                use_four_group_ema_ghpa_residual_shared_pxy_last_two_groups,
        ))):
            raise ValueError(
                'use_four_group_ema_ghpa_direct_shared_pxy_last_two_groups '
                'cannot be combined with another x4/Pxy hybrid branch'
            )
        if (use_four_group_ema_ghpa_direct_shared_pxy_last_two_groups_shared_projector
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_direct_shared_pxy_last_two_groups_shared_projector '
                'requires use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_direct_shared_pxy_last_two_groups_shared_projector
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_direct_shared_pxy_last_two_groups_shared_projector '
                'requires use_four_group_ema_ghpa_residual_gates=True for '
                'groups 1--2'
            )
        if (use_four_group_ema_ghpa_direct_shared_pxy_last_two_groups_shared_projector and any((
                use_four_group_ema_ghpa_original_x4_local_branch,
                use_four_group_ema_ghpa_residual_pxy_last_group,
                use_four_group_ema_ghpa_direct_pxy_last_group,
                use_four_group_ema_ghpa_residual_shared_pxy_last_two_groups,
                use_four_group_ema_ghpa_direct_shared_pxy_last_two_groups,
                use_four_group_ema_ghpa_direct_shared_pxy_last_three_groups,
        ))):
            raise ValueError(
                'use_four_group_ema_ghpa_direct_shared_pxy_last_two_groups_shared_projector '
                'cannot be combined with another x4/Pxy hybrid branch'
            )
        if (use_four_group_ema_ghpa_direct_shared_pxy_last_three_groups
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_direct_shared_pxy_last_three_groups '
                'requires use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_direct_shared_pxy_last_three_groups
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_direct_shared_pxy_last_three_groups '
                'requires use_four_group_ema_ghpa_residual_gates=True for '
                'group 1'
            )
        if (use_four_group_ema_ghpa_direct_shared_pxy_last_three_groups and any((
                use_four_group_ema_ghpa_original_x4_local_branch,
                use_four_group_ema_ghpa_residual_pxy_last_group,
                use_four_group_ema_ghpa_direct_pxy_last_group,
                use_four_group_ema_ghpa_residual_shared_pxy_last_two_groups,
                use_four_group_ema_ghpa_direct_shared_pxy_last_two_groups,
        ))):
            raise ValueError(
                'use_four_group_ema_ghpa_direct_shared_pxy_last_three_groups '
                'cannot be combined with another x4/Pxy hybrid branch'
            )
        if (use_four_group_ema_ghpa_residual_shared_pxy_last_two_groups
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_residual_shared_pxy_last_two_groups '
                'requires use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_residual_shared_pxy_last_two_groups
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_residual_shared_pxy_last_two_groups '
                'requires use_four_group_ema_ghpa_residual_gates=True'
            )
        if (use_four_group_ema_ghpa_residual_shared_pxy_last_two_groups
                and (use_four_group_ema_ghpa_original_x4_local_branch
                     or use_four_group_ema_ghpa_residual_pxy_last_group)):
            raise ValueError(
                'use_four_group_ema_ghpa_residual_shared_pxy_last_two_groups '
                'cannot be combined with another x4/Pxy hybrid branch'
            )
        if (use_four_group_ema_ghpa_pooled_residual_last_group
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_pooled_residual_last_group requires '
                'use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_pooled_residual_last_group
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_pooled_residual_last_group requires '
                'use_four_group_ema_ghpa_residual_gates=True'
            )
        if (use_four_group_ema_ghpa_pooled_residual_last_group_sigmoid
                and not use_four_group_ema_ghpa_pooled_residual_last_group):
            raise ValueError(
                'use_four_group_ema_ghpa_pooled_residual_last_group_sigmoid '
                'requires use_four_group_ema_ghpa_pooled_residual_last_group=True'
            )
        if (use_four_group_ema_ghpa_pooled_residual_last_group and any((
                use_four_group_ema_ghpa_original_x4_local_branch,
                use_four_group_ema_ghpa_residual_pxy_last_group,
                use_four_group_ema_ghpa_residual_shared_pxy_last_two_groups,
        ))):
            raise ValueError(
                'use_four_group_ema_ghpa_pooled_residual_last_group cannot '
                'be combined with another x4/Pxy hybrid branch'
            )
        if (use_four_group_ema_ghpa_pooled_residual_parallel_last_group
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_pooled_residual_parallel_last_group '
                'requires use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_pooled_residual_parallel_last_group
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_pooled_residual_parallel_last_group '
                'requires use_four_group_ema_ghpa_residual_gates=True'
            )
        if (use_four_group_ema_ghpa_pooled_residual_parallel_last_group
                and use_four_group_ema_ghpa_pooled_residual_last_group):
            raise ValueError(
                'select only one pooled last-group EMA variant'
            )
        if (use_four_group_ema_ghpa_pooled_residual_parallel_last_group
                and any((
                    use_four_group_ema_ghpa_original_x4_local_branch,
                    use_four_group_ema_ghpa_residual_pxy_last_group,
                    use_four_group_ema_ghpa_residual_shared_pxy_last_two_groups,
            ))):
            raise ValueError(
                'use_four_group_ema_ghpa_pooled_residual_parallel_last_group '
                'requires all four groups to retain residual EMA'
            )
        if (use_four_group_ema_ghpa_paired_ema_pxy_fusion
                and not use_four_group_ema_ghpa_residual_shared_pxy_last_two_groups):
            raise ValueError(
                'use_four_group_ema_ghpa_paired_ema_pxy_fusion requires '
                'use_four_group_ema_ghpa_residual_shared_pxy_last_two_groups=True'
            )
        if (use_four_group_ema_ghpa_post_fusion_dilated_1257
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_post_fusion_dilated_1257 requires '
                'use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_post_fusion_dilated_1257
                and use_four_group_ema_ghpa_paired_ema_pxy_fusion):
            raise ValueError(
                'use_four_group_ema_ghpa_post_fusion_dilated_1257 cannot '
                'be combined with use_four_group_ema_ghpa_paired_ema_pxy_fusion'
            )
        if (use_four_group_ema_ghpa_post_fusion_dilated_1257_dw_gelu_pw
                and not use_four_group_ema_ghpa_post_fusion_dilated_1257):
            raise ValueError(
                'use_four_group_ema_ghpa_post_fusion_dilated_1257_dw_gelu_pw '
                'requires use_four_group_ema_ghpa_post_fusion_dilated_1257=True'
            )
        if (use_four_group_ema_ghpa_shuffle_2413
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_shuffle_2413 requires '
                'use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_shuffle_2413 and any((
                use_eight_group_ema_ghpa,
                use_eight_group_ema_ghpa_highest_channel_stage,
                use_two_group_ema_ghpa_low_channel_stages,
                use_four_group_ema_ghpa_paired_ema_pxy_fusion,
                use_four_group_ema_ghpa_two_group_pooled_residual_post_fusion,
        ))):
            raise ValueError(
                'use_four_group_ema_ghpa_shuffle_2413 requires exactly four '
                'independent EMA groups'
            )
        if (use_four_group_ema_ghpa_shuffle_1234_interleaved_halves
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_shuffle_1234_interleaved_halves '
                'requires use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_shuffle_1234_interleaved_halves and any((
                use_four_group_ema_ghpa_shuffle_2413,
                use_eight_group_ema_ghpa,
                use_eight_group_ema_ghpa_highest_channel_stage,
                use_two_group_ema_ghpa_low_channel_stages,
                use_four_group_ema_ghpa_paired_ema_pxy_fusion,
                use_four_group_ema_ghpa_two_group_pooled_residual_post_fusion,
        ))):
            raise ValueError(
                'use_four_group_ema_ghpa_shuffle_1234_interleaved_halves '
                'requires exactly four independent EMA groups'
            )
        if (use_four_group_ema_ghpa_ema_local_shuffle_dense_fusion
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_ema_local_shuffle_dense_fusion '
                'requires use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_ema_local_shuffle_dense_fusion
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_ema_local_shuffle_dense_fusion '
                'requires residual EMA gates'
            )
        if (use_four_group_ema_ghpa_ema_local_shuffle_dense_fusion and any((
                use_eight_group_ema_ghpa,
                use_eight_group_ema_ghpa_highest_channel_stage,
                use_two_group_ema_ghpa_low_channel_stages,
                use_four_group_ema_ghpa_shuffle_2413,
                use_four_group_ema_ghpa_shuffle_1234_interleaved_halves,
                use_four_group_ema_ghpa_paired_ema_pxy_fusion,
                use_four_group_ema_ghpa_two_group_pooled_residual_post_fusion,
        ))):
            raise ValueError(
                'use_four_group_ema_ghpa_ema_local_shuffle_dense_fusion '
                'requires exactly four independent residual-EMA groups'
            )
        if (use_four_group_ema_ghpa_ema_local_shuffle_group_output_fusion
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_ema_local_shuffle_group_output_fusion '
                'requires use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_ema_local_shuffle_group_output_fusion
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_ema_local_shuffle_group_output_fusion '
                'requires residual EMA gates'
            )
        if (use_four_group_ema_ghpa_ema_local_shuffle_group_output_fusion and any((
                use_four_group_ema_ghpa_ema_local_shuffle_dense_fusion,
                use_eight_group_ema_ghpa,
                use_eight_group_ema_ghpa_highest_channel_stage,
                use_two_group_ema_ghpa_low_channel_stages,
                use_four_group_ema_ghpa_shuffle_2413,
                use_four_group_ema_ghpa_shuffle_1234_interleaved_halves,
                use_four_group_ema_ghpa_paired_ema_pxy_fusion,
                use_four_group_ema_ghpa_two_group_pooled_residual_post_fusion,
        ))):
            raise ValueError(
                'use_four_group_ema_ghpa_ema_local_shuffle_group_output_fusion '
                'requires exactly four independent residual-EMA groups'
            )
        if (use_four_group_ema_ghpa_pw_gelu_dw_gelu_pw_fusion
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_pw_gelu_dw_gelu_pw_fusion requires '
                'use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_pw_gelu_dw_fusion
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_pw_gelu_dw_fusion requires '
                'use_four_group_ema_ghpa=True'
            )
        if ((use_four_group_ema_ghpa_pw_gelu_dw_gelu_pw_fusion
             or use_four_group_ema_ghpa_pw_gelu_dw_fusion) and any((
                use_four_group_ema_ghpa_post_fusion_dilated_1257,
                use_four_group_ema_ghpa_serial_post_fusion_stage_aware,
                use_four_group_ema_ghpa_paired_ema_pxy_fusion,
        ))):
            raise ValueError(
                'pointwise-first EMA fusion cannot '
                'be combined with another post-fusion EMA replacement'
            )
        if (use_four_group_ema_ghpa_pw_gelu_dw_gelu_pw_fusion
                and use_four_group_ema_ghpa_pw_gelu_dw_fusion):
            raise ValueError(
                'use_four_group_ema_ghpa_pw_gelu_dw_gelu_pw_fusion and '
                'use_four_group_ema_ghpa_pw_gelu_dw_fusion are mutually exclusive'
            )
        if (use_four_group_ema_ghpa_two_group_pooled_residual_post_fusion
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_two_group_pooled_residual_post_fusion '
                'requires use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_two_group_pooled_residual_post_fusion
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_two_group_pooled_residual_post_fusion '
                'requires use_four_group_ema_ghpa_residual_gates=True'
            )
        if (use_four_group_ema_ghpa_two_group_pooled_residual_post_fusion
                and any((
                    use_four_group_ema_ghpa_post_fusion_dilated_1257,
                    use_four_group_ema_ghpa_serial_post_fusion_stage_aware,
                    use_four_group_ema_ghpa_pw_gelu_dw_gelu_pw_fusion,
                    use_four_group_ema_ghpa_pw_gelu_dw_fusion,
                    use_four_group_ema_ghpa_paired_ema_pxy_fusion,
                    use_four_group_ema_ghpa_pairwise_group_projection_preserve_channels,
                ))):
            raise ValueError(
                'use_four_group_ema_ghpa_two_group_pooled_residual_post_fusion '
                'cannot be combined with another post-fusion EMA replacement'
            )
        if (use_four_group_ema_ghpa_post_fusion_pooled_residual_gate
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_post_fusion_pooled_residual_gate '
                'requires use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_post_fusion_pooled_residual_gate
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_post_fusion_pooled_residual_gate '
                'requires use_four_group_ema_ghpa_residual_gates=True'
            )
        if (use_four_group_ema_ghpa_post_fusion_pooled_residual_gate
                and use_four_group_ema_ghpa_post_fusion_pooled_residual_dw_only):
            raise ValueError(
                'select only one post-fusion pooled residual mask variant'
            )
        if (use_four_group_ema_ghpa_post_fusion_pooled_residual_gate
                and any((
                    use_four_group_ema_ghpa_post_fusion_dilated_1257,
                    use_four_group_ema_ghpa_serial_post_fusion_stage_aware,
                    use_four_group_ema_ghpa_pw_gelu_dw_gelu_pw_fusion,
                    use_four_group_ema_ghpa_pw_gelu_dw_fusion,
                    use_four_group_ema_ghpa_two_group_pooled_residual_post_fusion,
                    use_four_group_ema_ghpa_paired_ema_pxy_fusion,
                    use_four_group_ema_ghpa_pairwise_group_projection_preserve_channels,
                ))):
            raise ValueError(
                'use_four_group_ema_ghpa_post_fusion_pooled_residual_gate '
                'cannot be combined with another post-fusion EMA replacement'
            )
        if (use_four_group_ema_ghpa_post_fusion_pooled_residual_dw_only
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_post_fusion_pooled_residual_dw_only '
                'requires use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_post_fusion_pooled_residual_dw_only
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_post_fusion_pooled_residual_dw_only '
                'requires use_four_group_ema_ghpa_residual_gates=True'
            )
        if (use_four_group_ema_ghpa_post_fusion_pooled_residual_dw_only
                and any((
                    use_four_group_ema_ghpa_post_fusion_dilated_1257,
                    use_four_group_ema_ghpa_serial_post_fusion_stage_aware,
                    use_four_group_ema_ghpa_pw_gelu_dw_gelu_pw_fusion,
                    use_four_group_ema_ghpa_pw_gelu_dw_fusion,
                    use_four_group_ema_ghpa_two_group_pooled_residual_post_fusion,
                    use_four_group_ema_ghpa_paired_ema_pxy_fusion,
                    use_four_group_ema_ghpa_pairwise_group_projection_preserve_channels,
                ))):
            raise ValueError(
                'use_four_group_ema_ghpa_post_fusion_pooled_residual_dw_only '
                'cannot be combined with another post-fusion EMA replacement'
            )
        if (use_four_group_ema_ghpa_serial_post_fusion_stage_aware
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_serial_post_fusion_stage_aware '
                'requires use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_serial_post_fusion_stage_aware
                and use_four_group_ema_ghpa_post_fusion_dilated_1257):
            raise ValueError(
                'use_four_group_ema_ghpa_serial_post_fusion_stage_aware '
                'cannot be combined with the parallel post-fusion mixer'
            )
        if (use_four_group_ema_ghpa_serial_post_fusion_stage_aware
                and (use_eight_group_ema_ghpa
                     or use_eight_group_ema_ghpa_highest_channel_stage)):
            raise ValueError(
                'use_four_group_ema_ghpa_serial_post_fusion_stage_aware '
                'requires four EMA groups at every GHPA stage'
            )
        if (use_four_group_ema_ghpa_centered_residual_gates
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_centered_residual_gates requires '
                'use_four_group_ema_ghpa_residual_gates=True'
            )
        if (use_four_group_ema_ghpa_pooled_residual_parallel_last_group
                and use_four_group_ema_ghpa_centered_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_pooled_residual_parallel_last_group '
                'cannot be combined with '
                'use_four_group_ema_ghpa_centered_residual_gates'
            )
        if (use_four_group_ema_ghpa_dynamic_channel_residual_amplitude
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_dynamic_channel_residual_amplitude '
                'requires use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_dynamic_channel_residual_amplitude
                and not use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_dynamic_channel_residual_amplitude '
                'requires use_four_group_ema_ghpa_residual_gates=True'
            )
        if (use_four_group_ema_ghpa_dynamic_channel_residual_amplitude
                and use_four_group_ema_ghpa_centered_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_dynamic_channel_residual_amplitude '
                'cannot be combined with '
                'use_four_group_ema_ghpa_centered_residual_gates'
            )
        if (use_four_group_ema_ghpa_local_depthwise_first
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_local_depthwise_first requires '
                'use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_local_dense_conv3x3
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_local_dense_conv3x3 requires '
                'use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_local_kernel5
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_local_kernel5 requires '
                'use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_local_dense_conv3x3
                and use_four_group_ema_ghpa_local_depthwise_first):
            raise ValueError(
                'use_four_group_ema_ghpa_local_dense_conv3x3 cannot be '
                'combined with use_four_group_ema_ghpa_local_depthwise_first'
            )
        if (use_four_group_ema_ghpa_local_kernel5
                and use_four_group_ema_ghpa_local_dense_conv3x3):
            raise ValueError(
                'use_four_group_ema_ghpa_local_kernel5 cannot be combined '
                'with use_four_group_ema_ghpa_local_dense_conv3x3'
            )
        if (use_four_group_ema_ghpa_pre_dilated_1257
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_pre_dilated_1257 requires '
                'use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_pre_dilated_stage_aware
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_pre_dilated_stage_aware requires '
                'use_four_group_ema_ghpa=True'
            )
        if (use_four_group_ema_ghpa_pre_dilated_1257
                and use_four_group_ema_ghpa_pre_dilated_stage_aware):
            raise ValueError(
                'use_four_group_ema_ghpa_pre_dilated_1257 cannot be '
                'combined with '
                'use_four_group_ema_ghpa_pre_dilated_stage_aware'
            )
        if (use_four_group_ema_ghpa_stage_aware_dilation
                and not use_four_group_ema_ghpa):
            raise ValueError(
                'use_four_group_ema_ghpa_stage_aware_dilation requires '
                'use_four_group_ema_ghpa=True'
            )
        if input_adaptive_multi_axis_ghpa and any((
                cross_feature_x123_spatial_only,
                cross_feature_x123_spatial_feature_only,
                hwd_x123_independent_prior,
                shared_pxy_three_branch_prior,
                independent_pxy_three_branch_prior,
                shared_pxy_residual_sigmoid_prior,
                shared_pxy_x12_adaptive_x3_residual_sigmoid_prior,
                cross_feature_fusion_cross_share_avgpool_gate_channelwise_alpha,
                cross_feature_fusion_tridilated_dual_pool_sigmoid_gate,
        )):
            raise ValueError(
                "input_adaptive_multi_axis_ghpa cannot be combined with "
                "the x123 spatial-only variants"
            )
        if (input_adaptive_multi_axis_residual_gates
                and not input_adaptive_multi_axis_ghpa):
            raise ValueError(
                "input_adaptive_multi_axis_residual_gates requires "
                "input_adaptive_multi_axis_ghpa=True"
            )
        if (input_adaptive_multi_axis_x1_cross_share
                and not input_adaptive_multi_axis_ghpa):
            raise ValueError(
                "input_adaptive_multi_axis_x1_cross_share requires "
                "input_adaptive_multi_axis_ghpa=True"
            )
        if (input_adaptive_multi_axis_x23_descriptor_cross_share
                and not input_adaptive_multi_axis_ghpa):
            raise ValueError(
                "input_adaptive_multi_axis_x23_descriptor_cross_share "
                "requires input_adaptive_multi_axis_ghpa=True"
            )
        if (input_adaptive_multi_axis_x23_descriptor_cross_share
                and not input_adaptive_multi_axis_x1_cross_share):
            raise ValueError(
                "input_adaptive_multi_axis_x23_descriptor_cross_share "
                "requires input_adaptive_multi_axis_x1_cross_share=True"
            )
        # The E4-only cross-share ablation must not shift the random
        # initialization of E5/E6, the decoder, or GAB relative to the
        # full-width tri-dilated reference.  This unregistered shadow is
        # constructed and initialized in the reference E4's place solely to
        # consume its RNG sequence.
        encoder4_rng_shadow = None
        # The shared-Pxy experiment replaces the directional prior branches
        # but retains the paper x4 and output branches.  Keep one ordinary
        # GHPA shadow for every replacement block so those retained branches
        # can receive *exactly* the same seeded initialization as the
        # ega_v4_channelwise_alpha baseline.  The shadows are intentionally
        # unregistered and live only until model-wide initialization finishes.
        shared_pxy_rng_shadows = {}
        # FourGroupEMAGHPA replaces the complete GHPA block.  Its Conv layout
        # consumes a different number of random values from the paper GHPA.
        # These unregistered GHPA shadows preserve the reference RNG stream so
        # common encoder/decoder/GAB/EGA parameters remain seed-aligned.
        ema_rng_shadows = {}
        # Sequential-concat GAB has a wider pointwise layout than the paper
        # GAB. Its independent-GAB shadows consume the reference RNG stream
        # so every non-GAB tensor remains seed-aligned with Star.
        gab_rng_shadows = {}

        def ghpa(dim_in, dim_out, feature_kernel_sizes=(3, 3, 3),
                 use_x1_dual_resolution_pool=False,
                 use_x1_avg_max_pool=False,
                 enable_x1_spatial_branch=True,
                 x1_spatial_max_pool_stride=None,
                 fusion_bottleneck_max_pool_stride=None,
                 cross_feature_all_groups_dilation_rates=(1, 1, 1, 1),
                 cross_feature_all_groups_x4_avg_pool_stride=None,
                 stage_name=None):
            nonlocal encoder4_rng_shadow
            if use_original_ghpa:
                return Grouped_multi_axis_Hadamard_Product_Attention(
                    dim_in, dim_out
                )
            if use_four_group_mca:
                return FourGroupMCA(dim_in, dim_out, num_heads=2)
            if use_four_group_ema_ghpa:
                if (use_four_group_ema_ghpa_deepest_two_encoder_stages_only
                        and stage_name not in ('encoder5', 'encoder6')):
                    # Retain paper GHPA everywhere except the two deepest
                    # encoder stages. In particular encoder4, directly above
                    # E5/E6, remains the original GHPA block.
                    return Grouped_multi_axis_Hadamard_Product_Attention(
                        dim_in, dim_out
                    )
                if (use_four_group_ema_ghpa_deepest_two_symmetric_stages
                        and stage_name not in (
                            'encoder5', 'encoder6', 'decoder1', 'decoder2'
                        )):
                    # Preserve depth symmetry: E4/D3 stay paper GHPA, while
                    # the paired deep transitions E5/D2 and E6/D1 use EMA.
                    return Grouped_multi_axis_Hadamard_Product_Attention(
                        dim_in, dim_out
                    )
                # Build the reference block on the main RNG stream, exactly
                # as the original-GHPA baseline does.  Build the replacement
                # in a fork so its additional Conv initializers cannot shift
                # the stream seen by every shared downstream module.
                reference_shadow = Grouped_multi_axis_Hadamard_Product_Attention(
                    dim_in, dim_out
                )
                if use_four_group_ema_ghpa_stage_aware_dilation:
                    # For a 256x256 input, these GHPA blocks operate at
                    # H/8 (encoder4), H/16 (encoder5/decoder3), or H/32
                    # (encoder6/decoder1/decoder2). Keep large receptive
                    # fields at H/8/H/16 but cap the H/32 branch at rate 2.
                    stage_dilation_rates = {
                        'encoder4': (1, 2, 5, 7),
                        'encoder5': (1, 2, 5, 7),
                        'decoder3': (1, 2, 5, 7),
                        'encoder6': (1, 1, 2, 2),
                        'decoder1': (1, 1, 2, 2),
                        'decoder2': (1, 1, 2, 2),
                    }
                    if stage_name not in stage_dilation_rates:
                        raise ValueError(
                            'stage-aware EMA dilation requires a known '
                            f'GHPA stage, got {stage_name!r}'
                        )
                    local_dilation_rates = stage_dilation_rates[stage_name]
                else:
                    local_dilation_rates = None
                if use_four_group_ema_ghpa_pre_dilated_stage_aware:
                    # Keep the broad 1/2/5/7 pre-EMA context wherever it
                    # fits, but cap the three H/32 blocks at 1/1/2/2.
                    pre_ema_stage_dilation_rates = {
                        'encoder4': (1, 2, 5, 7),
                        'encoder5': (1, 2, 5, 7),
                        'decoder3': (1, 2, 5, 7),
                        'encoder6': (1, 1, 2, 2),
                        'decoder1': (1, 1, 2, 2),
                        'decoder2': (1, 1, 2, 2),
                    }
                    if stage_name not in pre_ema_stage_dilation_rates:
                        raise ValueError(
                            'stage-aware pre-EMA dilation requires a known '
                            f'GHPA stage, got {stage_name!r}'
                        )
                    pre_ema_dilation_rates = (
                        pre_ema_stage_dilation_rates[stage_name]
                    )
                else:
                    pre_ema_dilation_rates = None
                if use_four_group_ema_ghpa_serial_post_fusion_stage_aware:
                    # The serial mixer aggregates coarse-to-fine. Large
                    # dilations fit at H/8, shrink at H/16, and are capped at
                    # H/32 to avoid dilation-7 sampling mostly padding on an
                    # 8x8 map for 256x256 inputs.
                    serial_post_fusion_stage_dilation_rates = {
                        'encoder4': (7, 5, 2, 1),
                        'encoder5': (5, 3, 2, 1),
                        'decoder3': (5, 3, 2, 1),
                        'encoder6': (2, 2, 1, 1),
                        'decoder1': (2, 2, 1, 1),
                        'decoder2': (2, 2, 1, 1),
                    }
                    if stage_name not in serial_post_fusion_stage_dilation_rates:
                        raise ValueError(
                            'serial post-fusion mixer requires a known '
                            f'GHPA stage, got {stage_name!r}'
                        )
                    serial_post_fusion_dilation_rates = (
                        serial_post_fusion_stage_dilation_rates[stage_name]
                    )
                else:
                    serial_post_fusion_dilation_rates = None
                with torch.random.fork_rng(devices=[]):
                    # decoder1 is the sole GHPA stage with 64 input channels;
                    # it alone can use the eight-group ablation.
                    use_eight_groups_here = (
                        use_eight_group_ema_ghpa
                        or (
                            use_eight_group_ema_ghpa_highest_channel_stage
                            and stage_name == 'decoder1'
                        )
                    )
                    # The low-width ablation widens each EMA group where the
                    # GHPA input has only 24 or 32 channels: encoder4 (24),
                    # encoder5 (32), and decoder3 (32). The C=48/C=64
                    # blocks keep the baseline four groups.
                    use_two_groups_here = (
                        use_two_group_ema_ghpa_low_channel_stages
                        and stage_name in ('encoder4', 'encoder5', 'decoder3')
                    )
                    # Apply the overlapping-pair mixer only where features
                    # are most semantic and spatial maps are smallest.  All
                    # remaining GHPA replacements retain ordinary Star
                    # four-group residual EMA and its original ldw fusion.
                    pairwise_deepest_encoder_stages = (
                        ('encoder4', 'encoder5', 'encoder6')
                        if use_four_group_ema_ghpa_pairwise_group_projection_deepest_three_encoder_stages
                        else ('encoder5', 'encoder6')
                        if use_four_group_ema_ghpa_pairwise_group_projection_deepest_two_encoder_stages
                        else ()
                    )
                    use_pairwise_deepest_here = (
                        stage_name in pairwise_deepest_encoder_stages
                    )
                    use_pairwise_projection_here = (
                        use_four_group_ema_ghpa_pairwise_group_projection
                        or use_pairwise_deepest_here
                    )
                    replacement = FourGroupEMAGHPA(
                        dim_in, dim_out,
                        residual_gates=use_four_group_ema_ghpa_residual_gates,
                        residual_spatial_addition=(
                            use_four_group_ema_ghpa_residual_spatial_addition
                        ),
                        group_scalar_residual_alpha=(
                            use_four_group_ema_ghpa_group_scalar_residual_alpha
                        ),
                        spatial_residual_alpha=(
                            use_four_group_ema_ghpa_spatial_residual_alpha
                        ),
                        shared_spatial_residual_alpha=(
                            use_four_group_ema_ghpa_shared_spatial_residual_alpha
                        ),
                        residual_value_projection=(
                            use_four_group_ema_ghpa_residual_value_projection
                        ),
                        masked_value_pw_gelu_dw=(
                            use_four_group_ema_ghpa_masked_value_pw_gelu_dw
                        ),
                        dynamic_channel_residual_amplitude=(
                            use_four_group_ema_ghpa_dynamic_channel_residual_amplitude
                        ),
                        pre_ema_group_projection=(
                            use_four_group_ema_ghpa_pre_group_projection
                        ),
                        pre_ema_group_pw_gelu_dw_projection=(
                            use_four_group_ema_ghpa_pre_group_pw_gelu_dw_projection
                        ),
                        shared_p_prior_interaction_channel_mask=(
                            use_four_group_ema_ghpa_shared_p_prior_interaction_channel_mask
                        ),
                        pairwise_group_projection=(
                            use_pairwise_projection_here
                        ),
                        pairwise_group_projection_without_norm=(
                            use_four_group_ema_ghpa_pairwise_group_projection_without_norm
                        ),
                        pairwise_group_projection_preserve_channels=(
                            use_four_group_ema_ghpa_pairwise_group_projection_preserve_channels
                            or use_pairwise_deepest_here
                        ),
                        pairwise_group_projection_post_ema_reduce=(
                            use_pairwise_deepest_here
                        ),
                        centered_residual_gates=(
                            use_four_group_ema_ghpa_centered_residual_gates
                        ),
                        local_depthwise_first=(
                            use_four_group_ema_ghpa_local_depthwise_first
                        ),
                        local_dense_conv3x3=(
                            use_four_group_ema_ghpa_local_dense_conv3x3
                        ),
                        num_groups=(
                            8 if use_eight_groups_here
                            else 2 if use_two_groups_here else 4
                        ),
                        pre_ema_dilated_1257=(
                            use_four_group_ema_ghpa_pre_dilated_1257
                        ),
                        pre_ema_dilation_rates=pre_ema_dilation_rates,
                        post_fusion_dilation_rates=(
                            (1, 2, 5, 7)
                            if use_four_group_ema_ghpa_post_fusion_dilated_1257
                            else None
                        ),
                        post_fusion_dw_gelu_pw=(
                            use_four_group_ema_ghpa_post_fusion_dilated_1257_dw_gelu_pw
                        ),
                        serial_post_fusion_dilation_rates=(
                            serial_post_fusion_dilation_rates
                        ),
                        pw_gelu_dw_gelu_pw_fusion=(
                            use_four_group_ema_ghpa_pw_gelu_dw_gelu_pw_fusion
                        ),
                        pw_gelu_dw_fusion=(
                            use_four_group_ema_ghpa_pw_gelu_dw_fusion
                        ),
                        selective_ldw_fusion=(
                            use_four_group_ema_ghpa_selective_ldw_fusion
                        ),
                        two_group_pooled_residual_post_fusion=(
                            use_four_group_ema_ghpa_two_group_pooled_residual_post_fusion
                        ),
                        post_fusion_pooled_residual_gate=(
                            use_four_group_ema_ghpa_post_fusion_pooled_residual_gate
                        ),
                        post_fusion_pooled_residual_dw_only=(
                            use_four_group_ema_ghpa_post_fusion_pooled_residual_dw_only
                        ),
                        shuffle_2413=(
                            use_four_group_ema_ghpa_shuffle_2413
                        ),
                        shuffle_1234_interleaved_halves=(
                            use_four_group_ema_ghpa_shuffle_1234_interleaved_halves
                        ),
                        ema_local_shuffle_dense_fusion=(
                            use_four_group_ema_ghpa_ema_local_shuffle_dense_fusion
                        ),
                        ema_local_shuffle_group_output_fusion=(
                            use_four_group_ema_ghpa_ema_local_shuffle_group_output_fusion
                        ),
                        ema_local_pw_gelu_dw_pw_dense_fusion=(
                            use_four_group_ema_ghpa_ema_local_pw_gelu_dw_pw_dense_fusion
                        ),
                        ema_local_pw_gelu_dilated_dw_1257_pw_dense_fusion=(
                            use_four_group_ema_ghpa_ema_local_pw_gelu_dilated_dw_1257_pw_dense_fusion
                        ),
                        ema_local_pw_gelu_dw_pw_dense_gelu_dw_fusion=(
                            use_four_group_ema_ghpa_ema_local_pw_gelu_dw_pw_dense_gelu_dw_fusion
                        ),
                        post_residual_group_pw=(
                            use_four_group_ema_ghpa_post_residual_group_pw
                        ),
                        pooled_preview_residual_gain=(
                            use_four_group_ema_ghpa_pooled_preview_residual_gain
                        ),
                        local_dilation_rates=local_dilation_rates,
                        # Star's EMA local projector normally uses a 3x3
                        # depthwise convolution. This ablation enlarges only
                        # that spatial kernel; coordinate gates and output
                        # fusion remain unchanged.
                        local_kernel_size=(
                            5 if use_four_group_ema_ghpa_local_kernel5 else 3
                        ),
                        original_x4_local_branch=(
                            use_four_group_ema_ghpa_original_x4_local_branch
                        ),
                        residual_pxy_last_group=(
                            use_four_group_ema_ghpa_residual_pxy_last_group
                        ),
                        direct_pxy_last_group=(
                            use_four_group_ema_ghpa_direct_pxy_last_group
                        ),
                        residual_shared_pxy_last_two_groups=(
                            use_four_group_ema_ghpa_residual_shared_pxy_last_two_groups
                        ),
                        direct_shared_pxy_last_two_groups=(
                            use_four_group_ema_ghpa_direct_shared_pxy_last_two_groups
                        ),
                        direct_shared_pxy_last_two_groups_shared_projector=(
                            use_four_group_ema_ghpa_direct_shared_pxy_last_two_groups_shared_projector
                        ),
                        direct_shared_pxy_last_three_groups=(
                            use_four_group_ema_ghpa_direct_shared_pxy_last_three_groups
                        ),
                        pooled_residual_last_group=(
                            use_four_group_ema_ghpa_pooled_residual_last_group
                        ),
                        pooled_residual_last_group_sigmoid=(
                            use_four_group_ema_ghpa_pooled_residual_last_group_sigmoid
                        ),
                        x4_local_dualpool_residual=(
                            use_four_group_ema_ghpa_x4_local_dualpool_residual
                        ),
                        x4_local_dualpool_downsample_residual=(
                            use_four_group_ema_ghpa_x4_local_dualpool_downsample_residual
                        ),
                        x4_multidilated_concat_branch=(
                            use_four_group_ema_ghpa_x4_multidilated_concat_branch
                        ),
                        pooled_residual_parallel_last_group=(
                            use_four_group_ema_ghpa_pooled_residual_parallel_last_group
                        ),
                        paired_ema_pxy_fusion=(
                            use_four_group_ema_ghpa_paired_ema_pxy_fusion
                        ),
                    )
                    if use_four_group_ema_ghpa_post_fusion_tridilated_dualpool_raw_residual:
                        replacement = StarPostFusionTriDilatedDualPoolRawResidualGHPA(
                            replacement, dim_out
                        )
                ema_block = (
                    replacement.star
                    if use_four_group_ema_ghpa_post_fusion_tridilated_dualpool_raw_residual
                    else replacement
                )
                ema_rng_shadows[id(ema_block)] = reference_shadow
                return replacement
            if input_adaptive_multi_axis_ghpa:
                return InputAdaptiveMultiAxisGHPA(
                    dim_in, dim_out,
                    residual_gates=input_adaptive_multi_axis_residual_gates,
                    x1_cross_share=input_adaptive_multi_axis_x1_cross_share,
                    x23_descriptor_cross_share=(
                        input_adaptive_multi_axis_x23_descriptor_cross_share
                    ),
                )
            if (cross_feature_fusion_dual_pool_downsample_mask
                    or cross_feature_fusion_dual_pool_downsample_mask_sigmoid):
                return DualPoolDownsampleMaskGHPA(
                    dim_in, dim_out,
                    sigmoid_mask=cross_feature_fusion_dual_pool_downsample_mask_sigmoid,
                    learned_branch_norm=(
                        cross_feature_fusion_dual_pool_learned_branch_norm
                    ),
                )
            if cross_feature_fusion_cross_share_avgpool_gate_channelwise_alpha:
                return CrossShareAvgPoolGateGHPA(dim_in, dim_out)
            if (
                    cross_feature_fusion_tridilated_dual_pool_cross_share_pointwise_first_encoder4_only
                    and stage_name == 'encoder4'
            ):
                # Advance the outer RNG exactly as a reference E4
                # TriDilatedDualPoolSigmoidGateGHPA would.  Construct the
                # additional cross-share path in a fork so it affects no
                # later shared module's initialization.
                encoder4_rng_shadow = TriDilatedDualPoolSigmoidGateGHPA(
                    dim_in, dim_out,
                )
                with torch.random.fork_rng(devices=[]):
                    return CrossShareTriDilatedDualPoolGHPA(
                        dim_in, dim_out, feature_pointwise_first=True,
                    )
            if cross_feature_fusion_tridilated_dual_pool_sigmoid_first_cross_share_pointwise_first:
                return TriDilatedFirstCrossSharePointwiseFirstGHPA(
                    dim_in, dim_out,
                )
            if cross_feature_fusion_tridilated_dual_pool_z4_router:
                return CrossShareTriDilatedDualPoolGHPA(
                    dim_in, dim_out,
                    feature_pointwise_first=(
                        cross_feature_fusion_tridilated_dual_pool_z4_router_cross_share_pointwise_first
                    ),
                    z4_dilation_router=True,
                )
            if cross_feature_fusion_tridilated_dual_pool_cross_share_pointwise_first:
                return CrossShareTriDilatedDualPoolGHPA(
                    dim_in, dim_out,
                    feature_pointwise_first=True,
                )
            if cross_feature_fusion_tridilated_dual_pool_sigmoid_gate:
                return TriDilatedDualPoolSigmoidGateGHPA(
                    dim_in, dim_out,
                    z4_dilation_router=(
                        cross_feature_fusion_tridilated_dual_pool_z4_router
                    ),
                )
            if (shared_pxy_three_branch_prior
                    or independent_pxy_three_branch_prior
                    or shared_pxy_residual_sigmoid_prior
                    or shared_pxy_x12_adaptive_x3_residual_sigmoid_prior):
                # Build the reference block on the main RNG stream, exactly
                # as the ordinary ega_v4_channelwise_alpha baseline does.
                # Build the new branches in a fork, so their constructor
                # cannot shift the RNG state seen by later baseline modules.
                reference_shadow = SharedPDirectionalGHPA(
                    dim_in, dim_out,
                    feature_kernel_sizes=feature_kernel_sizes,
                    feature_channel_mixing=feature_channel_mixing,
                    feature_pointwise_first=feature_pointwise_first,
                    prior_channel_mixing=prior_channel_mixing,
                    gated_spatial_modulation=gated_spatial_modulation,
                    share_feature_projectors=share_feature_projectors,
                    use_spatial_prior=use_spatial_prior,
                    cross_axis_modulation=cross_axis_modulation,
                    cross_feature_gate=cross_feature_gate,
                    share_cross_feature_projector=(
                        share_cross_feature_projector
                    ),
                    cross_feature_residual_scaling=(
                        cross_feature_residual_scaling
                    ),
                    cross_feature_residual_fusion=(
                        cross_feature_residual_fusion
                    ),
                )
                with torch.random.fork_rng(devices=[]):
                    if shared_pxy_x12_adaptive_x3_residual_sigmoid_prior:
                        replacement_class = SharedPX12AdaptiveX3ResidualSigmoidGHPA
                    elif shared_pxy_residual_sigmoid_prior:
                        replacement_class = SharedPResidualSigmoidGHPA
                    elif independent_pxy_three_branch_prior:
                        replacement_class = IndependentPXYThreeBranchGHPA
                    else:
                        replacement_class = SharedPXYThreeBranchGHPA
                    replacement = replacement_class(dim_in, dim_out)
                shared_pxy_rng_shadows[id(replacement)] = reference_shadow
                return replacement
            if hwd_x123_independent_prior:
                return HWDX123IndependentGHPA(dim_in, dim_out)
            if cross_feature_x123_spatial_only:
                return X123SpatialPoolOnlyGHPA(dim_in, dim_out)
            if cross_feature_x123_spatial_feature_only:
                return X123SpatialPoolFeatureOnlyGHPA(dim_in, dim_out)
            return SharedPDirectionalGHPA(
                dim_in, dim_out,
                feature_kernel_sizes=feature_kernel_sizes,
                feature_channel_mixing=feature_channel_mixing,
                feature_pointwise_first=feature_pointwise_first,
                prior_channel_mixing=prior_channel_mixing,
                gated_spatial_modulation=gated_spatial_modulation,
                share_feature_projectors=share_feature_projectors,
                use_spatial_prior=use_spatial_prior,
                cross_axis_modulation=cross_axis_modulation,
                cross_feature_gate=cross_feature_gate,
                share_cross_feature_projector=share_cross_feature_projector,
                cross_feature_residual_scaling=cross_feature_residual_scaling,
                cross_feature_residual_fusion=cross_feature_residual_fusion,
                cross_feature_gate_all_groups=cross_feature_gate_all_groups,
                cross_feature_all_groups_dilated_local=(
                    cross_feature_all_groups_dilated_local
                ),
                cross_feature_all_groups_dilation_rates=(
                    cross_feature_all_groups_dilation_rates
                ),
                cross_feature_all_groups_x4_avg_pool=(
                    cross_feature_all_groups_x4_avg_pool
                ),
                cross_feature_all_groups_x4_avg_pool_stride=(
                    cross_feature_all_groups_x4_avg_pool_stride
                    if cross_feature_all_groups_x4_avg_pool else None
                ),
                cross_feature_x234_local_projectors=(
                    cross_feature_x234_local_projectors
                ),
                cross_feature_postmix=cross_feature_postmix,
                cross_feature_local_postmix=cross_feature_local_postmix,
                cross_feature_qkv_attention=cross_feature_qkv_attention,
                cross_feature_hybrid_avgpool_prior=(
                    cross_feature_hybrid_avgpool_prior
                ),
                cross_feature_hybrid_avgpool_stride=x1_spatial_max_pool_stride,
                cross_feature_x1_spatial_pool=(
                    cross_feature_x1_spatial_pool
                    and enable_x1_spatial_branch
                ),
                cross_feature_x1_spatial_max_pool=(
                    cross_feature_x1_spatial_max_pool
                    and enable_x1_spatial_branch
                ),
                cross_feature_x1_spatial_max_pool_kernel=(
                    x1_spatial_max_pool_stride
                    if (cross_feature_x1_spatial_pool
                        and enable_x1_spatial_branch)
                    else None
                ),
                cross_feature_x1_spatial_fixed_pool_mode=(
                    self.x1_spatial_fixed_pool_mode
                ),
                cross_feature_x1_spatial_low_rank_projection=(
                    cross_feature_x1_spatial_low_rank_projection
                ),
                cross_feature_x1_half_resolution_pool_fusion=(
                    cross_feature_x1_half_resolution_pool_fusion
                ),
                cross_feature_x1_half_resolution_pool_projected_fusion=(
                    cross_feature_x1_half_resolution_pool_projected_fusion
                ),
                cross_feature_x1_fixed8_pool_projected_fusion=(
                    cross_feature_x1_fixed8_pool_projected_fusion
                ),
                cross_feature_group_weighted_max_pool_fusion=(
                    cross_feature_group_weighted_max_pool_fusion
                ),
                cross_feature_fusion_bottleneck_max_pool=(
                    cross_feature_fusion_bottleneck_max_pool
                ),
                cross_feature_fusion_bottleneck_max_pool_kernel=(
                    fusion_bottleneck_max_pool_stride
                    if cross_feature_fusion_bottleneck_max_pool else None
                ),
                cross_feature_x1_dual_resolution_spatial_pool=(
                    cross_feature_x1_dual_resolution_spatial_pool
                    and use_x1_dual_resolution_pool
                ),
                cross_feature_x1_avg_max_spatial_pool=(
                    cross_feature_x1_avg_max_spatial_pool
                    and use_x1_avg_max_pool
                ),
                cross_feature_x1_fixed_avg_max_pool_fusion=(
                    cross_feature_x1_fixed_avg_max_pool_fusion
                    and enable_x1_spatial_branch
                ),
                cross_feature_x1_spatial_pool_local_fusion=(
                    cross_feature_x1_spatial_pool_local_fusion
                ),
                cross_feature_x1_spatial_pool_axial_local_fusion=(
                    cross_feature_x1_spatial_pool_axial_local_fusion
                ),
                cross_feature_x1_spatial_pool_axial_weighted_sum=(
                    cross_feature_x1_spatial_pool_axial_weighted_sum
                ),
                cross_feature_x1_spatial_pool_adaptive_fusion=(
                    cross_feature_x1_spatial_pool_adaptive_fusion
                ),
                cross_feature_x1_spatial_pool_sobel_fusion=(
                    cross_feature_x1_spatial_pool_sobel_fusion
                ),
                cross_feature_x2_sobel_residual=(
                    cross_feature_x2_sobel_residual and enable_x1_spatial_branch
                ),
                cross_feature_x123_spatial_pool=cross_feature_x123_spatial_pool,
                cross_feature_x123_spatial_max_pool_kernel=(
                    x1_spatial_max_pool_stride
                    if cross_feature_x123_spatial_pool else None
                ),
                cross_feature_x123_spatial_alpha=(
                    cross_feature_x123_spatial_alpha
                ),
                cross_feature_x4_spatial_pool=cross_feature_x4_spatial_pool,
                cross_feature_x1_spatial_pool_sigmoid=(
                    cross_feature_x1_spatial_pool_sigmoid
                ),
                cross_feature_x1_spatial_pool_alpha=(
                    cross_feature_x1_spatial_pool_alpha
                ),
                cross_feature_x1_spatial_pool_learnable_scale=(
                    cross_feature_x1_spatial_pool_learnable_scale
                ),
                pooled_cross_axis_gate=pooled_cross_axis_gate,
                pooled_cross_axis_spatial_residual=(
                    pooled_cross_axis_spatial_residual
                ),
                cross_feature_gate_sigmoid=cross_feature_gate_sigmoid,
                cross_feature_gate_kernel=cross_feature_gate_kernel,
            )
        
        self.encoder1 = nn.Sequential(
            nn.Conv2d(input_channels, c_list[0], 3, stride=1, padding=1),
        )
        self.encoder2 =nn.Sequential(
            nn.Conv2d(c_list[0], c_list[1], 3, stride=1, padding=1),
        ) 
        self.encoder3 = nn.Sequential(
            nn.Conv2d(c_list[1], c_list[2], 3, stride=1, padding=1),
        )
        self.encoder4 = nn.Sequential(
            # The first GHPA receives a 32x32 feature map for 256x256 input.
            # Its directional feature kernels are selected by the ablation.
            ghpa(
                c_list[2], c_list[3], encoder4_feature_kernel_sizes,
                use_x1_dual_resolution_pool=True,
                use_x1_avg_max_pool=True,
                cross_feature_all_groups_dilation_rates=(
                    self.cross_feature_all_groups_dilation_rate_schedule[0]
                ),
                cross_feature_all_groups_x4_avg_pool_stride=(
                    self.cross_feature_all_groups_x4_avg_pool_strides[0]
                ),
                x1_spatial_max_pool_stride=(
                    None if self.x1_spatial_max_pool_strides is None
                    else self.x1_spatial_max_pool_strides[0]
                ),
                fusion_bottleneck_max_pool_stride=(
                    None if self.fusion_bottleneck_max_pool_strides is None
                    else self.fusion_bottleneck_max_pool_strides[0]
                ),
                stage_name='encoder4',
            ),
        )
        self.encoder5 = nn.Sequential(
            ghpa(
                c_list[3], c_list[4], other_ghpa_feature_kernel_sizes,
                use_x1_dual_resolution_pool=True,
                use_x1_avg_max_pool=True,
                cross_feature_all_groups_dilation_rates=(
                    self.cross_feature_all_groups_dilation_rate_schedule[1]
                ),
                cross_feature_all_groups_x4_avg_pool_stride=(
                    self.cross_feature_all_groups_x4_avg_pool_strides[1]
                ),
                x1_spatial_max_pool_stride=(
                    None if self.x1_spatial_max_pool_strides is None
                    else self.x1_spatial_max_pool_strides[1]
                ),
                fusion_bottleneck_max_pool_stride=(
                    None if self.fusion_bottleneck_max_pool_strides is None
                    else self.fusion_bottleneck_max_pool_strides[1]
                ),
                stage_name='encoder5',
            ),
        )
        self.encoder6 = nn.Sequential(
            ghpa(
                c_list[4], c_list[5], other_ghpa_feature_kernel_sizes,
                cross_feature_all_groups_dilation_rates=(
                    self.cross_feature_all_groups_dilation_rate_schedule[2]
                ),
                cross_feature_all_groups_x4_avg_pool_stride=(
                    self.cross_feature_all_groups_x4_avg_pool_strides[2]
                ),
                x1_spatial_max_pool_stride=(
                    None if self.x1_spatial_max_pool_strides is None
                    else self.x1_spatial_max_pool_strides[2]
                ),
                fusion_bottleneck_max_pool_stride=(
                    None if self.fusion_bottleneck_max_pool_strides is None
                    else self.fusion_bottleneck_max_pool_strides[2]
                ),
                stage_name='encoder6',
            ),
        )
        if self.use_mca_bridge:
            # t3 is the H/8 shallow anchor.  The three deeper encoder maps
            # (t4/t5/t6) become MCA's multi-scale input, as in MCANet.
            self.mca_bridge = MCABridge(
                c_list[2], (c_list[3], c_list[4], c_list[5]), num_heads=8
            )
            print('MCANet-style multi-scale bridge was used')
        if self.encoder_dilated_mixer_rates is None:
            self.encoder4_dilated_mixer = nn.Identity()
            self.encoder5_dilated_mixer = nn.Identity()
            self.encoder6_dilated_mixer = nn.Identity()
        else:
            self.encoder4_dilated_mixer = TwoBranchDilatedResidualMixer(
                c_list[3], self.encoder_dilated_mixer_rates[0]
            )
            self.encoder5_dilated_mixer = TwoBranchDilatedResidualMixer(
                c_list[4], self.encoder_dilated_mixer_rates[1]
            )
            self.encoder6_dilated_mixer = TwoBranchDilatedResidualMixer(
                c_list[5], self.encoder_dilated_mixer_rates[2]
            )

        def make_gabs():
            gabs = []
            for index in range(5):
                kwargs = {
                    'd_list': self.gab_dilation_lists[index],
                    'pooled_pyramid': (
                        (index + 1) in self.gab_pooled_pyramid_stages
                    ),
                }
                if self.gab_mode == 'sequential_concat':
                    # Construct the paper GAB on the parent RNG stream,
                    # exactly as an independent baseline does. Construct the
                    # changed GAB in a fork so its extra Conv initializers do
                    # not perturb the common model construction stream.
                    reference_shadow = group_aggregation_bridge(
                        c_list[index + 1], c_list[index],
                        gab_mode='independent', **kwargs,
                    )
                    with torch.random.fork_rng(devices=[]):
                        gab = group_aggregation_bridge(
                            c_list[index + 1], c_list[index],
                            gab_mode='sequential_concat', **kwargs,
                        )
                    gab_rng_shadows[id(gab)] = reference_shadow
                else:
                    gab = group_aggregation_bridge(
                        c_list[index + 1], c_list[index],
                        gab_mode=self.gab_mode, **kwargs,
                    )
                gabs.append(gab)
            return gabs

        def make_simple_xh_xl_fusions():
            fusions = []
            for index in range(5):
                # Consume the ordinary GAB initializer sequence on the main
                # RNG stream while initializing this different-shaped module
                # in a fork. Later shared tensors remain seed-aligned.
                reference_shadow = group_aggregation_bridge(
                    c_list[index + 1], c_list[index],
                    d_list=self.gab_dilation_lists[index],
                    pooled_pyramid=(
                        (index + 1) in self.gab_pooled_pyramid_stages
                    ),
                    gab_mode='independent',
                )
                with torch.random.fork_rng(devices=[]):
                    fusion = SimpleXhXlFusion(
                        c_list[index + 1], c_list[index]
                    )
                gab_rng_shadows[id(fusion)] = reference_shadow
                fusions.append(fusion)
            return fusions

        def make_decoder_context_gabs():
            # GAB1..GAB4 receive the next deeper decoder output. The deepest
            # bridge has no preceding decoder stage, so GAB5 uses out5.
            decoder_dims = (
                c_list[1], c_list[2], c_list[3], c_list[4], c_list[4]
            )
            gabs = []
            for index, decoder_dim in enumerate(decoder_dims):
                kwargs = {
                    'd_list': self.gab_dilation_lists[index],
                    'pooled_pyramid': (
                        (index + 1) in self.gab_pooled_pyramid_stages
                    ),
                }
                # Keep common parameter initialization aligned with the
                # ordinary independent-GAB reference.
                reference_shadow = group_aggregation_bridge(
                    c_list[index + 1], c_list[index],
                    gab_mode='independent', **kwargs,
                )
                with torch.random.fork_rng(devices=[]):
                    gab = DecoderContextGroupAggregationBridge(
                        c_list[index + 1], c_list[index], decoder_dim,
                        **kwargs,
                    )
                gab_rng_shadows[id(gab)] = reference_shadow
                gabs.append(gab)
            return gabs

        if bridge and self.use_simple_xh_xl_fusion:
            self.GAB1, self.GAB2, self.GAB3, self.GAB4, self.GAB5 = (
                make_simple_xh_xl_fusions()
            )
            print('mask-free simple Xh/Xl decoder fusion was used')
        elif bridge and self.use_decoder_context_gab:
            self.GAB1, self.GAB2, self.GAB3, self.GAB4, self.GAB5 = (
                make_decoder_context_gabs()
            )
            print('decoder-context group aggregation bridge was used')
        elif bridge and self.use_ega_bridge_all_stages:
            # Preserve the ordinary GAB initialization schedule for the
            # shared STAR encoder/decoder while retaining none of its
            # parameters.  EGA replaces every bridge at run time.
            self._gab_rng_shadow = nn.ModuleList(make_gabs())
            print('GAB1--GAB5 were replaced by all-stage EGA bridges')
        elif (bridge and not self.use_ega_decoder_multidilation_fusion
                and not self.use_ega_split_replacement):
            self.GAB1, self.GAB2, self.GAB3, self.GAB4, self.GAB5 = make_gabs()
            print('group_aggregation_bridge was used')
        elif bridge and self.use_ega_split_replacement:
            # Retain the deepest GAB5 exactly as in the baseline. The first
            # four shadow GABs reproduce the baseline initialization schedule
            # during ``self.apply`` and are removed before use/checkpointing.
            gab_modules = make_gabs()
            self._gab_rng_shadow = nn.ModuleList(gab_modules[:4])
            self.GAB5 = gab_modules[4]
            print('GAB5 was retained; GAB1-GAB4 were replaced by EGA')
        if gt_ds:
            self.gt_conv1 = nn.Sequential(nn.Conv2d(c_list[4], 1, 1))
            self.gt_conv2 = nn.Sequential(nn.Conv2d(c_list[3], 1, 1))
            self.gt_conv3 = nn.Sequential(nn.Conv2d(c_list[2], 1, 1))
            self.gt_conv4 = nn.Sequential(nn.Conv2d(c_list[1], 1, 1))
            self.gt_conv5 = nn.Sequential(nn.Conv2d(c_list[0], 1, 1))
            print('gt deep supervision was used')
        
        self.decoder1 = nn.Sequential(
            ghpa(
                c_list[5], c_list[4], other_ghpa_feature_kernel_sizes,
                enable_x1_spatial_branch=(
                    not self.use_ega_decoder_multidilation_fusion
                ),
                cross_feature_all_groups_dilation_rates=(
                    self.cross_feature_all_groups_dilation_rate_schedule[2]
                ),
                cross_feature_all_groups_x4_avg_pool_stride=(
                    self.cross_feature_all_groups_x4_avg_pool_strides[2]
                ),
                x1_spatial_max_pool_stride=(
                    None if self.x1_spatial_max_pool_strides is None
                    else self.x1_spatial_max_pool_strides[2]
                ),
                fusion_bottleneck_max_pool_stride=(
                    None if self.fusion_bottleneck_max_pool_strides is None
                    else self.fusion_bottleneck_max_pool_strides[2]
                ),
                stage_name='decoder1',
            ),
        )
        self.decoder2 = nn.Sequential(
            # Upsampling to H/16 occurs after this GHPA, so it still sees H/32.
            ghpa(
                c_list[4], c_list[3], other_ghpa_feature_kernel_sizes,
                enable_x1_spatial_branch=(
                    not self.use_ega_decoder_multidilation_fusion
                ),
                cross_feature_all_groups_dilation_rates=(
                    self.cross_feature_all_groups_dilation_rate_schedule[2]
                ),
                cross_feature_all_groups_x4_avg_pool_stride=(
                    self.cross_feature_all_groups_x4_avg_pool_strides[2]
                ),
                x1_spatial_max_pool_stride=(
                    None if self.x1_spatial_max_pool_strides is None
                    else self.x1_spatial_max_pool_strides[2]
                ),
                fusion_bottleneck_max_pool_stride=(
                    None if self.fusion_bottleneck_max_pool_strides is None
                    else self.fusion_bottleneck_max_pool_strides[2]
                ),
                stage_name='decoder2',
            ),
        )
        self.decoder3 = nn.Sequential(
            # Upsampling to H/8 occurs after this GHPA, so it sees H/16.
            ghpa(
                c_list[3], c_list[2], other_ghpa_feature_kernel_sizes,
                use_x1_dual_resolution_pool=True,
                use_x1_avg_max_pool=True,
                enable_x1_spatial_branch=(
                    not self.use_ega_decoder_multidilation_fusion
                ),
                cross_feature_all_groups_dilation_rates=(
                    self.cross_feature_all_groups_dilation_rate_schedule[1]
                ),
                cross_feature_all_groups_x4_avg_pool_stride=(
                    self.cross_feature_all_groups_x4_avg_pool_strides[1]
                ),
                x1_spatial_max_pool_stride=(
                    None if self.x1_spatial_max_pool_strides is None
                    else self.x1_spatial_max_pool_strides[1]
                ),
                fusion_bottleneck_max_pool_stride=(
                    None if self.fusion_bottleneck_max_pool_strides is None
                    else self.fusion_bottleneck_max_pool_strides[1]
                ),
                stage_name='decoder3',
            ),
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

        if encoder4_rng_shadow is None:
            if cross_feature_fusion_tridilated_dual_pool_sigmoid_first_cross_share_pointwise_first:
                self._initialize_weights_with_tridilated_first_rng_shadows()
            elif (shared_pxy_three_branch_prior
                    or independent_pxy_three_branch_prior
                    or shared_pxy_residual_sigmoid_prior
                    or shared_pxy_x12_adaptive_x3_residual_sigmoid_prior):
                self._initialize_weights_with_shared_pxy_rng_shadows(
                    shared_pxy_rng_shadows
                )
            elif use_four_group_ema_ghpa:
                self._initialize_weights_with_ema_rng_shadows(
                    ema_rng_shadows, gab_rng_shadows
                )
            else:
                self.apply(self._init_weights)
        else:
            # Initialize the added E4 path without affecting the outer RNG,
            # then initialize all shared modules while substituting the
            # reference E4 shadow for the actual E4 module.
            with torch.random.fork_rng(devices=[]):
                self.encoder4.apply(self._init_weights)
            self._initialize_weights_with_encoder4_rng_shadow(
                encoder4_rng_shadow
            )
        for module in self.modules():
            if isinstance(module, SharedPDirectionalGHPA):
                module.reset_cross_feature_postmix()
                module.reset_x1_spatial_adaptive_fusion_gate()
            elif isinstance(module, TriDilatedDualPoolSigmoidGateGHPA):
                module.reset_z4_dilation_router()
        if hasattr(self, '_gab_rng_shadow'):
            del self._gab_rng_shadow
        # Reference modules are no longer needed after their values have been
        # copied into the retained shared branches.
        shared_pxy_rng_shadows.clear()
        ema_rng_shadows.clear()
        gab_rng_shadows.clear()
        # EGA is initialized after the base network.  Forking the RNG keeps
        # every shared parameter and subsequent DataLoader shuffle identical
        # to a baseline run with the same seed.
        if self.use_ega_v2:
            # EGA v2 refines exactly the shallow E2 and E1 skips, preserving
            # both GAB modules and their deep-supervision logits.
            with torch.random.fork_rng(devices=[]):
                self.ega_lite1 = EGALite(c_list[0])
                self.ega_lite2 = EGALite(c_list[1])
            # Levels 1 and 2 match E1 (H/2) and E2 (H/4); level 3 is the
            # final low-pass level needed to construct the second band.
            self.ega_pyramid_level = 3
            print('EGA v2 was used')
        elif self.use_ega_bridge_all_stages:
            # EGA is a bridge at every skip: E5 receives d5/p5, then E4
            # through E1 receive their corresponding same-scale decoder
            # predictions.  There is no channel-wise residual alpha here.
            with torch.random.fork_rng(devices=[]):
                self.ega_bridge1 = EdgeGuidedAttentionBridge(c_list[0])
                self.ega_bridge2 = EdgeGuidedAttentionBridge(c_list[1])
                self.ega_bridge3 = EdgeGuidedAttentionBridge(c_list[2])
                self.ega_bridge4 = EdgeGuidedAttentionBridge(c_list[3])
                self.ega_bridge5 = EdgeGuidedAttentionBridge(c_list[4])
            print('All-stage EGA bridges were used in place of GAB1--GAB5')
        elif self.use_ega_v4:
            with torch.random.fork_rng(devices=[]):
                if self.use_ega_v4_full_decoder_cue_encoder_width_mask:
                    self.ega_lite1 = EGAEncoderWidthDecoderCueAgreement(
                        c_list[0],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                    self.ega_lite2 = EGAEncoderWidthDecoderCueAgreement(
                        c_list[1],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                elif self.use_ega_v4_full_decoder_cue_mask:
                    self.ega_lite1 = EGAFullDecoderCueAgreement(
                        c_list[0],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                    self.ega_lite2 = EGAFullDecoderCueAgreement(
                        c_list[1],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                elif self.use_ega_v4_full_width_mask:
                    self.ega_lite1 = EGAFullWidthMaskAgreement(
                        c_list[0],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                    self.ega_lite2 = EGAFullWidthMaskAgreement(
                        c_list[1],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                elif self.use_ega_v4_concat_norm:
                    self.ega_lite1 = EGAConcatNorm(
                        c_list[0],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                    self.ega_lite2 = EGAConcatNorm(
                        c_list[1],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                elif self.use_ega_v4_decoder_dw_gelu_pw_mask_context:
                    self.ega_lite1 = EGADecoderMaskContext(
                        c_list[0],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                    self.ega_lite2 = EGADecoderMaskContext(
                        c_list[1],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                elif self.use_ega_v4_full_decoder_dw_gelu_pw_mask_context:
                    self.ega_lite1 = EGAFullWidthDecoderDWGELUPWContext(
                        c_list[0],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                    self.ega_lite2 = EGAFullWidthDecoderDWGELUPWContext(
                        c_list[1],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                elif self.use_ega_v4_dw_gelu_pw_mask:
                    self.ega_lite1 = EGADepthwiseMask(
                        c_list[0],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                    self.ega_lite2 = EGADepthwiseMask(
                        c_list[1],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                elif self.use_ega_v4_pw_gelu_dw_mask:
                    self.ega_lite1 = EGAPointwiseMask(
                        c_list[0],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                    self.ega_lite2 = EGAPointwiseMask(
                        c_list[1],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                elif self.use_ega_v4_three_cue_pw_reduce_ln_dw_sigmoid_residual:
                    self.ega_lite1 = EGAThreeCuePWReduceLNDepthwiseSigmoidResidual(
                        c_list[0],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                    self.ega_lite2 = EGAThreeCuePWReduceLNDepthwiseSigmoidResidual(
                        c_list[1],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                elif self.use_ega_v4_three_cue_pw_decoder_local_fusion_sigmoid_residual:
                    self.ega_lite1 = EGAThreeCuePWDecoderLocalFusionSigmoidResidual(
                        c_list[0],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                    self.ega_lite2 = EGAThreeCuePWDecoderLocalFusionSigmoidResidual(
                        c_list[1],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                elif self.use_ega_v4_three_cue_pw_gelu_dw_decoder_mask:
                    self.ega_lite1 = EGAThreeCuePWGELUDWDecoderMask(
                        c_list[0],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                    self.ega_lite2 = EGAThreeCuePWGELUDWDecoderMask(
                        c_list[1],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                elif self.use_ega_v4_three_cue_local_fusion:
                    self.ega_lite1 = EGAThreeCueLocalFusion(
                        c_list[0],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                    self.ega_lite2 = EGAThreeCueLocalFusion(
                        c_list[1],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                elif self.use_ega_v4_three_cue_fusion:
                    self.ega_lite1 = EGAThreeCueFusion(
                        c_list[0],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                    self.ega_lite2 = EGAThreeCueFusion(
                        c_list[1],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                elif self.use_ega_v4_four_cue_high_encoder_fusion:
                    self.ega_lite1 = EGAFourCueHighEncoderFusion(
                        c_list[0], high_encoder_channels=c_list[1],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                    self.ega_lite2 = EGAFourCueHighEncoderFusion(
                        c_list[1], high_encoder_channels=c_list[2],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                elif self.use_ega_v4_size_mask:
                    # This subclass creates exactly the ordinary EGA v4
                    # parameters plus a zero-initialized beta; therefore its
                    # inherited EGA tensors stay seed-aligned with baseline.
                    self.ega_lite1 = SizeMaskedEGAAgreement(
                        c_list[0],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                        direct_decoder_context=(
                            self.use_ega_v4_direct_decoder_context
                        ),
                        direct_skip_value=self.use_ega_v4_direct_skip_value,
                    )
                    self.ega_lite2 = SizeMaskedEGAAgreement(
                        c_list[1],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                        direct_decoder_context=(
                            self.use_ega_v4_direct_decoder_context
                        ),
                        direct_skip_value=self.use_ega_v4_direct_skip_value,
                    )
                elif (self.use_ega_v4_two_group_mask_q4
                        or self.use_ega_v4_two_group_mask_c2):
                    if self.use_ega_v4_e2_only:
                        # Consume E1's initialization so E2 begins from the
                        # same random state as the E1+E2 two-group variant.
                        EGATwoGroupMask(
                            c_list[0],
                            hidden_channels=(
                                c_list[0] // 2
                                if self.use_ega_v4_two_group_mask_c2
                                else None
                            ),
                            channelwise_alpha=(
                                self.use_ega_v4_channelwise_alpha
                            ),
                        )
                    else:
                        self.ega_lite1 = EGATwoGroupMask(
                            c_list[0],
                            hidden_channels=(
                                c_list[0] // 2
                                if self.use_ega_v4_two_group_mask_c2
                                else None
                            ),
                            channelwise_alpha=(
                                self.use_ega_v4_channelwise_alpha
                            ),
                        )
                    self.ega_lite2 = EGATwoGroupMask(
                        c_list[1],
                        hidden_channels=(
                            c_list[1] // 2
                            if self.use_ega_v4_two_group_mask_c2
                            else None
                        ),
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                elif self.use_ega_v4_two_group_encoder_decoder_postmix:
                    if self.use_ega_v4_e2_only:
                        # Consume E1's random initialization so E2 remains
                        # seed-aligned with the E1+E2 configuration.
                        EGATwoGroupEncoderDecoderPostMix(
                            c_list[0],
                            channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                        )
                    else:
                        self.ega_lite1 = EGATwoGroupEncoderDecoderPostMix(
                            c_list[0],
                            channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                        )
                    self.ega_lite2 = EGATwoGroupEncoderDecoderPostMix(
                        c_list[1],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                elif self.use_ega_v4_separate_value_dual_context_mask_mixer:
                    self.ega_lite1 = EGASeparateValueDualContextMixer(
                        c_list[0],
                        high_encoder_channels=c_list[1],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                    self.ega_lite2 = EGASeparateValueDualContextMixer(
                        c_list[1],
                        high_encoder_channels=c_list[2],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                elif self.use_ega_v4_dynamic_logit_dual_context_mask_mixer:
                    self.ega_lite1 = EGADynamicLogitDualContextMaskMixer(
                        c_list[0],
                        high_encoder_channels=c_list[1],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                    self.ega_lite2 = EGADynamicLogitDualContextMaskMixer(
                        c_list[1],
                        high_encoder_channels=c_list[2],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                elif self.use_ega_v4_dynamic_dual_context_mask_mixer:
                    self.ega_lite1 = EGADynamicDualContextMaskMixer(
                        c_list[0],
                        high_encoder_channels=c_list[1],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                    self.ega_lite2 = EGADynamicDualContextMaskMixer(
                        c_list[1],
                        high_encoder_channels=c_list[2],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                elif self.use_ega_v4_dual_context_mask_mixer:
                    self.ega_lite1 = EGADualContextMaskMixer(
                        c_list[0],
                        high_encoder_channels=c_list[1],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                    self.ega_lite2 = EGADualContextMaskMixer(
                        c_list[1],
                        high_encoder_channels=c_list[2],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                elif self.use_ega_v4_high_encoder_full_width_mask:
                    self.ega_lite1 = EGAHighEncoderFullWidthMaskAgreement(
                        c_list[0],
                        high_encoder_channels=c_list[1],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                    self.ega_lite2 = EGAHighEncoderFullWidthMaskAgreement(
                        c_list[1],
                        high_encoder_channels=c_list[2],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                elif self.use_ega_v4_high_encoder_mask_context:
                    self.ega_lite1 = EGAHighEncoderCueAgreement(
                        c_list[0],
                        high_encoder_channels=c_list[1],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                    self.ega_lite2 = EGAHighEncoderCueAgreement(
                        c_list[1],
                        high_encoder_channels=c_list[2],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                elif self.use_ega_v4_high_encoder_decoder_ln_dw_mask_context:
                    self.ega_lite1 = EGAHighEncoderDecoderLNDepthwiseMaskAgreement(
                        c_list[0],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                    self.ega_lite2 = EGAHighEncoderDecoderLNDepthwiseMaskAgreement(
                        c_list[1],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                    )
                elif self.use_ega_v4_high_encoder_decoder_mask_context:
                    # Retain the ordinary EGA decoder projection and add a
                    # second projected cue for the resized high encoder.
                    self.ega_lite1 = EGAAgreement(
                        c_list[0],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                        high_encoder_context=True,
                    )
                    self.ega_lite2 = EGAAgreement(
                        c_list[1],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                        high_encoder_context=True,
                    )
                else:
                    if self.use_ega_v4_e2_only:
                        # Consume E1's initialization so E2 begins from exactly
                        # the same random state as E2 in the E1+E2 variant.
                        # E1 is deliberately not registered or used.
                        EGAAgreement(
                            c_list[0],
                            channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                            direct_decoder_context=(
                                self.use_ega_v4_direct_decoder_context
                            ),
                            direct_skip_value=self.use_ega_v4_direct_skip_value,
                        )
                    else:
                        self.ega_lite1 = EGAAgreement(
                            c_list[0],
                            channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                            direct_decoder_context=(
                                self.use_ega_v4_direct_decoder_context
                            ),
                            direct_skip_value=self.use_ega_v4_direct_skip_value,
                        )
                    self.ega_lite2 = EGAAgreement(
                        c_list[1],
                        channelwise_alpha=self.use_ega_v4_channelwise_alpha,
                        direct_decoder_context=(
                            self.use_ega_v4_direct_decoder_context
                        ),
                        direct_skip_value=self.use_ega_v4_direct_skip_value,
                    )
                    if self.use_ega_v4_e3:
                        self.ega_lite3 = EGAAgreement(
                            c_list[2],
                            channelwise_alpha=(
                                self.use_ega_v4_channelwise_alpha
                            ),
                            direct_decoder_context=(
                                self.use_ega_v4_direct_decoder_context
                            ),
                            direct_skip_value=self.use_ega_v4_direct_skip_value,
                        )
                if self.use_ega_v4_post_residual_cbam:
                    # MEGANet applies pure CBAM directly after
                    # ``fusion_feature + residual``.  Here that is EGA-v4's
                    # ``x + alpha * mask * value``.  Attach it after both
                    # base EGA blocks are initialized to preserve their
                    # seed-alignment with the no-CBAM baseline.
                    self.ega_lite1.add_post_residual_cbam()
                    self.ega_lite2.add_post_residual_cbam()
                if self.use_ega_v4_area_adaptive_residual_router:
                    # Construct this after all EGA modules so their seeded
                    # initialization stays identical to the STAR baseline.
                    self.area_adaptive_e1_router = AreaAdaptiveResidualRouter(
                        c_list[0]
                    )
                if (self.use_ega_v4_high_encoder_decoder_mask_context
                        or self.use_ega_v4_high_encoder_decoder_ln_dw_mask_context):
                    # Create these only after the EGA modules so adapter
                    # initialization cannot perturb their initialization.
                    # E2 consumes raw t3 and E1 consumes raw t2; each adapter
                    # supplies EGA's shallow channel width after upsampling.
                    self.ega_high_encoder_project_e2 = nn.Conv2d(
                        c_list[2], c_list[1], kernel_size=1
                    )
                    self.ega_high_encoder_project_e1 = nn.Conv2d(
                        c_list[1], c_list[0], kernel_size=1
                    )
            # E1/E2 consume levels 1/2; E3 consumes level 3 when enabled.
            self.ega_pyramid_level = 3
            if self.use_ega_v4_area_adaptive_residual_router:
                print('Area-adaptive residual router was used at E1')
            if self.use_ega_v4_size_mask:
                print('Size-masked EGA was used at E1 and E2')
            if self.use_ega_v4_three_cue_fusion:
                print('Three-cue Laplacian-decoder EGA was used at E1 and E2')
            if self.use_ega_v4_four_cue_high_encoder_fusion:
                print('Four-cue Laplacian-decoder-high-encoder EGA was used at E1/E2')
            if self.use_ega_v4_dw_gelu_pw_mask:
                print('DWConv-GELU-PW EGA mask was used at E1 and E2')
            if self.use_ega_v4_pw_gelu_dw_mask:
                print('PWConv-GELU-DW EGA mask was used at E1 and E2')
            if self.use_ega_v4_full_width_mask:
                print('Full-width PWConv-GELU-Conv3x3 EGA mask was used at E1/E2')
            if self.use_ega_v4_full_decoder_cue_mask:
                print('Full-width decoder-cue EGA was used at E1/E2')
            if self.use_ega_v4_full_decoder_cue_encoder_width_mask:
                print('Encoder-width full-decoder-cue EGA was used at E1/E2')
            if self.use_ega_v4_three_cue_local_fusion:
                print('Three-cue local-fusion EGA was used at E1 and E2')
            if self.use_ega_v4_three_cue_pw_decoder_local_fusion_sigmoid_residual:
                print(
                    'Three-cue PW-decoder local-fusion sigmoid-residual EGA '
                    'was used at E1 and E2'
                )
            if self.use_ega_v4_three_cue_pw_reduce_ln_dw_sigmoid_residual:
                print(
                    'Three-cue PW-reduce LN-DW sigmoid-residual EGA was used '
                    'at E1 and E2'
                )
            if self.use_ega_v4_three_cue_pw_gelu_dw_decoder_mask:
                print('Three-cue PWConv-GELU-DW decoder mask was used at E1 and E2')
            if self.use_ega_v4_decoder_dw_gelu_pw_mask_context:
                print('Decoder DWConv-GELU-PW mask context was used at E1 and E2')
            if self.use_ega_v4_full_decoder_dw_gelu_pw_mask_context:
                print(
                    'Full-width decoder DWConv-GELU-PW mask context was '
                    'used at E1 and E2'
                )
            if self.use_ega_v4_concat_norm:
                print('Post-concat LayerNorm EGA v4 was used at E1 and E2')
            if self.use_ega_v4_high_encoder_mask_context:
                print('High-encoder cue EGA-v4 was used at E1/E2')
            if self.use_ega_v4_high_encoder_full_width_mask:
                print('High-encoder full-width-mask EGA was used at E1/E2')
            if self.use_ega_v4_dual_context_mask_mixer:
                print('Dual-context decoder/high-encoder EGA mask mixer was used at E1/E2')
            if self.use_ega_v4_dynamic_dual_context_mask_mixer:
                print('Dynamic dual-context EGA mask mixer was used at E1/E2')
            if self.use_ega_v4_dynamic_logit_dual_context_mask_mixer:
                print('Dynamic logit-fusion dual-context EGA mask mixer was used at E1/E2')
            if self.use_ega_v4_separate_value_dual_context_mask_mixer:
                print('Separate-value dual-context EGA mixer was used at E1/E2')
            if self.use_ega_v4_high_encoder_decoder_mask_context:
                print(
                    'High-encoder-plus-decoder mask context was used at E1 '
                    'and E2'
                )
            if self.use_ega_v4_high_encoder_decoder_ln_dw_mask_context:
                print(
                    'LN-DW-GELU-PW high-encoder-decoder full-width EGA '
                    'mask context was used at E1 and E2'
                )
            if self.use_ega_v4_post_residual_cbam:
                print('MEGANet-style pure post-residual CBAM was used at E1 and E2')
        elif self.use_ega_decoder_multidilation_fusion:
            # Preserve the random state of the base model and DataLoader,
            # matching the isolation used by the original EGA v4 modules.
            with torch.random.fork_rng(devices=[]):
                self.ega_decoder_fusion5 = EGADecoderFusion(c_list[4])
                self.ega_decoder_fusion4 = EGADecoderFusion(c_list[3])
                self.ega_decoder_fusion3 = EGADecoderFusion(c_list[2])
                self.ega_decoder_fusion2 = EGADecoderFusion(c_list[1])
                self.ega_decoder_fusion1 = EGADecoderFusion(c_list[0])
                self.dilated_decoder_fusion5 = FourGroupDilatedFusion(c_list[4])
                self.dilated_decoder_fusion4 = FourGroupDilatedFusion(c_list[3])
                self.dilated_decoder_fusion3 = FourGroupDilatedFusion(c_list[2])
                self.dilated_decoder_fusion2 = FourGroupDilatedFusion(c_list[1])
                self.dilated_decoder_fusion1 = FourGroupDilatedFusion(c_list[0])
            self.ega_pyramid_level = 5
            print('EGA decoder multi-dilation fusion was used')
        elif self.use_ega_split_replacement:
            variant = (
                'sequential_context'
                if self.use_ega_split_sequential_context
                else 'post_cbam_dilation'
            )
            with torch.random.fork_rng(devices=[]):
                self.ega_split4 = ChannelSplitEGA(c_list[3], variant)
                self.ega_split3 = ChannelSplitEGA(c_list[2], variant)
                self.ega_split2 = ChannelSplitEGA(c_list[1], variant)
                self.ega_split1 = ChannelSplitEGA(c_list[0], variant)
                # These modules are created after the base-model-wide
                # ``self.apply`` call. Initialize their convolutions with the
                # same project initializer while keeping the outer RNG state
                # identical to the baseline model.
                for module in (
                        self.ega_split4, self.ega_split3,
                        self.ega_split2, self.ega_split1):
                    module.apply(self._init_weights)
            # One image Laplacian band is resized to H/16, H/8, H/4 and H/2.
            self.ega_pyramid_level = 4
            print(f'Channel-split EGA ({variant}) was used')

        if self.use_hwd_first_two_maxpool:
            # Create and initialize the two added HWD blocks in an RNG fork,
            # after the original model is fully initialized.  This ensures
            # every parameter shared with the Star baseline is seed-aligned;
            # the experiment isolates only MaxPool -> HWD at E1 and E2.
            with torch.random.fork_rng(devices=[]):
                self.hwd_downsample1 = HaarWaveletDownsampling(
                    c_list[0], c_list[0]
                )
                self.hwd_downsample2 = HaarWaveletDownsampling(
                    c_list[1], c_list[1]
                )
                self.hwd_downsample1.apply(self._init_weights)
                self.hwd_downsample2.apply(self._init_weights)
            print('HWD replaced the first two encoder MaxPool2d operations')
        elif self.use_lip_first_two_maxpool:
            # Create LIP after the baseline is initialized and in a forked
            # RNG stream, so shared Star/GAB/EGA parameters stay seed-aligned.
            with torch.random.fork_rng(devices=[]):
                self.lip_downsample1 = LocalImportancePooling2d(c_list[0])
                self.lip_downsample2 = LocalImportancePooling2d(c_list[1])
            print('LIP replaced the first two encoder MaxPool2d operations')
        elif self.use_dual_pool_residual_downsample:
            # Build every added pooling branch after the baseline has been
            # initialized.  The fork keeps all shared STAR/EGA weights on the
            # same seeded initialization stream as the MaxPool baseline.
            with torch.random.fork_rng(devices=[]):
                self.dual_pool_downsamples = nn.ModuleList([
                    DualPoolResidualDownsampling(channels)
                    for channels in c_list[:5]
                ])
                self.dual_pool_downsamples.apply(self._init_weights)
            print('Dual-pool residual downsampling replaced all encoder MaxPool2d operations')

        if self.use_bottleneck_residual_channel_attention:
            # Build after every baseline module and in a forked RNG stream so
            # shared Star/EMA/EGA parameters remain seed-aligned. alpha starts
            # at zero, hence the initial forward is exactly the baseline.
            with torch.random.fork_rng(devices=[]):
                self.bottleneck_channel_attention = ResidualChannelAttention(
                    c_list[5]
                )
                self.bottleneck_channel_attention.apply(self._init_weights)
            print('Residual channel attention was used at the H/32 bottleneck')
        elif self.use_bottleneck_residual_cbam3_attention:
            # This full-CBAM counterpart keeps the same identity-residual
            # contract but adds only a local 3x3 spatial gate, not CBAM's
            # nearly global 7x7 gate on the 8x8 bottleneck map.
            with torch.random.fork_rng(devices=[]):
                self.bottleneck_cbam3_attention = ResidualCBAM3x3Attention(
                    c_list[5]
                )
                self.bottleneck_cbam3_attention.apply(self._init_weights)
            print('Residual CBAM-3x3 attention was used at the H/32 bottleneck')
        elif self.use_bottleneck_residual_pointwise_spatial_gate:
            with torch.random.fork_rng(devices=[]):
                self.bottleneck_pointwise_spatial_gate = (
                    ResidualPointwiseSpatialGate(c_list[5])
                )
                self.bottleneck_pointwise_spatial_gate.apply(self._init_weights)
            print('Residual pointwise spatial gate was used at the H/32 bottleneck')
        elif self.use_bottleneck_residual_full_width_ema:
            # This reuses EMA's coordinate/local mask logic over the entire
            # bottleneck width, but deliberately omits channel grouping and
            # GHPA fusion. alpha=0 keeps the initial forward identical to
            # the STAR baseline.
            with torch.random.fork_rng(devices=[]):
                self.bottleneck_full_width_ema = ResidualFullWidthEMAAttention(
                    c_list[5]
                )
                self.bottleneck_full_width_ema.apply(self._init_weights)
            print('Residual full-width one-group EMA was used at the H/32 bottleneck')
        elif self.use_bottleneck_residual_full_width_ema_coordinate_attention:
            # Use only EMA's axial coordinate gates across all bottleneck
            # channels; the local/cross-spatial EMA mask is intentionally off.
            with torch.random.fork_rng(devices=[]):
                self.bottleneck_ema_coordinate_attention = (
                    ResidualFullWidthEMACoordinateAttention(c_list[5])
                )
                self.bottleneck_ema_coordinate_attention.apply(self._init_weights)
            print('Residual full-width one-group EMA coordinate attention was used at the H/32 bottleneck')
        elif self.use_bottleneck_residual_full_width_ema_pre_ln:
            # Normalize only the signal used to form the full-width EMA mask;
            # the output remains x + alpha * x * mask.
            with torch.random.fork_rng(devices=[]):
                self.bottleneck_full_width_ema = ResidualFullWidthEMAAttention(
                    c_list[5], use_pre_layer_norm=True,
                )
                self.bottleneck_full_width_ema.apply(self._init_weights)
            print('Pre-LayerNorm residual full-width one-group EMA was used at the H/32 bottleneck')
        elif self.use_bottleneck_residual_full_width_ema_pre_ln_post_dw:
            # Form x + alpha * mask, then replace that whole EMA output by
            # DWConv3x3 -> GELU -> Conv1x1.
            with torch.random.fork_rng(devices=[]):
                self.bottleneck_full_width_ema = ResidualFullWidthEMAAttention(
                    c_list[5], use_pre_layer_norm=True,
                    use_post_ema_dw_gelu_pw=True,
                )
                self.bottleneck_full_width_ema.apply(self._init_weights)
            print('Pre-LayerNorm plus post-DW-GELU-PW one-group EMA was used at the H/32 bottleneck')
        elif self.use_bottleneck_residual_global_fusion:
            # Preserve the paper's RGF formula, but start from the base-model
            # identity. Unlike alpha=0 residual gates, the zero projection
            # still receives gradients at the first optimizer step.
            with torch.random.fork_rng(devices=[]):
                self.bottleneck_rgf = ResidualGlobalFusion(c_list[5])
                self.bottleneck_rgf.apply(self._init_weights)
                self.bottleneck_rgf.reset_identity()
            print('Residual Global Fusion was used at the H/32 bottleneck')

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Conv1d):
            fan_out = m.kernel_size[0] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()
        elif isinstance(m, nn.Conv2d):
            if getattr(m, '_zero_initialized_router', False):
                nn.init.zeros_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                return
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def _initialize_weights_with_encoder4_rng_shadow(self, shadow):
        """Initialize shared modules as if E4 were the tri-dilated reference."""
        def apply_recursively(module):
            for child in module.children():
                if child is self.encoder4:
                    shadow.apply(self._init_weights)
                else:
                    apply_recursively(child)
            self._init_weights(module)

        apply_recursively(self)

    def _initialize_weights_with_tridilated_first_rng_shadows(self):
        """Keep common cross-share weights/RNG aligned with the reference.

        The source wrapper initializes cross-share followed by a C_out
        tri-dilated gate. This module forwards its C_in tri gate first, but
        initializes the common cross-share path on the main RNG stream, its
        new gate in a fork, and a discarded source-shaped gate on the main
        stream. Therefore every common parameter and the final RNG state are
        identical to the cross-share-then-tri-dilated reference for a seed.
        """
        def apply_recursively(module):
            for child in module.children():
                if isinstance(child, TriDilatedFirstCrossSharePointwiseFirstGHPA):
                    child.cross_share.apply(self._init_weights)
                    with torch.random.fork_rng(devices=[]):
                        child.tridilated_gate.apply(self._init_weights)
                        reference_shadow = TriDilatedDualPoolSigmoidGateGHPA(
                            child.dim_out, child.dim_out,
                            project_before_norm=True,
                        )
                    reference_shadow.apply(self._init_weights)
                else:
                    apply_recursively(child)
            self._init_weights(module)

        apply_recursively(self)

    def _initialize_weights_with_shared_pxy_rng_shadows(self, shadows):
        """Align shared-Pxy initialization with the ordinary GHPA baseline.

        Each shadow is a non-registered ``SharedPDirectionalGHPA`` built on
        the main RNG stream.  Initializing it consumes precisely the random
        sequence of the baseline GHPA.  Its unchanged x4 and final fusion
        weights are then copied into the replacement.  The three novel Pxy
        projectors are initialized in a fork so they neither alter the
        baseline RNG stream nor any retained baseline parameter.
        """
        def apply_recursively(module):
            for child in module.children():
                if isinstance(child, (
                        SharedPXYThreeBranchGHPA,
                        SharedPResidualSigmoidGHPA,
                )):
                    shadow = shadows[id(child)]
                    shadow.apply(self._init_weights)
                    with torch.random.fork_rng(devices=[]):
                        child.prior_projection.apply(self._init_weights)
                    child.norm1.load_state_dict(shadow.norm1.state_dict())
                    child.norm2.load_state_dict(shadow.norm2.state_dict())
                    child.dw.load_state_dict(shadow.dw.state_dict())
                    child.ldw.load_state_dict(shadow.ldw.state_dict())
                else:
                    apply_recursively(child)
            self._init_weights(module)

        apply_recursively(self)

    def _initialize_weights_with_ema_rng_shadows(self, shadows, gab_shadows):
        """Keep non-EMA initialization identical to original GHPA baseline.

        A FourGroupEMAGHPA block replaces all four GHPA branches and therefore
        has a different set of convolutions.  Its matching unregistered paper
        GHPA shadow is initialized on the main stream, consuming precisely the
        reference random sequence.  The replacement itself is initialized in
        a fork, so it learns from a valid seed without perturbing common
        encoder/decoder/GAB/EGA parameter initialization.
        """
        def initialize_ema_replacement(ema):
            """Initialize kernel-size ablations without shifting Star peers.

            A 5x5 DWConv samples more random values than its Star 3x3
            counterpart. Initialize every changed DWConv in a nested RNG
            fork, then consume exactly the reference 3x3 draw count on the
            parent stream. Every later same-shaped PW/fusion tensor therefore
            receives the identical seeded initialization as Star.
            """
            changed_kernel_sizes = {
                size for size in (
                    ema.local_kernel_size,
                ) if size != 3
            }
            if not changed_kernel_sizes:
                ema.apply(self._init_weights)
            else:
                def apply_with_kernel_rng_isolation(module):
                    for child_module in module.children():
                        apply_with_kernel_rng_isolation(child_module)
                    if (isinstance(module, nn.Conv2d)
                            and module.kernel_size[0] in changed_kernel_sizes
                            and module.kernel_size[1] in changed_kernel_sizes):
                        with torch.random.fork_rng(devices=[]):
                            self._init_weights(module)
                        # Advance the parent RNG exactly as the replaced 3x3
                        # weight initializer would have done. Bias initialization
                        # is deterministic, so it consumes no random values.
                        module.weight.new_empty(
                            (*module.weight.shape[:-2], 3, 3)
                        ).normal_()
                    else:
                        self._init_weights(module)

                apply_with_kernel_rng_isolation(ema)

            if ema.selective_ldw_fusion:
                ema.ldw.reset_selector_to_equal_branches()

        def apply_recursively(module):
            for child in module.children():
                if isinstance(child, (SimpleXhXlFusion,
                                      DecoderContextGroupAggregationBridge)):
                    shadow = gab_shadows[id(child)]
                    with torch.random.fork_rng(devices=[]):
                        child.apply(self._init_weights)
                    shadow.apply(self._init_weights)
                    child.pre_project.load_state_dict(
                        shadow.pre_project.state_dict()
                    )
                elif (isinstance(child, group_aggregation_bridge)
                        and child.gab_mode == 'sequential_concat'):
                    shadow = gab_shadows[id(child)]
                    # The fork begins at the reference GAB's pre-init state,
                    # so unchanged pre_project weights can be seed-aligned.
                    # Then consume the paper GAB initializer sequence on the
                    # parent RNG for every later common tensor.
                    with torch.random.fork_rng(devices=[]):
                        child.apply(self._init_weights)
                    shadow.apply(self._init_weights)
                    child.pre_project.load_state_dict(
                        shadow.pre_project.state_dict()
                    )
                    child.tail_conv.load_state_dict(shadow.tail_conv.state_dict())
                elif isinstance(child, StarPostFusionTriDilatedDualPoolRawResidualGHPA):
                    shadow = shadows[id(child.star)]
                    shadow.apply(self._init_weights)
                    # Keep every shared Star/GAB/EGA tensor on the same RNG
                    # stream as the Star baseline.  The new gate is seeded in
                    # this fork together with its wrapped Star block, so it
                    # cannot perturb later baseline module initialization.
                    with torch.random.fork_rng(devices=[]):
                        initialize_ema_replacement(child.star)
                        child.tridilated_gate.apply(self._init_weights)
                    child.star.reset_dynamic_channel_residual_amplitudes()
                elif isinstance(child, FourGroupEMAGHPA):
                    shadow = shadows[id(child)]
                    shadow.apply(self._init_weights)
                    with torch.random.fork_rng(devices=[]):
                        initialize_ema_replacement(child)
                    child.reset_dynamic_channel_residual_amplitudes()
                    if (child.original_x4_local_branch
                            or child.x4_local_dualpool_residual
                            or child.x4_local_dualpool_downsample_residual
                            or child.x4_multidilated_concat_branch):
                        # Every x4 hybrid retains paper GHPA's normalization
                        # and post-concat fusion. The local-value hybrids also
                        # copy GHPA's x4 value; multi-dilated x4 is novel.
                        child.norm1.load_state_dict(shadow.norm1.state_dict())
                        child.norm2.load_state_dict(shadow.norm2.state_dict())
                        child.ldw.load_state_dict(shadow.ldw.state_dict())
                        if child.original_x4_local_branch:
                            child.x4_dw.load_state_dict(shadow.dw.state_dict())
                        elif (child.x4_local_dualpool_residual
                              or child.x4_local_dualpool_downsample_residual):
                            child.x4_local_value.load_state_dict(
                                shadow.dw.state_dict()
                            )
                else:
                    apply_recursively(child)
            self._init_weights(module)

        apply_recursively(self)

    def _validate_ega_v4_input(self, x):
        if x.ndim != 4:
            raise ValueError(f'EGEUNet expects a 4D input tensor, got {x.ndim}D')
        if x.shape[1] != self.encoder1[0].in_channels:
            raise ValueError(
                f'EGEUNet was configured for {self.encoder1[0].in_channels} input '
                f'channels, but received {x.shape[1]}'
            )
        height, width = x.shape[2:]
        min_size = 96 if (
            self.use_ega_decoder_multidilation_fusion
            or self.use_ega_bridge_all_stages
        ) else 64
        if (height < min_size or width < min_size
                or height % 32 != 0 or width % 32 != 0):
            raise ValueError(
                'EGA modules require input height and width to be multiples '
                f'of 32 and at least {min_size}, got {height}x{width}'
            )

    def _validate_ega_v2_input(self, x):
        if x.ndim != 4:
            raise ValueError(f'EGEUNet expects a 4D input tensor, got {x.ndim}D')
        if x.shape[1] != self.encoder1[0].in_channels:
            raise ValueError(
                f'EGEUNet was configured for {self.encoder1[0].in_channels} input '
                f'channels, but received {x.shape[1]}'
            )
        height, width = x.shape[2:]
        if (height < 64 or width < 64
                or height % 32 != 0 or width % 32 != 0):
            raise ValueError(
                'use_ega_v2=True requires input height and width to be multiples '
                f'of 32 and at least 64, got {height}x{width}'
            )

    @staticmethod
    def _resize_high_encoder_mask_context(high_encoder_feature, projector,
                                          target_size):
        """Project a deeper raw encoder feature for an EGA mask head."""
        return F.interpolate(
            projector(high_encoder_feature), size=target_size,
            mode='bilinear', align_corners=False
        )

    def star_preview_logits(self):
        """Return the current forward's low-resolution Star preview logits."""
        return tuple(
            module.last_preview_logits
            for module in self.modules()
            if (isinstance(module, FourGroupEMAGHPA)
                and module.pooled_preview_residual_gain
                and module.last_preview_logits is not None)
        )

    def forward(self, x):
        if self.use_ega_v2:
            self._validate_ega_v2_input(x)
            edge_pyramid = make_laplace_pyramid(
                rgb_to_grayscale(x), level=self.ega_pyramid_level, channels=1
            )
        elif self.use_ega_bridge_all_stages:
            self._validate_ega_v4_input(x)
            # Follow the MEGANet EGA source: one H/2 image feature is shared
            # by every EGA block and resized only inside the block.
            ega_edge_feature = make_laplace_pyramid(
                rgb_to_grayscale(x), level=2, channels=1
            )[1]
        elif (self.use_ega_v4
                or self.use_ega_decoder_multidilation_fusion
                or self.use_ega_split_replacement):
            self._validate_ega_v4_input(x)
            # Use one input-image Laplacian band, then downsample it for the
            # EGA scales. This is deliberately not a fresh Laplacian per scale.
            edge_pyramid = make_base_laplace_pyramid(
                rgb_to_grayscale(x), level=self.ega_pyramid_level, channels=1
            )
        
        out = self.ebn1(self.encoder1(x))
        if self.use_hwd_first_two_maxpool:
            # HWD itself ends in ReLU, exactly as in the authors' module.
            out = self.hwd_downsample1(out)
        elif self.use_lip_first_two_maxpool:
            out = F.gelu(self.lip_downsample1(out))
        elif self.use_dual_pool_residual_downsample:
            out = self.dual_pool_downsamples[0](out)
        else:
            out = F.gelu(F.max_pool2d(out, 2, 2))
        t1 = out # b, c0, H/2, W/2

        out = self.ebn2(self.encoder2(out))
        if self.use_hwd_first_two_maxpool:
            # Do not append EGE-UNet's GELU: HWD already applies ReLU.
            out = self.hwd_downsample2(out)
        elif self.use_lip_first_two_maxpool:
            out = F.gelu(self.lip_downsample2(out))
        elif self.use_dual_pool_residual_downsample:
            out = self.dual_pool_downsamples[1](out)
        else:
            out = F.gelu(F.max_pool2d(out, 2, 2))
        t2 = out # b, c1, H/4, W/4 
        # Retain raw encoder skips for the high-encoder EGA mask ablation.
        # Later EGA/GAB assignments replace ``t2`` but must not affect this
        # source tensor for E1.
        t2_encoder = t2

        out = self.ebn3(self.encoder3(out))
        if self.use_dual_pool_residual_downsample:
            out = self.dual_pool_downsamples[2](out)
        else:
            out = F.gelu(F.max_pool2d(out, 2, 2))
        t3 = out # b, c2, H/8, W/8
        # Cache before an optional MCA bridge can update the decoder-facing
        # t3; high-encoder mask context is deliberately encoder-only.
        t3_encoder = t3
        
        out = self.ebn4(self.encoder4_dilated_mixer(self.encoder4(out)))
        if self.use_dual_pool_residual_downsample:
            out = self.dual_pool_downsamples[3](out)
        else:
            out = F.gelu(F.max_pool2d(out, 2, 2))
        t4 = out # b, c3, H/16, W/16
        
        out = self.ebn5(self.encoder5_dilated_mixer(self.encoder5(out)))
        if self.use_dual_pool_residual_downsample:
            out = self.dual_pool_downsamples[4](out)
        else:
            out = F.gelu(F.max_pool2d(out, 2, 2))
        t5 = out # b, c4, H/32, W/32
        
        out = F.gelu(self.encoder6_dilated_mixer(
            self.encoder6(out)
        )) # b, c5, H/32, W/32
        if self.use_bottleneck_residual_channel_attention:
            out = self.bottleneck_channel_attention(out)
        elif self.use_bottleneck_residual_cbam3_attention:
            out = self.bottleneck_cbam3_attention(out)
        elif self.use_bottleneck_residual_pointwise_spatial_gate:
            out = self.bottleneck_pointwise_spatial_gate(out)
        elif self.use_bottleneck_residual_full_width_ema:
            out = self.bottleneck_full_width_ema(out)
        elif self.use_bottleneck_residual_full_width_ema_coordinate_attention:
            out = self.bottleneck_ema_coordinate_attention(out)
        elif self.use_bottleneck_residual_full_width_ema_pre_ln:
            out = self.bottleneck_full_width_ema(out)
        elif self.use_bottleneck_residual_full_width_ema_pre_ln_post_dw:
            out = self.bottleneck_full_width_ema(out)
        elif self.use_bottleneck_residual_global_fusion:
            out = self.bottleneck_rgf(out)
        t6 = out
        if self.use_mca_bridge:
            t3 = self.mca_bridge(t3, t4, t5, t6)
        
        out5 = F.gelu(self.dbn1(self.decoder1(out))) # b, c4, H/32, W/32
        if self.use_ega_decoder_multidilation_fusion:
            gt_pre5 = self.gt_conv1(out5)
            out5 = self.ega_decoder_fusion5(
                t5, edge_pyramid[5], gt_pre5, out5
            )
            out5 = self.dilated_decoder_fusion5(out5)
            gt_pre5 = F.interpolate(gt_pre5, scale_factor=32, mode ='bilinear', align_corners=True)
        elif self.use_ega_bridge_all_stages:
            gt_pre5 = self.gt_conv1(out5)
            t5 = self.ega_bridge5(ega_edge_feature, t5, gt_pre5)
            gt_pre5 = F.interpolate(
                gt_pre5, scale_factor=32, mode='bilinear', align_corners=True
            )
        elif self.use_ega_split_replacement:
            # Preserve the baseline H/32 fusion. Its raw p5 both guides GAB5
            # and seeds the first EGA at H/16.
            gt_pre5 = self.gt_conv1(out5)
            t5 = self.GAB5(t6, t5, gt_pre5)
            out5 = torch.add(out5, t5)
        elif self.gt_ds:
            gt_pre5 = self.gt_conv1(out5)
            t5 = self.GAB5(
                t6, t5, out5 if self.use_decoder_context_gab else gt_pre5
            )
            gt_pre5 = F.interpolate(gt_pre5, scale_factor=32, mode ='bilinear', align_corners=True)
        else:
            t5 = (
                self.GAB5(t6, t5, out5)
                if self.use_decoder_context_gab else self.GAB5(t6, t5)
            )
        if (not self.use_ega_decoder_multidilation_fusion
                and not self.use_ega_split_replacement):
            out5 = torch.add(out5, t5) # b, c4, H/32, W/32
        
        out4 = F.gelu(F.interpolate(self.dbn2(self.decoder2(out5)),scale_factor=(2,2),mode ='bilinear',align_corners=True)) # b, c3, H/16, W/16
        if self.use_ega_decoder_multidilation_fusion:
            gt_pre4 = self.gt_conv2(out4)
            out4 = self.ega_decoder_fusion4(
                t4, edge_pyramid[4], gt_pre4, out4
            )
            out4 = self.dilated_decoder_fusion4(out4)
            gt_pre4 = F.interpolate(gt_pre4, scale_factor=16, mode ='bilinear', align_corners=True)
        elif self.use_ega_bridge_all_stages:
            gt_pre4 = self.gt_conv2(out4)
            t4 = self.ega_bridge4(ega_edge_feature, t4, gt_pre4)
            gt_pre4 = F.interpolate(
                gt_pre4, scale_factor=16, mode='bilinear', align_corners=True
            )
        elif self.use_ega_split_replacement:
            skip4 = self.ega_split4(t4, edge_pyramid[4], gt_pre5)
            out4 = torch.add(out4, skip4)
            gt_pre4 = self.gt_conv2(out4)
            gt_pre5 = F.interpolate(gt_pre5, scale_factor=32, mode='bilinear', align_corners=True)
            # p4 remains at H/16 until it guides the next EGA.
        elif self.gt_ds:
            gt_pre4 = self.gt_conv2(out4)
            t4 = self.GAB4(
                t5, t4, out5 if self.use_decoder_context_gab else gt_pre4
            )
            gt_pre4 = F.interpolate(gt_pre4, scale_factor=16, mode ='bilinear', align_corners=True)
        else:
            t4 = (
                self.GAB4(t5, t4, out5)
                if self.use_decoder_context_gab else self.GAB4(t5, t4)
            )
        if (not self.use_ega_decoder_multidilation_fusion
                and not self.use_ega_split_replacement):
            out4 = torch.add(out4, t4) # b, c3, H/16, W/16
        
        out3 = F.gelu(F.interpolate(self.dbn3(self.decoder3(out4)),scale_factor=(2,2),mode ='bilinear',align_corners=True)) # b, c2, H/8, W/8
        if self.use_ega_decoder_multidilation_fusion:
            gt_pre3 = self.gt_conv3(out3)
            out3 = self.ega_decoder_fusion3(
                t3, edge_pyramid[3], gt_pre3, out3
            )
            out3 = self.dilated_decoder_fusion3(out3)
            gt_pre3 = F.interpolate(gt_pre3, scale_factor=8, mode ='bilinear', align_corners=True)
        elif self.use_ega_bridge_all_stages:
            gt_pre3 = self.gt_conv3(out3)
            t3 = self.ega_bridge3(ega_edge_feature, t3, gt_pre3)
            gt_pre3 = F.interpolate(
                gt_pre3, scale_factor=8, mode='bilinear', align_corners=True
            )
        elif self.use_ega_split_replacement:
            skip3 = self.ega_split3(t3, edge_pyramid[3], gt_pre4)
            out3 = torch.add(out3, skip3)
            gt_pre3 = self.gt_conv3(out3)
            gt_pre4 = F.interpolate(gt_pre4, scale_factor=16, mode='bilinear', align_corners=True)
        elif self.gt_ds:
            gt_pre3 = self.gt_conv3(out3)
            if self.use_ega_v4 and self.use_ega_v4_e3:
                t3 = self.ega_lite3(t3, edge_pyramid[3], gt_pre3, out3)
            t3 = self.GAB3(
                t4, t3, out4 if self.use_decoder_context_gab else gt_pre3
            )
            gt_pre3 = F.interpolate(gt_pre3, scale_factor=8, mode ='bilinear', align_corners=True)
        else:
            t3 = (
                self.GAB3(t4, t3, out4)
                if self.use_decoder_context_gab else self.GAB3(t4, t3)
            )
        if (not self.use_ega_decoder_multidilation_fusion
                and not self.use_ega_split_replacement):
            out3 = torch.add(out3, t3) # b, c2, H/8, W/8
        
        coarse_router_logits = None
        out2 = F.gelu(F.interpolate(self.dbn4(self.decoder4(out3)),scale_factor=(2,2),mode ='bilinear',align_corners=True)) # b, c1, H/4, W/4
        if self.use_ega_decoder_multidilation_fusion:
            gt_pre2 = self.gt_conv4(out2)
            out2 = self.ega_decoder_fusion2(
                t2, edge_pyramid[2], gt_pre2, out2
            )
            out2 = self.dilated_decoder_fusion2(out2)
            gt_pre2 = F.interpolate(gt_pre2, scale_factor=4, mode ='bilinear', align_corners=True)
        elif self.use_ega_bridge_all_stages:
            gt_pre2 = self.gt_conv4(out2)
            t2 = self.ega_bridge2(ega_edge_feature, t2, gt_pre2)
            gt_pre2 = F.interpolate(
                gt_pre2, scale_factor=4, mode='bilinear', align_corners=True
            )
        elif self.use_ega_split_replacement:
            skip2 = self.ega_split2(t2, edge_pyramid[2], gt_pre3)
            out2 = torch.add(out2, skip2)
            gt_pre2 = self.gt_conv4(out2)
            gt_pre3 = F.interpolate(gt_pre3, scale_factor=8, mode='bilinear', align_corners=True)
        elif self.gt_ds:
            gt_pre2 = self.gt_conv4(out2)
            if (self.use_ega_v4_area_adaptive_residual_router
                    or self.use_ega_v4_size_mask):
                # Keep the native H/4 logit. The normal deep-supervision
                # tensor below is upsampled to H, whereas E1 routing only
                # needs this prediction's detached mean probability.
                coarse_router_logits = gt_pre2
            if self.use_ega_v2:
                t2 = self.ega_lite2(t2, edge_pyramid[2], gt_pre2)
            elif self.use_ega_v4_size_mask:
                t2 = self.ega_lite2(
                    t2, edge_pyramid[2], gt_pre2, out2, gt_pre2
                )
            elif self.use_ega_v4:
                if self.use_ega_v4_four_cue_high_encoder_fusion:
                    t2 = self.ega_lite2(
                        t2, edge_pyramid[2], gt_pre2, out2, t3_encoder
                    )
                elif self.use_ega_v4_any_dual_context_mask_mixer:
                    t2 = self.ega_lite2(
                        t2, edge_pyramid[2], gt_pre2, out2, t3_encoder
                    )
                elif (self.use_ega_v4_high_encoder_mask_context
                        or self.use_ega_v4_high_encoder_full_width_mask):
                    t2 = self.ega_lite2(
                        t2, edge_pyramid[2], gt_pre2, t3_encoder
                    )
                elif (self.use_ega_v4_high_encoder_decoder_mask_context
                        or self.use_ega_v4_high_encoder_decoder_ln_dw_mask_context):
                    high_encoder_context2 = (
                        self._resize_high_encoder_mask_context(
                            t3_encoder, self.ega_high_encoder_project_e2,
                            t2.shape[2:]
                        )
                    )
                    t2 = self.ega_lite2(
                        t2, edge_pyramid[2], gt_pre2, out2,
                        high_encoder_context2
                    )
                else:
                    t2 = self.ega_lite2(
                        t2, edge_pyramid[2], gt_pre2, out2
                    )
            t2 = self.GAB2(
                t3, t2, out3 if self.use_decoder_context_gab else gt_pre2
            )
            gt_pre2 = F.interpolate(gt_pre2, scale_factor=4, mode ='bilinear', align_corners=True)
        else:
            t2 = (
                self.GAB2(t3, t2, out3)
                if self.use_decoder_context_gab else self.GAB2(t3, t2)
            )
        if (not self.use_ega_decoder_multidilation_fusion
                and not self.use_ega_split_replacement):
            out2 = torch.add(out2, t2) # b, c1, H/4, W/4
        
        out1 = F.gelu(F.interpolate(self.dbn5(self.decoder5(out2)),scale_factor=(2,2),mode ='bilinear',align_corners=True)) # b, c0, H/2, W/2
        if self.use_ega_decoder_multidilation_fusion:
            gt_pre1 = self.gt_conv5(out1)
            out1 = self.ega_decoder_fusion1(
                t1, edge_pyramid[1], gt_pre1, out1
            )
            out1 = self.dilated_decoder_fusion1(out1)
            gt_pre1 = F.interpolate(gt_pre1, scale_factor=2, mode ='bilinear', align_corners=True)
        elif self.use_ega_bridge_all_stages:
            gt_pre1 = self.gt_conv5(out1)
            t1 = self.ega_bridge1(ega_edge_feature, t1, gt_pre1)
            gt_pre1 = F.interpolate(
                gt_pre1, scale_factor=2, mode='bilinear', align_corners=True
            )
        elif self.use_ega_split_replacement:
            skip1 = self.ega_split1(t1, edge_pyramid[1], gt_pre2)
            out1 = torch.add(out1, skip1)
            gt_pre1 = self.gt_conv5(out1)
            gt_pre2 = F.interpolate(gt_pre2, scale_factor=4, mode='bilinear', align_corners=True)
            gt_pre1 = F.interpolate(gt_pre1, scale_factor=2, mode='bilinear', align_corners=True)
        elif self.gt_ds:
            gt_pre1 = self.gt_conv5(out1)
            if self.use_ega_v4_area_adaptive_residual_router:
                if coarse_router_logits is None:
                    raise RuntimeError(
                        'Area-adaptive E1 router did not receive E2 logits'
                    )
                t1 = self.area_adaptive_e1_router(
                    t1, coarse_router_logits
                )
            if self.use_ega_v2:
                t1 = self.ega_lite1(t1, edge_pyramid[1], gt_pre1)
            elif self.use_ega_v4_size_mask:
                if coarse_router_logits is None:
                    raise RuntimeError(
                        'Size-masked EGA did not receive E2 logits'
                    )
                t1 = self.ega_lite1(
                    t1, edge_pyramid[1], gt_pre1, out1, coarse_router_logits
                )
            elif self.use_ega_v4 and not self.use_ega_v4_e2_only:
                if self.use_ega_v4_four_cue_high_encoder_fusion:
                    t1 = self.ega_lite1(
                        t1, edge_pyramid[1], gt_pre1, out1, t2_encoder
                    )
                elif self.use_ega_v4_any_dual_context_mask_mixer:
                    t1 = self.ega_lite1(
                        t1, edge_pyramid[1], gt_pre1, out1, t2_encoder
                    )
                elif (self.use_ega_v4_high_encoder_mask_context
                        or self.use_ega_v4_high_encoder_full_width_mask):
                    t1 = self.ega_lite1(
                        t1, edge_pyramid[1], gt_pre1, t2_encoder
                    )
                elif (self.use_ega_v4_high_encoder_decoder_mask_context
                        or self.use_ega_v4_high_encoder_decoder_ln_dw_mask_context):
                    high_encoder_context1 = (
                        self._resize_high_encoder_mask_context(
                            t2_encoder, self.ega_high_encoder_project_e1,
                            t1.shape[2:]
                        )
                    )
                    t1 = self.ega_lite1(
                        t1, edge_pyramid[1], gt_pre1, out1,
                        high_encoder_context1
                    )
                else:
                    t1 = self.ega_lite1(
                        t1, edge_pyramid[1], gt_pre1, out1
                    )
            t1 = self.GAB1(
                t2, t1, out2 if self.use_decoder_context_gab else gt_pre1
            )
            gt_pre1 = F.interpolate(gt_pre1, scale_factor=2, mode ='bilinear', align_corners=True)
        else:
            t1 = (
                self.GAB1(t2, t1, out2)
                if self.use_decoder_context_gab else self.GAB1(t2, t1)
            )
        if (not self.use_ega_decoder_multidilation_fusion
                and not self.use_ega_split_replacement):
            out1 = torch.add(out1, t1) # b, c0, H/2, W/2
        
        out0 = F.interpolate(self.final(out1),scale_factor=(2,2),mode ='bilinear',align_corners=True) # b, num_class, H, W
        
        if self.gt_ds:
            return (torch.sigmoid(gt_pre5), torch.sigmoid(gt_pre4), torch.sigmoid(gt_pre3), torch.sigmoid(gt_pre2), torch.sigmoid(gt_pre1)), torch.sigmoid(out0)
        else:
            return torch.sigmoid(out0)
