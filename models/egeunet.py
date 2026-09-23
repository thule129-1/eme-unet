import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange

from timm.models.layers import trunc_normal_
import math

try:
    from mamba_ssm import Mamba
except ImportError as error:
    Mamba = None
    _MAMBA_IMPORT_ERROR = error


class DepthWiseConv2d(nn.Module):
    def __init__(self, dim_in, dim_out, kernel_size=3, padding=1, stride=1, dilation=1):
        super().__init__()
        
        self.conv1 = nn.Conv2d(dim_in, dim_in, kernel_size=kernel_size, padding=padding, 
                      stride=stride, dilation=dilation, groups=dim_in)
        self.norm_layer = nn.GroupNorm(4, dim_in)
        self.conv2 = nn.Conv2d(dim_in, dim_out, kernel_size=1)

    def forward(self, x):
        return self.conv2(self.norm_layer(self.conv1(x)))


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
    

class group_aggregation_bridge(nn.Module):
    def __init__(self, dim_xh, dim_xl, k_size=3, d_list=[1,2,5,7]):
        super().__init__()
        self.pre_project = nn.Conv2d(dim_xh, dim_xl, 1)
        group_size = dim_xl // 2
        self.g0 = nn.Sequential(
            LayerNorm(normalized_shape=group_size+1, data_format='channels_first'),
            nn.Conv2d(group_size + 1, group_size + 1, kernel_size=3, stride=1, 
                      padding=(k_size+(k_size-1)*(d_list[0]-1))//2, 
                      dilation=d_list[0], groups=group_size + 1)
        )
        self.g1 = nn.Sequential(
            LayerNorm(normalized_shape=group_size+1, data_format='channels_first'),
            nn.Conv2d(group_size + 1, group_size + 1, kernel_size=3, stride=1, 
                      padding=(k_size+(k_size-1)*(d_list[1]-1))//2, 
                      dilation=d_list[1], groups=group_size + 1)
        )
        self.g2 = nn.Sequential(
            LayerNorm(normalized_shape=group_size+1, data_format='channels_first'),
            nn.Conv2d(group_size + 1, group_size + 1, kernel_size=3, stride=1, 
                      padding=(k_size+(k_size-1)*(d_list[2]-1))//2, 
                      dilation=d_list[2], groups=group_size + 1)
        )
        self.g3 = nn.Sequential(
            LayerNorm(normalized_shape=group_size+1, data_format='channels_first'),
            nn.Conv2d(group_size + 1, group_size + 1, kernel_size=3, stride=1, 
                      padding=(k_size+(k_size-1)*(d_list[3]-1))//2, 
                      dilation=d_list[3], groups=group_size + 1)
        )
        self.tail_conv = nn.Sequential(
            LayerNorm(normalized_shape=dim_xl * 2 + 4, data_format='channels_first'),
            nn.Conv2d(dim_xl * 2 + 4, dim_xl, 1)
        )
    def forward(self, xh, xl, mask):
        xh = self.pre_project(xh)
        xh = F.interpolate(xh, size=[xl.size(2), xl.size(3)], mode ='bilinear', align_corners=True)
        xh = torch.chunk(xh, 4, dim=1)
        xl = torch.chunk(xl, 4, dim=1)
        x0 = self.g0(torch.cat((xh[0], xl[0], mask), dim=1))
        x1 = self.g1(torch.cat((xh[1], xl[1], mask), dim=1))
        x2 = self.g2(torch.cat((xh[2], xl[2], mask), dim=1))
        x3 = self.g3(torch.cat((xh[3], xl[3], mask), dim=1))
        x = torch.cat((x0,x1,x2,x3), dim=1)
        x = self.tail_conv(x)
        return x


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


def clockwise_spiral_indices(height, width, device=None):
    """Return flat row-major indices in clockwise, outside-to-inside order."""
    if height <= 0 or width <= 0:
        raise ValueError("height and width must both be positive")

    indices = []
    top, bottom = 0, height - 1
    left, right = 0, width - 1
    while top <= bottom and left <= right:
        for column in range(left, right + 1):
            indices.append(top * width + column)
        top += 1

        for row in range(top, bottom + 1):
            indices.append(row * width + right)
        right -= 1

        if top <= bottom:
            for column in range(right, left - 1, -1):
                indices.append(bottom * width + column)
            bottom -= 1

        if left <= right:
            for row in range(bottom, top - 1, -1):
                indices.append(row * width + left)
            left += 1

    return torch.tensor(indices, dtype=torch.long, device=device)


class SharedSpiralMambaPxy(nn.Module):
    def __init__(self, dim_in, dim_out, p_h=8, p_w=8,
                 d_state=16, d_conv=4, expand=2):
        super().__init__()
        if dim_in % 4 != 0:
            raise ValueError(f"dim_in must be divisible by 4, got {dim_in}")
        if Mamba is None:
            raise ImportError(
                "SharedSpiralMambaPxy requires mamba_ssm. Install the "
                "mamba-ssm package built for the active PyTorch/CUDA environment."
            ) from _MAMBA_IMPORT_ERROR

        self.input_dim = dim_in
        self.output_dim = dim_out
        self.group_dim = dim_in // 4

        # As in PVMLayer, this LayerNorm is shared by the pre- and post-group stages.
        self.norm = nn.LayerNorm(dim_in)
        self.shared_mamba = Mamba(
            d_model=self.group_dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.skip_scale = nn.Parameter(torch.ones(1))

        self.pxy = nn.Parameter(torch.ones(1, self.group_dim, p_h, p_w))
        self.alpha = nn.Parameter(torch.zeros(1))
        self.proj = nn.Linear(dim_in, dim_out)

        # Dynamic, non-persistent buffers avoid rebuilding/copying indices every forward.
        self.register_buffer("_spiral_order", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("_inverse_spiral_order", torch.empty(0, dtype=torch.long), persistent=False)
        self._spiral_size = None

    def _get_spiral_orders(self, height, width, device):
        spatial_size = (height, width)
        if (self._spiral_size != spatial_size
                or self._spiral_order.device != device):
            order = clockwise_spiral_indices(height, width, device=device)
            inverse_order = torch.empty_like(order)
            inverse_order[order] = torch.arange(order.numel(), device=device)
            self._spiral_order = order
            self._inverse_spiral_order = inverse_order
            self._spiral_size = spatial_size
        return self._spiral_order, self._inverse_spiral_order

    @staticmethod
    def _spiral_serialize(group, order):
        batch, channels, height, width = group.shape
        return group.reshape(batch, channels, height * width).index_select(
            2, order
        ).transpose(1, 2)

    @staticmethod
    def _inverse_spiral(sequence, inverse_order, height, width):
        batch, _, channels = sequence.shape
        return sequence.index_select(1, inverse_order).transpose(1, 2).reshape(
            batch, channels, height, width
        )

    def forward(self, x):
        if x.dtype == torch.float16:
            x = x.float()

        batch, channels, height, width = x.shape
        if channels != self.input_dim:
            raise ValueError(
                f"expected {self.input_dim} input channels, got {channels}"
            )

        # LayerNorm operates on Cin in the channels-last [B, HW, Cin] layout.
        x_sequence = x.reshape(batch, channels, height * width).transpose(1, 2)
        x_normalized = self.norm(x_sequence)
        x_normalized = x_normalized.transpose(1, 2).reshape(
            batch, channels, height, width
        )
        groups = torch.chunk(x_normalized, 4, dim=1)
        order, inverse_order = self._get_spiral_orders(height, width, x.device)

        mamba_groups = []
        for group in groups[:3]:
            spiral_sequence = self._spiral_serialize(group, order)
            # All three calls use this module's one shared Mamba parameter set.
            output_sequence = (
                self.shared_mamba(spiral_sequence)
                + self.skip_scale * spiral_sequence
            )
            mamba_groups.append(
                self._inverse_spiral(output_sequence, inverse_order, height, width)
            )

        spatial_prior = F.interpolate(
            self.pxy,
            size=(height, width),
            mode='bilinear',
            align_corners=True,
        )
        spatial_group = groups[3] + self.alpha * (groups[3] * spatial_prior)

        fused = torch.cat([*mamba_groups, spatial_group], dim=1)
        fused = fused.reshape(batch, channels, height * width).transpose(1, 2)
        fused = self.norm(fused)
        fused = self.proj(fused)
        return fused.transpose(1, 2).reshape(
            batch, self.output_dim, height, width
        )


class PVMLayer(nn.Module):
    """Original four-way Parallel Vision Mamba layer from UltraLight VM-UNet."""

    def __init__(self, input_dim, output_dim, d_state=16, d_conv=4, expand=2):
        super().__init__()
        if input_dim % 4 != 0:
            raise ValueError(f"input_dim must be divisible by 4, got {input_dim}")
        if Mamba is None:
            raise ImportError(
                "PVMLayer requires mamba_ssm. Install the mamba-ssm package "
                "built for the active PyTorch/CUDA environment."
            ) from _MAMBA_IMPORT_ERROR

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.norm = nn.LayerNorm(input_dim)
        self.mamba = Mamba(
            d_model=input_dim // 4,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.proj = nn.Linear(input_dim, output_dim)
        self.skip_scale = nn.Parameter(torch.ones(1))

    def forward(self, x):
        if x.dtype == torch.float16:
            x = x.float()

        batch, channels = x.shape[:2]
        if channels != self.input_dim:
            raise ValueError(
                f"expected {self.input_dim} input channels, got {channels}"
            )

        image_dims = x.shape[2:]
        token_count = image_dims.numel()
        sequence = x.reshape(batch, channels, token_count).transpose(-1, -2)
        normalized = self.norm(sequence)
        groups = torch.chunk(normalized, 4, dim=2)
        processed = [
            self.mamba(group) + self.skip_scale * group
            for group in groups
        ]
        fused = self.norm(torch.cat(processed, dim=2))
        projected = self.proj(fused)
        return projected.transpose(-1, -2).reshape(
            batch, self.output_dim, *image_dims
        )


class EGEUNet(nn.Module):
    
    def __init__(self, num_classes=1, input_channels=3,
                 c_list=[8,16,24,32,48,64], bridge=True, gt_ds=True,
                 use_bottleneck_pvm=False):
        super().__init__()

        self.bridge = bridge
        self.gt_ds = gt_ds
        self.use_bottleneck_pvm = use_bottleneck_pvm
        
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
            Grouped_multi_axis_Hadamard_Product_Attention(c_list[2], c_list[3]),
        )
        self.encoder5 = nn.Sequential(
            Grouped_multi_axis_Hadamard_Product_Attention(c_list[3], c_list[4]),
        )
        self.encoder6 = nn.Sequential(
            PVMLayer(c_list[4], c_list[5])
            if use_bottleneck_pvm else
            Grouped_multi_axis_Hadamard_Product_Attention(c_list[4], c_list[5]),
        )

        if bridge: 
            self.GAB1 = group_aggregation_bridge(c_list[1], c_list[0])
            self.GAB2 = group_aggregation_bridge(c_list[2], c_list[1])
            self.GAB3 = group_aggregation_bridge(c_list[3], c_list[2])
            self.GAB4 = group_aggregation_bridge(c_list[4], c_list[3])
            self.GAB5 = group_aggregation_bridge(c_list[5], c_list[4])
            print('group_aggregation_bridge was used')
        if gt_ds:
            self.gt_conv1 = nn.Sequential(nn.Conv2d(c_list[4], 1, 1))
            self.gt_conv2 = nn.Sequential(nn.Conv2d(c_list[3], 1, 1))
            self.gt_conv3 = nn.Sequential(nn.Conv2d(c_list[2], 1, 1))
            self.gt_conv4 = nn.Sequential(nn.Conv2d(c_list[1], 1, 1))
            self.gt_conv5 = nn.Sequential(nn.Conv2d(c_list[0], 1, 1))
            print('gt deep supervision was used')
        
        self.decoder1 = nn.Sequential(
            PVMLayer(c_list[5], c_list[4])
            if use_bottleneck_pvm else
            Grouped_multi_axis_Hadamard_Product_Attention(c_list[5], c_list[4]),
        )
        self.decoder2 = nn.Sequential(
            Grouped_multi_axis_Hadamard_Product_Attention(c_list[4], c_list[3]),
        )
        self.decoder3 = nn.Sequential(
            Grouped_multi_axis_Hadamard_Product_Attention(c_list[3], c_list[2]),
        )
        if use_bottleneck_pvm:
            print('original PVM was used at encoder6 and decoder1')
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

        # Preserve Mamba's specialized internal initialization (notably dt_proj).
        # mamba-ssm 2.x sets these values internally, so applying EGE-UNet's
        # generic Linear/Conv initializer inside Mamba would corrupt them.
        mamba_prefixes = ()
        if Mamba is not None:
            mamba_prefixes = tuple(
                module_name
                for module_name, module in self.named_modules()
                if isinstance(module, Mamba)
            )
        for module_name, module in self.named_modules():
            inside_mamba = any(
                module_name == prefix or module_name.startswith(prefix + '.')
                for prefix in mamba_prefixes
            )
            if not inside_mamba:
                self._init_weights(module)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Conv1d):
                n = m.kernel_size[0] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        
        out = F.gelu(F.max_pool2d(self.ebn1(self.encoder1(x)),2,2))
        t1 = out # b, c0, H/2, W/2

        out = F.gelu(F.max_pool2d(self.ebn2(self.encoder2(out)),2,2))
        t2 = out # b, c1, H/4, W/4 

        out = F.gelu(F.max_pool2d(self.ebn3(self.encoder3(out)),2,2))
        t3 = out # b, c2, H/8, W/8
        
        out = F.gelu(F.max_pool2d(self.ebn4(self.encoder4(out)),2,2))
        t4 = out # b, c3, H/16, W/16
        
        out = F.gelu(F.max_pool2d(self.ebn5(self.encoder5(out)),2,2))
        t5 = out # b, c4, H/32, W/32
        
        out = F.gelu(self.encoder6(out)) # b, c5, H/32, W/32
        t6 = out
        
        out5 = F.gelu(self.dbn1(self.decoder1(out))) # b, c4, H/32, W/32
        if self.gt_ds: 
            gt_pre5 = self.gt_conv1(out5)
            t5 = self.GAB5(t6, t5, gt_pre5)
            gt_pre5 = F.interpolate(gt_pre5, scale_factor=32, mode ='bilinear', align_corners=True)
        else: t5 = self.GAB5(t6, t5)
        out5 = torch.add(out5, t5) # b, c4, H/32, W/32
        
        out4 = F.gelu(F.interpolate(self.dbn2(self.decoder2(out5)),scale_factor=(2,2),mode ='bilinear',align_corners=True)) # b, c3, H/16, W/16
        if self.gt_ds: 
            gt_pre4 = self.gt_conv2(out4)
            t4 = self.GAB4(t5, t4, gt_pre4)
            gt_pre4 = F.interpolate(gt_pre4, scale_factor=16, mode ='bilinear', align_corners=True)
        else:t4 = self.GAB4(t5, t4)
        out4 = torch.add(out4, t4) # b, c3, H/16, W/16
        
        out3 = F.gelu(F.interpolate(self.dbn3(self.decoder3(out4)),scale_factor=(2,2),mode ='bilinear',align_corners=True)) # b, c2, H/8, W/8
        if self.gt_ds: 
            gt_pre3 = self.gt_conv3(out3)
            t3 = self.GAB3(t4, t3, gt_pre3)
            gt_pre3 = F.interpolate(gt_pre3, scale_factor=8, mode ='bilinear', align_corners=True)
        else: t3 = self.GAB3(t4, t3)
        out3 = torch.add(out3, t3) # b, c2, H/8, W/8
        
        out2 = F.gelu(F.interpolate(self.dbn4(self.decoder4(out3)),scale_factor=(2,2),mode ='bilinear',align_corners=True)) # b, c1, H/4, W/4
        if self.gt_ds: 
            gt_pre2 = self.gt_conv4(out2)
            t2 = self.GAB2(t3, t2, gt_pre2)
            gt_pre2 = F.interpolate(gt_pre2, scale_factor=4, mode ='bilinear', align_corners=True)
        else: t2 = self.GAB2(t3, t2)
        out2 = torch.add(out2, t2) # b, c1, H/4, W/4 
        
        out1 = F.gelu(F.interpolate(self.dbn5(self.decoder5(out2)),scale_factor=(2,2),mode ='bilinear',align_corners=True)) # b, c0, H/2, W/2
        if self.gt_ds: 
            gt_pre1 = self.gt_conv5(out1)
            t1 = self.GAB1(t2, t1, gt_pre1)
            gt_pre1 = F.interpolate(gt_pre1, scale_factor=2, mode ='bilinear', align_corners=True)
        else: t1 = self.GAB1(t2, t1)
        out1 = torch.add(out1, t1) # b, c0, H/2, W/2
        
        out0 = F.interpolate(self.final(out1),scale_factor=(2,2),mode ='bilinear',align_corners=True) # b, num_class, H, W
        
        if self.gt_ds:
            return (torch.sigmoid(gt_pre5), torch.sigmoid(gt_pre4), torch.sigmoid(gt_pre3), torch.sigmoid(gt_pre2), torch.sigmoid(gt_pre1)), torch.sigmoid(out0)
        else:
            return torch.sigmoid(out0)
