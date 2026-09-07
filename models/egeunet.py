import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange

from timm.models.layers import trunc_normal_
import math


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


class region_edge_guided_gab(nn.Module):
    """GAB variant that gates local and contextual groups with predictions.

    Unlike the original GAB, the guidance maps are multiplicative residual
    gates rather than extra input channels.  The split sizes are computed
    explicitly so this module also works when ``dim_xl`` is not divisible by
    four.
    """
    def __init__(self, dim_xh, dim_xl, k_size=3, d_list=(1, 2, 5, 7),
                 alpha_edge=1.0, alpha_region=1.0):
        super().__init__()
        if len(d_list) != 4:
            raise ValueError('region_edge_guided_gab requires four dilation rates')
        self.pre_project = nn.Conv2d(dim_xh, dim_xl, 1)
        self.alpha_edge = alpha_edge
        self.alpha_region = alpha_region

        # torch.chunk uses these same nearly-even split sizes.
        base, remainder = divmod(dim_xl, 4)
        self.split_sizes = [base + (index < remainder) for index in range(4)]
        if min(self.split_sizes) <= 0:
            raise ValueError('dim_xl must be at least 4 for Region-Edge GAB')

        self.groups = nn.ModuleList()
        for group_size, dilation in zip(self.split_sizes, d_list):
            channels = group_size * 2
            padding = (k_size + (k_size - 1) * (dilation - 1)) // 2
            self.groups.append(nn.Sequential(
                LayerNorm(normalized_shape=channels, data_format='channels_first'),
                nn.Conv2d(channels, channels, kernel_size=k_size, stride=1,
                          padding=padding, dilation=dilation, groups=channels)
            ))
        self.tail_conv = nn.Sequential(
            LayerNorm(normalized_shape=dim_xl * 2, data_format='channels_first'),
            nn.Conv2d(dim_xl * 2, dim_xl, 1)
        )

    def forward(self, xh, xl, region_prev, edge_prev):
        xh = self.pre_project(xh)
        target_size = xl.shape[2:]
        xh = F.interpolate(xh, size=target_size, mode='bilinear', align_corners=True)
        region_prev = F.interpolate(region_prev, size=target_size, mode='bilinear', align_corners=True)
        edge_prev = F.interpolate(edge_prev, size=target_size, mode='bilinear', align_corners=True)

        xh_groups = torch.split(xh, self.split_sizes, dim=1)
        xl_groups = torch.split(xl, self.split_sizes, dim=1)
        outputs = []
        for index, (xh_group, xl_group, group) in enumerate(zip(xh_groups, xl_groups, self.groups)):
            feature = torch.cat((xh_group, xl_group), dim=1)
            guidance = edge_prev if index < 2 else region_prev
            alpha = self.alpha_edge if index < 2 else self.alpha_region
            outputs.append(group(feature * (1.0 + alpha * guidance)))
        return self.tail_conv(torch.cat(outputs, dim=1))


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



    
    

class EGEUNet(nn.Module):
    """EGE-UNet with optional Region-Edge Guided GAB ablations.

    ``baseline`` deliberately instantiates the exact original prediction
    heads, preserving state-dict keys and the legacy ``(deep_preds, out)``
    forward result.  Other modes return a dictionary consumed by
    :class:`RegionEdgeDeepSupervisionLoss`.
    """
    REGION_EDGE_MODES = {
        'baseline', 'aux_only', 'guided_no_consistency', 'guided_concat', 'full'
    }

    def __init__(self, num_classes=1, input_channels=3, c_list=[8,16,24,32,48,64],
                 bridge=True, gt_ds=True, region_edge_mode='baseline'):
        super().__init__()
        if region_edge_mode not in self.REGION_EDGE_MODES:
            raise ValueError(f'Unsupported region_edge_mode: {region_edge_mode}')
        self.bridge = bridge
        self.gt_ds = gt_ds
        self.region_edge_mode = region_edge_mode
        self.uses_region_edge = region_edge_mode != 'baseline'
        self.uses_guided_gab = region_edge_mode in {
            'guided_no_consistency', 'guided_concat', 'full'
        }
        self.uses_concat_seg = region_edge_mode in {'guided_concat', 'full'}
        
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
            Grouped_multi_axis_Hadamard_Product_Attention(c_list[4], c_list[5]),
        )

        if bridge:
            gab_type = region_edge_guided_gab if self.uses_guided_gab else group_aggregation_bridge
            self.GAB1 = gab_type(c_list[1], c_list[0])
            self.GAB2 = gab_type(c_list[2], c_list[1])
            self.GAB3 = gab_type(c_list[3], c_list[2])
            self.GAB4 = gab_type(c_list[4], c_list[3])
            self.GAB5 = gab_type(c_list[5], c_list[4])
            print('region_edge_guided_gab was used' if self.uses_guided_gab else 'group_aggregation_bridge was used')
        if gt_ds and not self.uses_region_edge:
            self.gt_conv1 = nn.Sequential(nn.Conv2d(c_list[4], 1, 1))
            self.gt_conv2 = nn.Sequential(nn.Conv2d(c_list[3], 1, 1))
            self.gt_conv3 = nn.Sequential(nn.Conv2d(c_list[2], 1, 1))
            self.gt_conv4 = nn.Sequential(nn.Conv2d(c_list[1], 1, 1))
            self.gt_conv5 = nn.Sequential(nn.Conv2d(c_list[0], 1, 1))
            print('gt deep supervision was used')
        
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

        if self.uses_region_edge:
            stage_channels = [c_list[4], c_list[3], c_list[2], c_list[1], c_list[0]]
            self.region_heads = nn.ModuleList(nn.Conv2d(channels, 1, 1) for channels in stage_channels)
            self.edge_heads = nn.ModuleList(nn.Conv2d(channels, 1, 1) for channels in stage_channels)
            seg_in_channels = [channels + 2 if self.uses_concat_seg else channels for channels in stage_channels]
            self.seg_heads = nn.ModuleList(nn.Conv2d(channels, 1, 1) for channels in seg_in_channels)
            self.final = nn.Conv2d(seg_in_channels[-1], num_classes, kernel_size=1)
            print(f'region-edge mode was used: {region_edge_mode}')
        else:
            self.final = nn.Conv2d(c_list[0], num_classes, kernel_size=1)

        self.apply(self._init_weights)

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

    def _encode(self, x):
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
        return t1, t2, t3, t4, t5, t6

    def _forward_baseline(self, x):
        t1, t2, t3, t4, t5, t6 = self._encode(x)
        out5 = F.gelu(self.dbn1(self.decoder1(t6))) # b, c4, H/32, W/32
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

    def _predict_stage(self, feature, stage_index):
        region = torch.sigmoid(self.region_heads[stage_index](feature))
        edge = torch.sigmoid(self.edge_heads[stage_index](feature))
        seg_feature = torch.cat((feature, region, edge), dim=1) if self.uses_concat_seg else feature
        seg = torch.sigmoid(self.seg_heads[stage_index](seg_feature))
        return region, edge, seg

    def _forward_region_edge(self, x):
        """Run the decoder, feeding only predictions (never labels) to GAB."""
        t1, t2, t3, t4, t5, t6 = self._encode(x)
        deep_region, deep_edge, deep_seg = [], [], []

        out5 = F.gelu(self.dbn1(self.decoder1(t6)))
        # The deepest stage needs an initial prediction before its skip fusion.
        seed_region, seed_edge, seed_seg = self._predict_stage(out5, 0)
        if self.bridge:
            if self.uses_guided_gab:
                t5 = self.GAB5(t6, t5, seed_region, seed_edge)
            else:
                # aux_only retains the original GAB mechanism and logit-like
                # segmentation guidance; use logit(seg) only for this legacy path.
                seed_logit = torch.logit(seed_seg.clamp(1e-6, 1 - 1e-6))
                t5 = self.GAB5(t6, t5, seed_logit)
        out5 = torch.add(out5, t5)
        region5, edge5, seg5 = self._predict_stage(out5, 0)
        deep_region.append(region5); deep_edge.append(edge5); deep_seg.append(seg5)

        out4 = F.gelu(F.interpolate(self.dbn2(self.decoder2(out5)), scale_factor=2, mode='bilinear', align_corners=True))
        if self.bridge:
            if self.uses_guided_gab:
                t4 = self.GAB4(out5, t4, region5, edge5)
            else:
                _, _, local_seg = self._predict_stage(out4, 1)
                t4 = self.GAB4(t5, t4, torch.logit(local_seg.clamp(1e-6, 1 - 1e-6)))
        out4 = torch.add(out4, t4)
        region4, edge4, seg4 = self._predict_stage(out4, 1)
        deep_region.append(region4); deep_edge.append(edge4); deep_seg.append(seg4)

        out3 = F.gelu(F.interpolate(self.dbn3(self.decoder3(out4)), scale_factor=2, mode='bilinear', align_corners=True))
        if self.bridge:
            if self.uses_guided_gab:
                t3 = self.GAB3(out4, t3, region4, edge4)
            else:
                _, _, local_seg = self._predict_stage(out3, 2)
                t3 = self.GAB3(t4, t3, torch.logit(local_seg.clamp(1e-6, 1 - 1e-6)))
        out3 = torch.add(out3, t3)
        region3, edge3, seg3 = self._predict_stage(out3, 2)
        deep_region.append(region3); deep_edge.append(edge3); deep_seg.append(seg3)

        out2 = F.gelu(F.interpolate(self.dbn4(self.decoder4(out3)), scale_factor=2, mode='bilinear', align_corners=True))
        if self.bridge:
            if self.uses_guided_gab:
                t2 = self.GAB2(out3, t2, region3, edge3)
            else:
                _, _, local_seg = self._predict_stage(out2, 3)
                t2 = self.GAB2(t3, t2, torch.logit(local_seg.clamp(1e-6, 1 - 1e-6)))
        out2 = torch.add(out2, t2)
        region2, edge2, seg2 = self._predict_stage(out2, 3)
        deep_region.append(region2); deep_edge.append(edge2); deep_seg.append(seg2)

        out1 = F.gelu(F.interpolate(self.dbn5(self.decoder5(out2)), scale_factor=2, mode='bilinear', align_corners=True))
        if self.bridge:
            if self.uses_guided_gab:
                t1 = self.GAB1(out2, t1, region2, edge2)
            else:
                _, _, local_seg = self._predict_stage(out1, 4)
                t1 = self.GAB1(t2, t1, torch.logit(local_seg.clamp(1e-6, 1 - 1e-6)))
        out1 = torch.add(out1, t1)
        region1, edge1, seg1 = self._predict_stage(out1, 4)
        deep_region.append(region1); deep_edge.append(edge1); deep_seg.append(seg1)

        final_feature = torch.cat((out1, region1, edge1), dim=1) if self.uses_concat_seg else out1
        out0 = F.interpolate(self.final(final_feature), scale_factor=2, mode='bilinear', align_corners=True)
        return {
            'deep_seg': tuple(deep_seg),
            'region': tuple(deep_region),
            'edge': tuple(deep_edge),
            'out': torch.sigmoid(out0),
        }

    def forward(self, x):
        if not self.uses_region_edge:
            return self._forward_baseline(x)
        return self._forward_region_edge(x)
