"""EME-UNet: the EGE-UNet baseline and the selected STAR variant.

Two configurations are supported:

* Baseline (all ``use_*`` flags ``False``): the original EGE-UNet with the
  paper's Grouped multi-axis Hadamard Product Attention (GHPA) and Group
  Aggregation Bridges (GAB).
* STAR (``use_four_group_ema_ghpa``, ``use_four_group_ema_ghpa_residual_gates``,
  ``use_ega_v4`` and ``use_ega_v4_channelwise_alpha`` all ``True``): the six
  GHPA blocks become four-group residual EMA blocks, and the E1/E2 skip
  connections are refined by decoder-conditioned edge-guided attention with a
  channel-wise residual alpha.

Reference and ablation switches (all default to the baseline/STAR behaviour):

* ``use_ghpa_blocks=False``: the six GHPA positions are plain 3x3 convolutions.
* ``use_gab=False``: the group aggregation bridges are removed and the raw
  encoder skip is added (the plain U-Net skip).  Incompatible with EGA.
* ``use_four_group_ema_ghpa_no_residual_gate=True`` (EMA on, residual-gate flag
  off): the EMA block returns ``x * mask`` instead of ``x + alpha * (x * mask)``.
* ``use_ega_v4_direct_skip_value=True``: EGA residual value is the skip itself
  (``x``) instead of ``value_project(x)``.
* ``use_ega_v4_no_decoder_context=True``: the EGA mask is built from the edge
  and boundary cues only (no decoder-feature projection).

``MODEL_PRESETS`` at the end of this file names the configurations used by
``train.py --model``: the baseline, the STAR parts, the plain U-Net ladder of
ablation table A and the "STAR with one detail removed" runs of table D.
All other experimental variants were removed.  Their code remains in git
history (see the commit that introduced this file).
"""

import math

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.transforms.functional import rgb_to_grayscale

from timm.layers import trunc_normal_


# --------------------------------------------------------------------------
# Laplacian edge helpers (used by EGA)
# --------------------------------------------------------------------------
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
    """Upsample by two with the Gaussian reconstruction filter.

    (B, C, H, W) -> (B, C, 2H, 2W). Step 1 inserts zeros between pixels, step 2
    smooths the result with a Gaussian so the zeros become interpolated values.

    Example for one 2x3 channel; step 1 gives a 4x6 map (step 2 then fills the
    zeros with smooth values, keeping the 4x6 shape):
        [[1, 2, 3],        [[1, 0, 2, 0, 3, 0],
         [4, 5, 6]]   ->    [0, 0, 0, 0, 0, 0],
                            [4, 0, 5, 0, 6, 0],
                            [0, 0, 0, 0, 0, 0]]
    """
    batch, num_channels, height, width = x.shape
    # Zero insertion: put each input pixel at an even (row, col) position of
    # a map twice as large; every other position stays 0.
    upsampled = x.new_zeros(batch, num_channels, height * 2, width * 2)
    upsampled[:, :, ::2, ::2] = x
    # The Gaussian fills in the zeros; x4 compensates for the 3/4 zeros.
    return conv_gauss(
        upsampled, 4 * gauss_kernel(channels, x.device, x.dtype)
    )


def make_laplace(img, channels):
    """Extract the high-frequency Laplacian band of an image tensor."""
    filtered = conv_gauss(img, gauss_kernel(channels, img.device, img.dtype))
    down = filtered[:, :, ::2, ::2]
    up = _laplace_upsample(down, channels)
    if up.shape[2:] != img.shape[2:]:
        up = F.interpolate(up, size=img.shape[2:])
    return img - up


def make_base_laplace_pyramid(img, level, channels):
    """Downsample one input-image edge band for every EGA scale."""
    if level < 0:
        raise ValueError('level must be non-negative')
    current = make_laplace(img, channels)
    pyramid = [current]
    for _ in range(level):
        current = F.avg_pool2d(current, kernel_size=2, stride=2)
        pyramid.append(current)
    return pyramid


# --------------------------------------------------------------------------
# Original EGE-UNet building blocks
# --------------------------------------------------------------------------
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
    """Group Aggregation Bridge (GAB) from the EGE-UNet paper."""

    def __init__(self, dim_xh, dim_xl, k_size=3, d_list=(1, 2, 5, 7)):
        super().__init__()
        if len(d_list) != 4:
            raise ValueError(f"d_list must contain four dilations, got {d_list}")
        self.pre_project = nn.Conv2d(dim_xh, dim_xl, 1)
        group_size = dim_xl // 2
        branch_channels = group_size + 1

        def branch(dilation):
            return nn.Sequential(
                LayerNorm(normalized_shape=branch_channels,
                          data_format='channels_first'),
                nn.Conv2d(branch_channels, branch_channels, kernel_size=3,
                          stride=1,
                          padding=(k_size + (k_size - 1) * (dilation - 1)) // 2,
                          dilation=dilation, groups=branch_channels)
            )

        self.g0 = branch(d_list[0])
        self.g1 = branch(d_list[1])
        self.g2 = branch(d_list[2])
        self.g3 = branch(d_list[3])
        self.tail_conv = nn.Sequential(
            LayerNorm(normalized_shape=dim_xl * 2 + 4,
                      data_format='channels_first'),
            nn.Conv2d(dim_xl * 2 + 4, dim_xl, 1)
        )

    def forward(self, xh, xl, mask):
        xh = self.pre_project(xh)
        xh = F.interpolate(xh, size=[xl.size(2), xl.size(3)],
                           mode='bilinear', align_corners=True)
        xh = torch.chunk(xh, 4, dim=1)
        xl = torch.chunk(xl, 4, dim=1)
        x0 = self.g0(torch.cat((xh[0], xl[0], mask), dim=1))
        x1 = self.g1(torch.cat((xh[1], xl[1], mask), dim=1))
        x2 = self.g2(torch.cat((xh[2], xl[2], mask), dim=1))
        x3 = self.g3(torch.cat((xh[3], xl[3], mask), dim=1))
        x = torch.cat((x0, x1, x2, x3), dim=1)
        return self.tail_conv(x)


class Grouped_multi_axis_Hadamard_Product_Attention(nn.Module):
    """Grouped multi-axis Hadamard Product Attention (GHPA) from the paper."""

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


# --------------------------------------------------------------------------
# STAR: four-group residual EMA replacement for GHPA
# --------------------------------------------------------------------------
class FourGroupEMAGHPA(nn.Module):
    """Four-group residual EMA block that preserves GHPA's output fusion.

    The input is split into four channel groups as in GHPA.  Each group
    builds an input-adaptive spatial mask from two paths: coordinate gates
    (a pooled-axis path) and a pointwise -> GELU -> depthwise-3x3 local path.
    The cross-spatial interaction of the two paths gives the mask, which
    reweights the group through a zero-initialised channel-wise residual
    alpha:  ``y_i = x_i + alpha_i * (x_i * mask_i)``.  The groups are then
    concatenated, normalised and fused by GHPA's depthwise -> GELU ->
    pointwise projection.

    With ``residual_gate=False`` (ablation) the residual and its alpha are
    dropped and each group is simply reweighted: ``y_i = x_i * mask_i``.
    """

    NUM_GROUPS = 4

    def __init__(self, dim_in, dim_out, residual_gate=True,
                 local_feature=False, local_feature_dw_first=False):
        super().__init__()
        if dim_in % self.NUM_GROUPS != 0:
            raise ValueError(
                f'dim_in must be divisible by {self.NUM_GROUPS}, got {dim_in}'
            )
        if local_feature and not residual_gate:
            raise ValueError('local_feature needs residual_gate=True')
        if local_feature_dw_first and not local_feature:
            raise ValueError('local_feature_dw_first needs local_feature=True')
        self.local_feature_dw_first = local_feature_dw_first
        groups = self.NUM_GROUPS
        group_channels = dim_in // groups
        self.num_groups = groups
        self.residual_gate = residual_gate
        self.local_feature = local_feature
        if residual_gate:
            # alpha[i] belongs to EMA group i and starts at the exact identity.
            self.residual_alpha = nn.Parameter(
                torch.zeros(groups, group_channels, 1, 1)
            )
        if local_feature:
            # beta[i] scales the local branch (pointwise -> GELU -> depthwise
            # 3x3) output of group i; zero-initialised, so the block starts
            # as the same identity as without the feature path.
            self.local_beta = nn.Parameter(
                torch.zeros(groups, group_channels, 1, 1)
            )
        self.norm1 = LayerNorm(dim_in, eps=1e-6, data_format='channels_first')
        self.coordinate_convs = nn.ModuleList([
            nn.Conv2d(group_channels, group_channels, kernel_size=1)
            for _ in range(groups)
        ])
        self.local_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(group_channels, group_channels, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(group_channels, group_channels, kernel_size=3,
                          padding=1, groups=group_channels),
            )
            for _ in range(groups)
        ])
        # GroupNorm(d, d) is the normalisation used by the official EMA code.
        self.ema_norms = nn.ModuleList([
            nn.GroupNorm(group_channels, group_channels)
            for _ in range(groups)
        ])
        self.norm2 = LayerNorm(dim_in, eps=1e-6, data_format='channels_first')
        self.ldw = nn.Sequential(
            nn.Conv2d(dim_in, dim_in, kernel_size=3, padding=1,
                      groups=dim_in),
            nn.GELU(),
            nn.Conv2d(dim_in, dim_out, kernel_size=1),
        )
        if local_feature_dw_first:
            # Separate feature branch per group (not shared with the mask):
            # depthwise 3x3 -> GELU -> pointwise, the reverse of local_convs.
            # Built last so every other weight keeps STAR's initial values.
            self.feature_convs = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(group_channels, group_channels, kernel_size=3,
                              padding=1, groups=group_channels),
                    nn.GELU(),
                    nn.Conv2d(group_channels, group_channels, kernel_size=1),
                )
                for _ in range(groups)
            ])

    @staticmethod
    def _ema_mask(x, coordinate_conv, local_conv, ema_norm):
        batch, channels, height, width = x.shape

        # Directional global pooling and the EMA coordinate branch.
        x_h = x.mean(dim=3, keepdim=True)                 # B, Cg, H, 1
        x_w = x.mean(dim=2, keepdim=True).transpose(2, 3) # B, Cg, W, 1
        hw = coordinate_conv(torch.cat((x_h, x_w), dim=2))
        gate_h, gate_w = torch.split(hw, (height, width), dim=2)
        x1 = ema_norm(
            x * gate_h.sigmoid() * gate_w.transpose(2, 3).sigmoid()
        )

        # Lightweight local branch replacing EMA's dense 3x3 convolution.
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
        return (interaction_1 + interaction_2).sigmoid(), x2

    def forward(self, x):
        groups = torch.chunk(self.norm1(x), self.num_groups, dim=1)
        reweighted_groups = []
        for index, group in enumerate(groups):
            mask, local_feature = self._ema_mask(
                group, self.coordinate_convs[index], self.local_convs[index],
                self.ema_norms[index],
            )
            masked_group = group * mask
            if self.residual_gate:
                masked_group = group + self.residual_alpha[index] * masked_group
            if self.local_feature:
                if self.local_feature_dw_first:
                    local_feature = self.feature_convs[index](group)
                # Otherwise reuse the local branch already computed for the mask.
                masked_group = (
                    masked_group + self.local_beta[index] * local_feature
                )
            reweighted_groups.append(masked_group)
        fused = self.norm2(torch.cat(reweighted_groups, dim=1))
        return self.ldw(fused)


# --------------------------------------------------------------------------
# EGA v4: decoder-conditioned edge/boundary agreement gate
# --------------------------------------------------------------------------
class EGAAgreement(nn.Module):
    """Decoder-conditioned edge/boundary agreement gate used by EGA v4.

    Ablation switches: ``direct_skip_value`` uses the skip ``x`` itself as the
    residual value (no 1x1 ``value_project``); ``use_decoder_context=False``
    builds the mask from the edge and boundary cues only, so the decoder
    feature is not used (the predicted boundary still comes from ``pred``).
    """

    def __init__(self, channels, hidden_channels=None, eps=1e-6,
                 channelwise_alpha=True, direct_skip_value=False,
                 use_decoder_context=True):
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
        self.direct_skip_value = direct_skip_value
        self.use_decoder_context = use_decoder_context
        if use_decoder_context:
            self.decoder_project = nn.Conv2d(
                channels, hidden_channels, kernel_size=1
            )
        fusion_in = (hidden_channels if use_decoder_context else 0) + 2
        self.mask_fusion = nn.Conv2d(fusion_in, hidden_channels, kernel_size=1)
        self.mask_refine = nn.Conv2d(hidden_channels, 1, kernel_size=3, padding=1)
        if not direct_skip_value:
            self.value_project = nn.Conv2d(channels, channels, kernel_size=1)
        # The EGA residual begins as an exact identity on the encoder skip.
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
            raise ValueError('EGAAgreement expects four-dimensional tensors')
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
        if edge_feature.shape[2:] != x.shape[2:]:
            raise ValueError(
                'EGAAgreement edge_feature must match encoder feature size, '
                f'got {tuple(edge_feature.shape[2:])} vs {tuple(x.shape[2:])}'
            )
        if any(tensor.device != x.device for tensor in tensors.values()):
            raise ValueError('EGAAgreement inputs must be on the same device')
        if any(tensor.dtype != x.dtype for tensor in tensors.values()):
            raise ValueError('EGAAgreement inputs must have the same dtype')

        pred_prob = torch.sigmoid(pred.detach())
        boundary_map = make_laplace(pred_prob, 1)
        edge_attention = self._normalize_spatial(torch.abs(edge_feature))
        boundary_attention = self._normalize_spatial(torch.abs(boundary_map))
        cues = [edge_attention, boundary_attention]
        if self.use_decoder_context:
            cues.append(self.decoder_project(decoder_feature))
        mask_input = torch.cat(cues, dim=1)
        agreement_mask = torch.sigmoid(
            self.mask_refine(F.gelu(self.mask_fusion(mask_input)))
        )
        residual_value = x if self.direct_skip_value else self.value_project(x)
        return x + self.alpha * agreement_mask * residual_value


# --------------------------------------------------------------------------
# EME-UNet
# --------------------------------------------------------------------------
class EMEUNet(nn.Module):
    """EME-UNet: EGE-UNet (baseline) or the STAR variant, selected by the ``use_*`` flags.

    STAR needs all of ``use_four_group_ema_ghpa``,
    ``use_four_group_ema_ghpa_residual_gates``, ``use_ega_v4`` and
    ``use_ega_v4_channelwise_alpha``.  The flags are kept (rather than a
    single switch) so that the ``model_config`` recorded in the logs of
    earlier STAR runs still builds the same network.

    The EMA flag and the residual-gate flag must be enabled together; the
    no-gate ablation must be requested explicitly with
    ``use_four_group_ema_ghpa_no_residual_gate=True`` (EMA on, gates off), so a
    STAR config that merely forgot the gate flag still fails loudly.
    """

    def __init__(self, num_classes=1, input_channels=3,
                 c_list=(8, 16, 24, 32, 48, 64),
                 bridge=True, gt_ds=True,
                 use_four_group_ema_ghpa=False,
                 use_four_group_ema_ghpa_residual_gates=False,
                 use_ega_v4=False,
                 use_ega_v4_channelwise_alpha=False,
                 use_ega_v4_direct_skip_value=False,
                 use_ega_v4_no_decoder_context=False,
                 use_four_group_ema_ghpa_no_residual_gate=False,
                 use_four_group_ema_ghpa_local_feature=False,
                 use_four_group_ema_ghpa_local_feature_dw_first=False,
                 use_ghpa_blocks=True,
                 use_gab=True):
        super().__init__()
        c_list = list(c_list)
        if use_four_group_ema_ghpa_local_feature and not (
                use_four_group_ema_ghpa
                and use_four_group_ema_ghpa_residual_gates):
            raise ValueError(
                'use_four_group_ema_ghpa_local_feature needs '
                'use_four_group_ema_ghpa and its residual gates'
            )
        if not bridge:
            raise ValueError('EMEUNet requires bridge=True')
        if not gt_ds:
            # The GAB needs the deep-supervision mask as input.
            raise ValueError('EMEUNet requires gt_ds=True')
        if use_four_group_ema_ghpa_no_residual_gate:
            if (not use_four_group_ema_ghpa
                    or use_four_group_ema_ghpa_residual_gates):
                raise ValueError(
                    'use_four_group_ema_ghpa_no_residual_gate needs '
                    'use_four_group_ema_ghpa=True and '
                    'use_four_group_ema_ghpa_residual_gates=False'
                )
        elif use_four_group_ema_ghpa != use_four_group_ema_ghpa_residual_gates:
            raise ValueError(
                'use_four_group_ema_ghpa and '
                'use_four_group_ema_ghpa_residual_gates must be enabled '
                'together'
            )
        if use_four_group_ema_ghpa and not use_ghpa_blocks:
            raise ValueError(
                'use_four_group_ema_ghpa needs use_ghpa_blocks=True'
            )
        if use_ega_v4 and not use_gab:
            raise ValueError('use_ega_v4 needs use_gab=True')
        if (use_ega_v4_direct_skip_value
                or use_ega_v4_no_decoder_context) and not use_ega_v4:
            raise ValueError('EGA ablation flags need use_ega_v4=True')
        if use_ega_v4 != use_ega_v4_channelwise_alpha:
            raise ValueError(
                'use_ega_v4 and use_ega_v4_channelwise_alpha must be enabled '
                'together'
            )
        self.bridge = bridge
        self.gt_ds = gt_ds
        self.use_gab = use_gab
        self.use_four_group_ema_ghpa = use_four_group_ema_ghpa
        self.use_ega_v4 = use_ega_v4
        self.use_ega_v4_channelwise_alpha = use_ega_v4_channelwise_alpha

        # FourGroupEMAGHPA replaces a complete GHPA block and consumes a
        # different amount of random numbers.  An unregistered paper-GHPA
        # shadow is built on the main RNG stream and the EMA block in a fork,
        # so every shared tensor stays seed-aligned with the baseline.
        ema_rng_shadows = {}

        def ghpa(dim_in, dim_out):
            if not use_ghpa_blocks:
                # Plain 3x3 convolution, as in the first encoder / last
                # decoder stages (plain U-Net reference).
                return nn.Conv2d(dim_in, dim_out, 3, stride=1, padding=1)
            if not use_four_group_ema_ghpa:
                return Grouped_multi_axis_Hadamard_Product_Attention(
                    dim_in, dim_out
                )
            reference_shadow = Grouped_multi_axis_Hadamard_Product_Attention(
                dim_in, dim_out
            )
            with torch.random.fork_rng(devices=[]):
                replacement = FourGroupEMAGHPA(
                    dim_in, dim_out,
                    residual_gate=not use_four_group_ema_ghpa_no_residual_gate,
                    local_feature=use_four_group_ema_ghpa_local_feature,
                    local_feature_dw_first=(
                        use_four_group_ema_ghpa_local_feature_dw_first
                    ),
                )
            ema_rng_shadows[id(replacement)] = reference_shadow
            return replacement

        self.encoder1 = nn.Sequential(
            nn.Conv2d(input_channels, c_list[0], 3, stride=1, padding=1),
        )
        self.encoder2 = nn.Sequential(
            nn.Conv2d(c_list[0], c_list[1], 3, stride=1, padding=1),
        )
        self.encoder3 = nn.Sequential(
            nn.Conv2d(c_list[1], c_list[2], 3, stride=1, padding=1),
        )
        self.encoder4 = nn.Sequential(ghpa(c_list[2], c_list[3]))
        self.encoder5 = nn.Sequential(ghpa(c_list[3], c_list[4]))
        self.encoder6 = nn.Sequential(ghpa(c_list[4], c_list[5]))

        if use_gab:
            self.GAB1 = group_aggregation_bridge(c_list[1], c_list[0])
            self.GAB2 = group_aggregation_bridge(c_list[2], c_list[1])
            self.GAB3 = group_aggregation_bridge(c_list[3], c_list[2])
            self.GAB4 = group_aggregation_bridge(c_list[4], c_list[3])
            self.GAB5 = group_aggregation_bridge(c_list[5], c_list[4])
            print('group_aggregation_bridge was used')

        self.gt_conv1 = nn.Sequential(nn.Conv2d(c_list[4], 1, 1))
        self.gt_conv2 = nn.Sequential(nn.Conv2d(c_list[3], 1, 1))
        self.gt_conv3 = nn.Sequential(nn.Conv2d(c_list[2], 1, 1))
        self.gt_conv4 = nn.Sequential(nn.Conv2d(c_list[1], 1, 1))
        self.gt_conv5 = nn.Sequential(nn.Conv2d(c_list[0], 1, 1))
        print('gt deep supervision was used')

        self.decoder1 = nn.Sequential(ghpa(c_list[5], c_list[4]))
        self.decoder2 = nn.Sequential(ghpa(c_list[4], c_list[3]))
        self.decoder3 = nn.Sequential(ghpa(c_list[3], c_list[2]))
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

        if use_four_group_ema_ghpa:
            self._initialize_weights_with_ema_rng_shadows(ema_rng_shadows)
        else:
            self.apply(self._init_weights)
        ema_rng_shadows.clear()

        # EGA is created after the base network.  Forking the RNG keeps every
        # shared parameter and the following DataLoader shuffle identical to a
        # baseline run with the same seed.
        if use_ega_v4:
            with torch.random.fork_rng(devices=[]):
                ega_options = dict(
                    channelwise_alpha=use_ega_v4_channelwise_alpha,
                    direct_skip_value=use_ega_v4_direct_skip_value,
                    use_decoder_context=not use_ega_v4_no_decoder_context,
                )
                self.ega_lite1 = EGAAgreement(c_list[0], **ega_options)
                self.ega_lite2 = EGAAgreement(c_list[1], **ega_options)
            # E1/E2 consume pyramid levels 1/2.
            self.ega_pyramid_level = 3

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
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def _initialize_weights_with_ema_rng_shadows(self, shadows):
        """Keep non-EMA initialisation identical to the original-GHPA baseline.

        The unregistered paper-GHPA shadow of each EMA block is initialised on
        the main stream (consuming exactly the baseline's random sequence);
        the EMA block itself is initialised in a fork.
        """
        def apply_recursively(module):
            for child in module.children():
                if isinstance(child, FourGroupEMAGHPA):
                    shadows[id(child)].apply(self._init_weights)
                    with torch.random.fork_rng(devices=[]):
                        child.apply(self._init_weights)
                else:
                    apply_recursively(child)
            self._init_weights(module)

        apply_recursively(self)

    def _bridge(self, index, high, low, mask):
        """GAB skip fusion, or the raw skip feature when GAB is disabled."""
        if not self.use_gab:
            return low
        return getattr(self, f'GAB{index}')(high, low, mask)

    def _validate_ega_v4_input(self, x):
        if x.ndim != 4:
            raise ValueError(f'EMEUNet expects a 4D input tensor, got {x.ndim}D')
        if x.shape[1] != self.encoder1[0].in_channels:
            raise ValueError(
                f'EMEUNet was configured for {self.encoder1[0].in_channels} input '
                f'channels, but received {x.shape[1]}'
            )
        height, width = x.shape[2:]
        if (height < 64 or width < 64
                or height % 32 != 0 or width % 32 != 0):
            raise ValueError(
                'EGA modules require input height and width to be multiples '
                f'of 32 and at least 64, got {height}x{width}'
            )

    def forward(self, x):
        if self.use_ega_v4:
            self._validate_ega_v4_input(x)
            # One input-image Laplacian band, downsampled for each EGA scale.
            edge_pyramid = make_base_laplace_pyramid(
                rgb_to_grayscale(x), level=self.ega_pyramid_level, channels=1
            )

        out = self.ebn1(self.encoder1(x))
        out = F.gelu(F.max_pool2d(out, 2, 2))
        t1 = out # b, c0, H/2, W/2
        out = self.ebn2(self.encoder2(out))
        out = F.gelu(F.max_pool2d(out, 2, 2))
        t2 = out # b, c1, H/4, W/4
        out = self.ebn3(self.encoder3(out))
        out = F.gelu(F.max_pool2d(out, 2, 2))
        t3 = out # b, c2, H/8, W/8
        out = self.ebn4(self.encoder4(out))
        out = F.gelu(F.max_pool2d(out, 2, 2))
        t4 = out # b, c3, H/16, W/16
        out = self.ebn5(self.encoder5(out))
        out = F.gelu(F.max_pool2d(out, 2, 2))
        t5 = out # b, c4, H/32, W/32
        out = F.gelu(self.encoder6(out)) # b, c5, H/32, W/32
        t6 = out

        out5 = F.gelu(self.dbn1(self.decoder1(out))) # b, c4, H/32, W/32
        gt_pre5 = self.gt_conv1(out5)
        t5 = self._bridge(5, t6, t5, gt_pre5)
        gt_pre5 = F.interpolate(gt_pre5, scale_factor=32, mode='bilinear', align_corners=True)
        out5 = torch.add(out5, t5) # b, c4, H/32, W/32

        out4 = F.gelu(F.interpolate(self.dbn2(self.decoder2(out5)), scale_factor=(2,2), mode='bilinear', align_corners=True)) # b, c3, H/16, W/16
        gt_pre4 = self.gt_conv2(out4)
        t4 = self._bridge(4, t5, t4, gt_pre4)
        gt_pre4 = F.interpolate(gt_pre4, scale_factor=16, mode='bilinear', align_corners=True)
        out4 = torch.add(out4, t4) # b, c3, H/16, W/16

        out3 = F.gelu(F.interpolate(self.dbn3(self.decoder3(out4)), scale_factor=(2,2), mode='bilinear', align_corners=True)) # b, c2, H/8, W/8
        gt_pre3 = self.gt_conv3(out3)
        t3 = self._bridge(3, t4, t3, gt_pre3)
        gt_pre3 = F.interpolate(gt_pre3, scale_factor=8, mode='bilinear', align_corners=True)
        out3 = torch.add(out3, t3) # b, c2, H/8, W/8

        out2 = F.gelu(F.interpolate(self.dbn4(self.decoder4(out3)), scale_factor=(2,2), mode='bilinear', align_corners=True)) # b, c1, H/4, W/4
        gt_pre2 = self.gt_conv4(out2)
        if self.use_ega_v4:
            t2 = self.ega_lite2(t2, edge_pyramid[2], gt_pre2, out2)
        t2 = self._bridge(2, t3, t2, gt_pre2)
        gt_pre2 = F.interpolate(gt_pre2, scale_factor=4, mode='bilinear', align_corners=True)
        out2 = torch.add(out2, t2) # b, c1, H/4, W/4

        out1 = F.gelu(F.interpolate(self.dbn5(self.decoder5(out2)), scale_factor=(2,2), mode='bilinear', align_corners=True)) # b, c0, H/2, W/2
        gt_pre1 = self.gt_conv5(out1)
        if self.use_ega_v4:
            t1 = self.ega_lite1(t1, edge_pyramid[1], gt_pre1, out1)
        t1 = self._bridge(1, t2, t1, gt_pre1)
        gt_pre1 = F.interpolate(gt_pre1, scale_factor=2, mode='bilinear', align_corners=True)
        out1 = torch.add(out1, t1) # b, c0, H/2, W/2

        out0 = F.interpolate(self.final(out1), scale_factor=(2,2), mode='bilinear', align_corners=True) # b, num_class, H, W

        return (torch.sigmoid(gt_pre5), torch.sigmoid(gt_pre4), torch.sigmoid(gt_pre3), torch.sigmoid(gt_pre2), torch.sigmoid(gt_pre1)), torch.sigmoid(out0)


# --------------------------------------------------------------------------
# Presets used by ``train.py --model``
# --------------------------------------------------------------------------
# ``baseline`` is the original EGE-UNet (paper GHPA + GAB); ``gma`` swaps GHPA
# for the four-group EMA block (GMA) only; ``egab`` adds the EGA v4 edge guide
# (EGAB) before GAB1/GAB2 only; ``star`` is the selected model with both.
# ``plain*`` build the plain U-Net ladder (conv blocks instead of GHPA, raw
# skip instead of GAB) and ``star_*`` remove one design detail from STAR.
GMA_FLAGS = {
    'use_four_group_ema_ghpa': True,
    'use_four_group_ema_ghpa_residual_gates': True,
}
EGAB_FLAGS = {
    'use_ega_v4': True,
    'use_ega_v4_channelwise_alpha': True,
}
STAR_FLAGS = {**GMA_FLAGS, **EGAB_FLAGS}
MODEL_PRESETS = {
    'baseline': {},
    'gma': GMA_FLAGS,
    'egab': EGAB_FLAGS,
    'star': STAR_FLAGS,
    # Plain U-Net ladder (ablation table A).
    'plain': {'use_ghpa_blocks': False, 'use_gab': False},
    'plain_gma': {**GMA_FLAGS, 'use_gab': False},
    'plain_gab_egab': {**EGAB_FLAGS, 'use_ghpa_blocks': False},
    # STAR with one design detail removed (ablation table D).
    'star_no_gate': {
        **STAR_FLAGS,
        'use_four_group_ema_ghpa_residual_gates': False,
        'use_four_group_ema_ghpa_no_residual_gate': True,
    },
    # STAR + channel-wise beta on the local branch of every GMA group:
    # y_i = x_i + alpha_i * (x_i * mask_i) + beta_i * local_i(x_i).
    'star_local_feature': {
        **STAR_FLAGS, 'use_four_group_ema_ghpa_local_feature': True,
    },
    # Same, but beta scales a separate dw -> GELU -> pw branch per group.
    'star_local_feature_dw_first': {
        **STAR_FLAGS,
        'use_four_group_ema_ghpa_local_feature': True,
        'use_four_group_ema_ghpa_local_feature_dw_first': True,
    },
    'star_direct_value': {**STAR_FLAGS, 'use_ega_v4_direct_skip_value': True},
    'star_no_decoder_context': {
        **STAR_FLAGS, 'use_ega_v4_no_decoder_context': True,
    },
}
