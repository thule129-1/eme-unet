import torch
from torch.utils.data import DataLoader
import timm
from datasets.dataset import NPY_datasets, train_mask_area_median
from tensorboardX import SummaryWriter
from models.egeunet import EGEUNet

from engine import *
import os
import sys
import argparse
import random
from torchvision import transforms
import csv

from utils import *
from configs.config_setting import setting_config

import warnings
warnings.filterwarnings("ignore")


ABLATION_OPTIONS = {
    # Model D: RegSeg-inspired encoder-only local/global dilation mixers.
    # They follow GHPA in E4/E5/E6 and precede the existing stage
    # normalization/pooling. The decoder, GAB, and MaxPool remain unchanged.
    'gsab-encoder-dilated-mixer-d': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'prior_channel_mixing': True,
        'encoder_dilated_mixer_rates': ((1, 2), (1, 3), (1, 3)),
    },
    # Unmodified paper GHPA: independent XY/ZX/ZY learned priors, with no
    # GSAB directional cross-share or pooling ablation.  It is useful when
    # evaluating decoder-only changes such as EGA v4.
    'original-ghpa': {
        'use_original_ghpa': True,
    },
    # Three independent Haar-wavelet priors replace x1/x2/x3's GHPA priors.
    # Each branch is HWT -> 1x1 -> BN -> ReLU -> DWConv3x3 -> GELU -> 1x1,
    # then a sigmoid mask is injected through a zero-initialized channel-wise
    # residual alpha. The paper x4 branch, concat/fusion, and EGA v4
    # channel-wise alpha remain.
    'hwd-x123-independent-ega-v4-channelwise-alpha': {
        'hwd_x123_independent_prior': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Keep paper GHPA's four-way split, x4 local branch, and output fusion.
    # x1/x2/x3 use one shared learned Pxy tensor, but each receives an
    # independent DWConv3x3 -> GELU -> 1x1 prior projector.
    'shared-pxy-three-branch-ega-v4-channelwise-alpha': {
        'shared_pxy_three_branch_prior': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Control for shared-Pxy: retain the same three branch-specific 2D
    # projectors but give x1/x2/x3 independent learned Pxy tensors.
    'independent-pxy-three-branch-ega-v4-channelwise-alpha': {
        'independent_pxy_three_branch_prior': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Control for input-adaptive x3 gating: x1/x2/x3 share one learned Pxy,
    # but use independent DWConv3x3 -> GELU -> Conv1x1 projectors. Every
    # branch is a zero-initialized channel-wise residual sigmoid gate; x4,
    # GHPA fusion, and EGA v4 channel-wise alpha remain unchanged.
    'shared-pxy-residual-sigmoid-ega-v4-channelwise-alpha': {
        'shared_pxy_residual_sigmoid_prior': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Same as the shared-Pxy residual-sigmoid control, except x3's mask comes
    # from AdaptiveAvgPool2d(8x8) of x3 itself. Thus x3's mask source is the
    # only architectural difference between these two ablations.
    'shared-pxy-x12-adaptive-x3-residual-sigmoid-ega-v4-channelwise-alpha': {
        'shared_pxy_x12_adaptive_x3_residual_sigmoid_prior': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Preserve paper GHPA/GAB and add one MCANet-style multi-scale bridge:
    # t4/t5/t6 are fused at t3's H/8 resolution, processed by full MCA, then
    # learned-fused with t3 before the decoder reaches the corresponding GAB.
    'original-ghpa-mca-bridge': {
        'use_original_ghpa': True,
        'use_mca_bridge': True,
    },
    # Replace every GHPA with an MCA-inspired block: project to the target
    # width, split into four channel groups, then apply independent (not
    # weight-shared) cross-axis attention to each group.  It uses only 3/7
    # strip kernels and two heads so the narrowest six-channel group is valid.
    'four-group-mca-37': {
        'use_four_group_mca': True,
    },
    # Replace every GHPA with four independent EMA-style channel groups.
    # Each group uses coordinate gates plus a lightweight local
    # 1x1 -> GELU -> DWConv3x3 branch, then the original GHPA concat/LN/ldw
    # fusion. EGA v4's identity-initialized channel-wise residual alpha at
    # E1/E2 is intentionally retained.
    'four-group-ema-pw-gelu-dw-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Identity-initialized residual counterpart of the direct EMA gate above:
    # Yi = Xi + alpha_i * Xi * Mi, where alpha_i is channel-wise within each
    # of the four GHPA groups. The original GHPA concat/LN/ldw fusion and EGA
    # v4 channel-wise alpha remain unchanged.
    'four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Paper-aligned STAR EGA bridge: retain the extra deepest GAB5 required
    # by EGE-UNet's t6/t5 pair, then replace GAB4--GAB1 with EGA. Every EGA
    # receives its same-resolution decoder logit and a shared image Laplacian;
    # no EGA-v4 alpha/mask path remains.
    'star-four-ema-ega-bridge-e1-e4': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_bridge_e1_e4': True,
    },
    # Keep STAR's three EGA-v4 mask cues and residual/value paths, but retain
    # their full concatenated width in the mask head: PW(C_concat -> C_concat)
    # -> GELU -> Conv3x3(C_concat -> 1) -> sigmoid.
    'four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-full-width-mask': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_full_width_mask': True,
    },
    # Variant D: PW(decoder) preserves its C-stage width before concatenation
    # with the two Laplacian cues. The normal scalar-mask head then reduces
    # C + 2 to C / 2: PW -> GELU -> Conv3x3(1) -> sigmoid.
    'four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-full-decoder-cue-mask': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_full_decoder_cue_mask': True,
    },
    # Variant E: retain D's full-width PW(decoder) cue, but reduce the
    # C + 2 concatenated mask channels only to the current encoder width C:
    # PW(C + 2 -> C) -> GELU -> Conv3x3(C -> 1) -> sigmoid.
    'four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-full-decoder-cue-encoder-width-mask': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_full_decoder_cue_encoder_width_mask': True,
    },
    # Variant C: replace STAR's projected decoder mask cue with the next
    # deeper encoder cue (E2 <- t3, E1 <- t2), project it to half the current
    # skip width, then upsample. The mask head keeps the full concat width:
    # PW(C_concat -> C_concat) -> GELU -> Conv3x3(C_concat -> 1) -> sigmoid.
    'four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-high-encoder-full-width-mask': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_high_encoder_full_width_mask': True,
    },
    # Generate STAR's decoder-conditioned mask and Variant C's high-encoder
    # full-width mask independently, then mix them channel-wise before EGA's
    # shared residual value path. The route starts 80% decoder / 20% encoder.
    'four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-dual-context-mask-mixer': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_dual_context_mask_mixer': True,
    },
    # B: dynamically route each image/channel between STAR's decoder mask
    # and Variant C's high-encoder mask with GAP -> PW(C -> C) -> sigmoid.
    # The zero-weight route head starts at 20% Variant C / 80% STAR.
    'four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-dynamic-dual-context-mask-mixer': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_dynamic_dual_context_mask_mixer': True,
    },
    # C: B's dynamic route, but combine STAR and Variant-C mask logits rather
    # than their sigmoid probabilities before one final sigmoid.
    'four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-dynamic-logit-dual-context-mask-mixer': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_dynamic_logit_dual_context_mask_mixer': True,
    },
    # D: B's dynamic route with one PW value projection for STAR's decoder
    # mask and a separate PW value projection for Variant C's encoder mask.
    'four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-separate-value-dual-context-mask-mixer': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_separate_value_dual_context_mask_mixer': True,
    },
    # E1/E2 replace the same-resolution decoder cue with the next deeper raw
    # encoder cue (E2 <- t3, E1 <- t2).  A 1x1 projection first maps it to
    # the ordinary EGA-v4 hidden width, then bilinear resize aligns it with
    # the skip.  The remaining scalar-mask/value/alpha logic is unchanged.
    'four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-high-encoder-mask': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_high_encoder_mask_context': True,
    },
    # Four-cue EGA mask: retain the ordinary projected decoder cue and add a
    # projected/resized next-deeper raw encoder cue.  Thus E2 receives t3 and
    # E1 receives t2 in addition to image edge, prediction boundary, and the
    # original PW(decoder) context.
    'four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-high-encoder-plus-decoder-mask': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_high_encoder_decoder_mask_context': True,
    },
    # Joint high-encoder/decoder EGA context: first map the next-deeper raw
    # encoder feature to the shallow width and resize it, then concat it with
    # the decoder feature. Channel-first LN -> DWConv3x3 -> GELU -> PWConv
    # mixes 2C into C before the two Laplacian cues enter a full-width
    # C+2 -> C -> 1 scalar-mask head.
    'four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-high-encoder-decoder-ln-dw-full-width-mask': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_high_encoder_decoder_ln_dw_mask_context': True,
    },
    # Remove all five GABs and their prediction-mask input. Each decoder
    # bridge becomes project(Xh) -> resize -> concat(Xl) -> LN -> DWConv3x3
    # -> GELU -> Conv1x1. The residual four-group EMA GHPA and EGA-v4
    # channel-wise alpha are otherwise unchanged.
    'four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-simple-xh-xl': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_simple_xh_xl_fusion': True,
    },
    # Replace GAB's one-channel prediction mask with a projected decoder
    # feature. Xh and the decoder feature are each projected to Cxl, resized,
    # and split with Xl into four corresponding channel groups. GAB5 uses its
    # own out5 decoder feature; GAB1--GAB4 use the next deeper decoder stage.
    'four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-decoder-context-gab': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_decoder_context_gab': True,
    },
    # Keep the residual four-group EMA GHPA and EGA-v4 channel-wise-alpha
    # baseline intact. Only GAB changes: y1 uses PW -> GELU -> DW(r=1), and
    # later groups concatenate the preceding output with their raw group
    # before LN -> PW -> GELU -> dilated DW. The original GAB tail remains.
    'four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-seqconcat-gab': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'gab_mode': 'sequential_concat',
    },
    # Keep residual four-group EMA + EGA-v4 unchanged, then add one
    # identity-initialized channel-only residual at t6 (H/32). GAP/GMP share
    # a 64 -> 4 -> 64 MLP; no spatial gate is used.
    'star-bottleneck-channel-attn': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_bottleneck_residual_channel_attention': True,
    },
    # Full residual CBAM at t6: retain the channel branch above and append a
    # spatial mean/max gate with Conv3x3 rather than CBAM's usual Conv7x7.
    'star-bottleneck-cbam3-attn': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_bottleneck_residual_cbam3_attention': True,
    },
    # Compress t6 from C channels to one pointwise spatial logit, sigmoid it,
    # then use the resulting shared spatial gate in a channel-wise residual.
    'star-bottleneck-pointwise-spatial-gate': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_bottleneck_residual_pointwise_spatial_gate': True,
    },
    # Apply the same coordinate/local mask construction as EMA to the whole
    # 64-channel t6 bottleneck at once.  This is deliberately a residual
    # attention branch, not FourGroupEMAGHPA(num_groups=1): it omits GHPA's
    # output fusion so alpha=0 preserves the STAR baseline exactly.
    'star-bottleneck-ema-one-group': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_bottleneck_residual_full_width_ema': True,
    },
    # Keep only the one-group EMA coordinate gates at t6.  The local branch,
    # GroupNorm output, and cross-spatial mask construction are omitted.
    'star-bottleneck-ema-one-group-coordinate-only': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_bottleneck_residual_full_width_ema_coordinate_attention': True,
    },
    # Use channel-first LayerNorm only to construct the one-group EMA mask;
    # its residual output remains x + alpha * x * mask.
    'star-bottleneck-ema-one-group-pre-ln': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_bottleneck_residual_full_width_ema_pre_ln': True,
    },
    # Make the pre-LN EMA output x + alpha * mask, then pass that entire
    # tensor through DWConv3x3 -> GELU -> Conv1x1 at the H/32 bottleneck.
    'star-bottleneck-ema-one-group-pre-ln-post-dw': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_bottleneck_residual_full_width_ema_pre_ln_post_dw': True,
    },
    # AULUNet-style Residual Global Fusion at t6: GAP -> full CxC 1x1
    # projection -> tanh, fused as x + x * gate. The projection starts at
    # zero so initialization is exactly the residual EMA + EGA-v4 base.
    'star-bottleneck-rgf': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_bottleneck_residual_global_fusion': True,
    },
    # MEGANet-style control: retain the standard EGA-v4 agreement residual,
    # then apply pure CBAM (channel gate followed by spatial gate) before the
    # unchanged GAB at E1 and E2.  It intentionally is not a residual CBAM.
    'four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-post-cbam': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_post_residual_cbam': True,
    },
    # Keep STAR's four residual EMA groups and EGA v4 unchanged, but add a
    # zero-initialized E1 residual branch. A detached coarse E2 prediction
    # estimates lesion coverage and softly opens this branch only for small
    # predicted lesions. The training objective is exactly BCE + Dice.
    'star-area-adaptive-e1-residual-router-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_area_adaptive_residual_router': True,
    },
    # EGA v4 at E1/E2 keeps its original edge/boundary agreement mask and
    # adds a detached coarse E2 lesion mask only when its predicted coverage
    # is below 10%. beta is channel-wise and zero-initialized; BCE + Dice is
    # unchanged.
    'star-size-masked-ega-e1-e2-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_size_mask': True,
    },
    # Replace EGA v4 at E1/E2 with a three-cue residual. The encoder skip is
    # separately modulated by the input-image Laplacian, detached prediction
    # Laplacian, and decoder DWConv -> GELU -> 1x1 sigmoid mask. The three
    # C-channel products are concatenated, channel-first normalized, and
    # compressed from 3C to C with a 1x1 convolution. Channel-wise alpha is
    # zero-initialized, so the new EGA starts as an exact identity.
    'star-three-cue-laplacian-decoder-ega-e1-e2-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_three_cue_fusion': True,
    },
    # Add a fourth semantic mask from the next deeper raw encoder feature:
    # PW(C_deep -> C) -> bilinear resize -> DWConv3x3 -> GELU -> PWConv1x1
    # -> sigmoid. Its encoder-conditioned product is fused with the image,
    # prediction, and decoder cue products through LN(4C) -> PW(4C, C).
    'star-four-cue-laplacian-decoder-high-encoder-ega-e1-e2-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_four_cue_high_encoder_fusion': True,
    },
    # Three-cue EGA order control: only the C-channel decoder cue changes
    # from DWConv -> GELU -> PWConv -> sigmoid to
    # PWConv -> GELU -> DWConv -> sigmoid. Both Laplacian cues, the three
    # encoder-conditioned products, concat LN, 3C-to-C fusion, STAR, and
    # zero-initialized channel-wise residual alpha remain unchanged.
    'star-three-cue-pw-gelu-dw-decoder-ega-e1-e2-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_three_cue_pw_gelu_dw_decoder_mask': True,
    },
    # Three-cue EGA retains its three encoder-conditioned residual inputs and
    # post-concat channel-first LN, then adds local refinement before the
    # final pointwise fusion: LN(3C) -> DWConv3x3(3C) -> GELU -> PW(3C, C).
    # The C-channel residual and zero-initialized channel-wise alpha are
    # otherwise identical to the plain three-cue EGA.
    'star-three-cue-local-fusion-ega-e1-e2-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_three_cue_local_fusion': True,
    },
    # The decoder cue is a pointwise semantic gate only: PWConv -> sigmoid.
    # Local context is learned after all three encoder-conditioned products
    # are concatenated: LN(3C) -> DWConv3x3 -> GELU -> PW(3C, C) -> sigmoid.
    # The bounded residual is then scaled by zero-initialized, channel-wise
    # alpha, so the module remains an exact identity at initialization.
    # ``late-mix``: DWConv refines the separate 3C cue channels before the
    # final PWConv mixes them down to C.
    'star-3cue-late-mix-sigmoid-ega-e1e2-cwa': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_three_cue_pw_decoder_local_fusion_sigmoid_residual': True,
    },
    # The decoder cue is PWConv -> sigmoid. All three cue groups first pass
    # through a joint channel-first LN(3C), then PW(3C, C) reduces channels
    # before GELU -> DWConv3x3 -> sigmoid refines the C-channel residual.
    # ``early-mix``: PWConv combines and reduces the cues to C before DWConv.
    'star-3cue-early-mix-sigmoid-ega-e1e2-cwa': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_three_cue_pw_reduce_ln_dw_sigmoid_residual': True,
    },
    # Keep all EGA v4 inputs and its projected-value residual, but replace its
    # PWConv -> GELU -> dense Conv3x3 scalar-mask head. After concatenating
    # the image/prediction Laplacians and projected decoder context, use
    # DWConv3x3 -> GELU -> PWConv1x1 -> sigmoid. No loss or STAR EMA logic
    # changes; channel-wise residual alpha remains zero-initialized.
    'star-ega-dw-gelu-pw-mask-e1-e2-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_dw_gelu_pw_mask': True,
    },
    # Order-reversed control for the preceding EGA mask head. The pointwise
    # convolution first mixes the concatenated EGA cues into one channel;
    # GELU and a one-channel DWConv3x3 then refine that scalar map before the
    # sigmoid. Decoder/value projections, residual alpha, STAR, and loss are
    # otherwise the ordinary EGA v4 setup.
    'star-ega-pw-gelu-dw-mask-e1-e2-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_pw_gelu_dw_mask': True,
    },
    # Preserve EGA v4's concat -> PW -> GELU -> dense Conv3x3 scalar-mask
    # fusion exactly. Only its projected decoder context is refined before
    # concat: PW(C, Hc) -> DWConv3x3(Hc) -> GELU -> PW(Hc, Hc) -> sigmoid.
    # STAR, the projected encoder residual, and zero-initialized channel-wise
    # alpha are unchanged.
    'star-ega-decoder-dw-gelu-pw-mask-context-e1-e2-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_decoder_dw_gelu_pw_mask_context': True,
    },
    # Keep EGA-v4's scalar-mask/value/residual paths unchanged. Only refine
    # the full-width decoder feature before reducing it into the ordinary
    # C/2 decoder cue: DWConv3x3(C) -> GELU -> PWConv(C, C/2).
    'four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-full-decoder-dw-gelu-pw-mask-context': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_full_decoder_dw_gelu_pw_mask_context': True,
    },
    # Minimal EGA v4 control: normalize the complete concatenated cue tensor
    # Z=[A_edge, A_boundary, D'] with channel-first LN before the unchanged
    # PWConv -> GELU -> dense Conv3x3 scalar-mask head. STAR, projected
    # residual value, and zero-initialized channel-wise alpha are unchanged.
    'star-ega-v4-concat-ln-e1-e2-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_concat_norm': True,
    },
    # STAR adds the already-computed EMA local spatial feature through a
    # channel-wise beta initialized to zero:
    # Yi = Xi + alpha_i * Xi * Mi + beta_i * Hi,
    # Hi = DWConv3x3(GELU(Conv1x1(Xi))). The mask, EGA, GAB, and ordinary
    # post-concat fusion all remain unchanged.
    'star-four-ema-residual-spatial-addition-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_residual_spatial_addition': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Star with a shared coarse lesion preview before the four-way EMA split.
    # AvgPool -> DWConv -> GELU -> 1x1 creates a one-channel low-resolution
    # lesion map. Its centred, zero-initialized per-group gain modulates the
    # residual amplitude without multiplying a second sigmoid mask into EMA.
    'star-four-ema-pooled-preview-residual-gain-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_pooled_preview_residual_gain': True,
        'star_preview_loss_weight': 0.05,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Replace Star's final DWConv3x3 -> GELU -> PWConv fusion in every
    # four-group EMA GHPA block with a selective 3x3/5x5 depthwise fusion.
    # A global channel descriptor selects the receptive field per branch;
    # EMA residual gates and EGA v4 channel-wise alpha are unchanged.
    'star-four-ema-selective-ldw-35-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_selective_ldw_fusion': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Star with a wider spatial EMA projector. Each of the four residual EMA
    # groups retains its PWConv -> GELU branch, but its local depthwise
    # convolution changes from 3x3 to 5x5. Coordinate gates, residual alpha,
    # GHPA fusion, GAB, and EGA v4 channel-wise alpha are unchanged.
    'star-four-ema-pw-gelu-dw-kernel5-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_local_kernel5': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Keep Star's residual EMA, EGA v4, GAB, and final ldw fusion unchanged.
    # Each EMA group retains its two [B,1,H,W] interactions, then mixes them
    # with a group-specific projection of one P=[1,C/4,8,8] prior shared by
    # the four groups: LN(g+2) -> Conv1x1(g+2,g) -> sigmoid.
    'star-four-ema-shared-p-interaction-channel-mask-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_shared_p_prior_interaction_channel_mask': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Retain paper GHPA in every block except the two deepest encoder stages
    # E5/E6, which use Star's four residual EMA groups. E4, immediately
    # above them, deliberately remains original GHPA; so do all decoder
    # GHPA blocks. EGA v4 is unchanged.
    'star-ema-deepest-two-encoder-only-original-ghpa-elsewhere': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_deepest_two_encoder_stages_only': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Keep the encoder/decoder GHPA layout symmetric by spatial depth: E4/D3
    # retain paper GHPA, while the two deeper paired transitions E5/D2 and
    # E6/D1 use Star's four residual EMA groups. EGA v4 is unchanged.
    'star-ema-deepest-two-symmetric-encoder-decoder-original-ghpa-elsewhere': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_deepest_two_symmetric_stages': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Star keeps residual EMA in groups 1--3. Group 4 obtains a
    # low-frequency residual modulation from AvgPool2d -> PWConv -> GELU ->
    # DWConv and bilinear upsampling. Its channel-wise beta begins at zero.
    'star-three-ema-one-avgpool-pw-gelu-dw-residual': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_pooled_residual_last_group': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Same 3+1 Star variant, but sigmoid constrains the pooled modulation
    # before its identity-initialized residual path.
    'star-three-ema-one-avgpool-pw-gelu-dw-sigmoid-residual': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_pooled_residual_last_group': True,
        'use_four_group_ema_ghpa_pooled_residual_last_group_sigmoid': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Groups 1--3 retain STAR's residual EMA. Group 4 keeps the paper local
    # PW -> GELU -> DW value Z and receives a zero-initialized channel-wise
    # residual from concatenated MaxPool2d/AvgPool2d context:
    # Z + alpha * X4 * sigmoid(upsample(DW(GELU(PW(LN([max; avg])))))).
    'star-three-ema-x4-local-dualpool-sigmoid-residual': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_x4_local_dualpool_residual': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Extend x4's max/average dual-pool mask with a learned third cue:
    # PW(X4) -> GELU -> DWConv3x3(stride=2). The three half-resolution maps
    # are concatenated, normalized, and reduced before mask generation; x4
    # still outputs Z + alpha * X4 * sigmoid(M). Experimental note: this
    # variant showed high training loss and is currently not recommended.
    'star-three-ema-x4-local-dualpool-downsample-sigmoid-residual': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_x4_local_dualpool_downsample_residual': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Groups 1--3 retain residual EMA. Group 4 applies four parallel 3x3
    # depth-wise filters (dilation 1/2/5/7), concatenates their outputs, then
    # uses channel-first LN and a 1x1 projection to return to group width.
    'star-three-ema-x4-multidilated-concat': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_x4_multidilated_concat_branch': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Preserve all four residual EMA groups from Star. A fourth-group pooled
    # context branch is added in parallel: AvgPool2d -> PWConv -> GELU ->
    # DWConv -> upsample -> sigmoid. Its channel-wise beta starts at zero,
    # making the added residual an exact no-op at initialization.
    'star-four-ema-plus-avgpool-pw-gelu-dw-sigmoid-residual': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_pooled_residual_parallel_last_group': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Keep Star's four residual-EMA groups, then independently mix channels
    # within every group with a post-residual PWConv before the ordinary
    # concat/LN/DW/GELU/PW fusion. This is a direct projection, not an
    # additional identity-initialized residual branch.
    'star-four-ema-postresidual-pw-per-group-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_post_residual_group_pw': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Keep residual EMA, but share one zero-initialized residual alpha across
    # all channels in each EMA group. This isolates the benefit of the
    # channel-wise EMA alpha while retaining an identity initialization.
    'four-group-ema-pw-gelu-dw-residual-group-scalar-alpha-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_group_scalar_residual_alpha': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Refine the EMA-masked residual value with an independent PW -> GELU ->
    # DWConv3x3 projector before its channel-wise residual alpha is applied.
    'four-group-ema-pw-gelu-dw-residual-masked-value-pw-gelu-dw-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_masked_value_pw_gelu_dw': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Keep the residual EMA/EGA v4 baseline, but multiply each EMA residual
    # by an input-adaptive channel amplitude: 2*sigmoid(PW(GAP(Xg))). Its
    # PW generator is zero-initialized, therefore every amplitude starts at
    # one and the initial model is exactly the residual-EMA baseline.
    'four-group-ema-pw-gelu-dw-residual-dynamic-channel-amplitude-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_dynamic_channel_residual_amplitude': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Extend standard EGA v4 from E1/E2 to E3. E3 uses the H/8 encoder
    # skip, the H/8 decoder feature/logit, and the matching input-edge band.
    'four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-e3': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_e3': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Isolate EGA's value-path projection: retain the original image-edge,
    # prediction-boundary, and projected decoder-context mask path, but use
    # the raw encoder skip as the residual value, Yi = Xi + alpha_i * Mi * Xi.
    'four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-raw-skip-value': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_direct_skip_value': True,
    },
    # Normalize and split the decoder feature into two groups. Each group
    # combines a C/4 bottleneck projection with the image-edge and
    # prediction-boundary cues; their features are normalized and fused into
    # one mask. The encoder residual value is pointwise-projected.
    'four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-two-group-mask-q4': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_two_group_mask_q4': True,
    },
    # Split EGA encoder skips and decoder features into two groups. Each
    # branch keeps C/2 decoder channels and learns one spatial mask from its
    # decoder/edge/boundary triplet. Both complete encoder and decoder maps
    # are normalized before splitting; groups are then concatenated, globally
    # normalized, and pointwise mixed.
    'four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-two-group-encoder-decoder-postmix': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_two_group_encoder_decoder_postmix': True,
    },
    # Same two-group EGA mask as the q=C/4 variant, but retain C/2 channels
    # in each decoder-group branch before final mask fusion.
    'four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-two-group-mask-c2': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_two_group_mask_c2': True,
    },
    # Keep the four residual EMA groups unchanged, but replace the usual
    # post-concat DWConv -> GELU -> PWConv fusion with a channel-mixing
    # PWConv -> GELU -> DWConv -> GELU -> PWConv mixer.  The first pointwise
    # convolution preserves width; only the final pointwise convolution maps
    # the stage from C_in to C_out.
    'four-group-ema-pw-gelu-dw-residual-pw-gelu-dw-gelu-pw-fusion-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_pw_gelu_dw_gelu_pw_fusion': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Minimal pointwise-first counterpart: mix and change width first, apply
    # GELU, then refine spatially with a depth-wise convolution at C_out.
    'four-group-ema-pw-gelu-dw-residual-pw-gelu-dw-fusion-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_pw_gelu_dw_fusion': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Star's normal four residual-EMA groups and LN -> DWConv -> GELU ->
    # PWConv fusion produce raw Z.  LN(Z) is split into tri-dilated (1/2/5)
    # and AvgPool/MaxPool branches to generate M, while a zero-initialized
    # channel-wise alpha scales the raw residual Z * sigmoid(M).  No PWConv
    # is inserted before splitting the normalized descriptor.
    'star-four-ema-postfusion-tridilated-dualpool-raw-residual-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_post_fusion_tridilated_dualpool_raw_residual': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Star is the four-group residual EMA (PW -> GELU -> DW local branch)
    # with EGA-v4 channel-wise alpha. HWD only replaces MaxPool2d after
    # E1/E2; it does not enable any post-fusion Star variant.
    # HWD is Haar DWT -> 1x1 Conv -> BN -> ReLU, as released by Xu et al.
    'star-2-hwd': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_hwd_first_two_maxpool': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # LIP replaces only the first two encoder MaxPool2d operations.  Its
    # channel-wise 3x3 importance logits start with equal weights, while
    # Star, GAB, EGA, and all deeper encoder pooling remain unchanged.
    'star-2-lip': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_lip_first_two_maxpool': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Preserve GELU(MaxPool2d) as the residual base at every encoder
    # transition.  An AvgPool/MaxPool concatenation is normalized, locally
    # refined by DWConv -> GELU, then pointwise reduced from 2C to C through
    # a zero-initialized channel-wise residual scale.
    'star-dual-pool-residual-downsample': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_dual_pool_residual_downsample': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Keep Star's four residual EMA groups and its normal
    # LN -> DWConv3x3 -> GELU -> PWConv1x1 fusion. The only difference is
    # the fixed LB-UNet GSA channel order (2, 4, 1, 3) before LayerNorm.
    'star-four-ema-shuffle-2413': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_shuffle_2413': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Keep Star's EMA group order (1, 2, 3, 4), split every group into two
    # equal channel halves, then concatenate (1a, 2a, 3a, 4a,
    # 1b, 2b, 3b, 4b) before the unchanged LN -> DWConv -> GELU -> PWConv
    # fusion. This is only a channel permutation and adds no parameters.
    'star-four-ema-shuffle-1234-interleaved-halves': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_shuffle_1234_interleaved_halves': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Refine each of Star's four residual-EMA groups independently with
    # PWConv -> GELU -> DWConv. Concatenate and channel-shuffle those four
    # local features, retain C channels with a grouped 1x1 mixer, then use
    # LayerNorm and a dense PWConv to map C_in to C_out. This preserves the
    # existing Star residual EMA/EGA-v4 paths and changes only post-EMA
    # fusion.
    'star-four-ema-local-shuffle-gconv-dense-fusion': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_ema_local_shuffle_dense_fusion': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # No-shuffle control: refine every residual-EMA group independently with
    # PWConv -> GELU -> DWConv -> PWConv, concatenate the four results, then
    # use LayerNorm and the dense C_in -> C_out output projection. Thus only
    # the dense projection mixes information across the four EMA groups.
    'star-four-ema-local-pw-gelu-dw-pw-dense-fusion': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_ema_local_pw_gelu_dw_pw_dense_fusion': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Keep the same per-EMA-group PW -> GELU -> DW -> PW refiners, then add
    # GELU -> DWConv3x3 after the dense C_in -> C_out projection.
    'star-four-ema-local-pw-gelu-dw-pw-dense-gelu-dw-fusion': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_ema_local_pw_gelu_dw_pw_dense_gelu_dw_fusion': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # The same no-shuffle path, assigning dilated DWConv3x3 rates
    # (1, 2, 5, 7) to the four EMA groups before their final per-group PWConv.
    'star-four-ema-local-pw-gelu-dilated-dw-1257-pw-dense-fusion': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_ema_local_pw_gelu_dilated_dw_1257_pw_dense_fusion': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Match the EMA-local shuffle + grouped-mixer path above, but let its
    # second grouped 1x1 Conv map C_in directly to C_out. LayerNorm over the
    # concatenated C_out channels is therefore the fusion output; no dense
    # final PWConv is used.
    'star-four-ema-local-shuffle-gconv-output-fusion': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_ema_local_shuffle_group_output_fusion': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Star's four residual EMA groups are concatenated and normalized, then
    # channel-shuffled from (1, 2, 3, 4) to (2, 4, 1, 3). The first pair
    # (2, 4) is the local PW -> GELU -> DW branch; the second pair (1, 3)
    # is the pooled-context mask branch. No PWConv is used before this split.
    # The latter uses R = Z2 + alpha * Z2 * sigmoid(G), with a separate
    # zero-initialized channel-wise alpha for its C/2 channels.
    'star-shuffle-2413-pooled-residual': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_two_group_pooled_residual_post_fusion': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Preserve star's ordinary concat/LN/DW/GELU/PW fusion as Z. A pooled
    # DW -> GELU -> PW branch generates a half-resolution mask, which is
    # bilinearly upsampled and added through R = Z + beta * Z * sigmoid(G).
    # beta is a separate zero-initialized post-fusion channel-wise alpha.
    'star-postfusion-pooled-residual': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_post_fusion_pooled_residual_gate': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # DW-only control for the pooled post-fusion residual mask: the mask
    # branch is AvgPool -> DWConv -> Upsample -> Sigmoid, without GELU or a
    # pointwise channel-mixing convolution.
    'star-postfusion-pooled-dw-residual': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_post_fusion_pooled_residual_dw_only': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Spatially calibrated residual EMA. Each group/channel learns a
    # zero-initialized 4x4 residual-alpha grid that is bilinearly resized to
    # the native resolution of its EMA stage. EMA masks remain input-adaptive;
    # the grid only calibrates their channel-wise residual strength.
    'four-group-ema-pw-gelu-dw-residual-spatial-alpha4-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_spatial_residual_alpha': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # One Cg x 8 x 8 prior per EMA stage is transformed by a shared
    # DWConv3x3 -> GELU -> PWConv1x1 generator, resized to the feature map,
    # and used as residual alpha for all four EMA groups. Their EMA masks
    # remain group-specific and input-adaptive.
    'four-group-ema-pw-gelu-dw-residual-shared-spatial-alpha8-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_shared_spatial_residual_alpha': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Retain four residual EMA groups at C=48/C=64, but use two wider groups
    # at the low-width EMA stages: encoder4 (C=24), encoder5 (C=32), and
    # decoder3 (C=32). GHPA fusion and EGA v4 channel-wise alpha are intact.
    'ema-4-groups-2-groups-at-low-channel-stages': {
        'use_four_group_ema_ghpa': True,
        'use_two_group_ema_ghpa_low_channel_stages': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Pair the normalized EMA groups as (x1,x2), (x2,x3), (x3,x4), and
    # (x1,x4). Each independent pair is LN -> Conv1x1(2g -> g), then enters
    # the unchanged residual EMA and output fusion. New Conv1x1 modules use
    # the project's He-normal fan-out Conv2d initializer.
    'ema-pairwise-groups-residual-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_pairwise_group_projection': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Keep Star's four residual-EMA groups and original ldw fusion at every
    # GHPA stage.  Only the two deepest encoder stages (E5/E6) first form
    # overlapping pairs (x1,x2), (x2,x3), (x3,x4), (x1,x4), then apply a
    # pair-specific LN -> Conv1x1(2g -> 2g) before independent EMA branches
    # at width 2g. A second per-pair Conv1x1(2g -> g) follows EMA, restoring
    # C channels before the ordinary LN(C) -> DWConv -> GELU -> Conv1x1
    # fusion.
    'star-four-ema-pairwise-deepest-two-ln-projection-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_pairwise_group_projection_deepest_two_encoder_stages': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Same 2g-wide pairwise EMA pipeline as the two-stage ablation, now at
    # all three deepest encoder GHPA stages: E4, E5, and E6. Every pair is
    # LN -> Conv1x1(2g -> 2g) -> EMA -> Conv1x1(2g -> g), so the original
    # C-channel Star ldw fusion remains intact at each stage.
    'star-four-ema-pairwise-deepest-three-ln-projection-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_pairwise_group_projection_deepest_three_encoder_stages': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Same four overlapping EMA pairs, but each 2g -> g projection receives
    # the raw concatenated pair rather than a pair-specific LayerNorm.
    'ema-pairwise-groups-no-pair-ln-residual-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_pairwise_group_projection': True,
        'use_four_group_ema_ghpa_pairwise_group_projection_without_norm': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Keep every paired feature at 2g channels: no pair-specific LayerNorm,
    # no 2g -> g compression, and EMA/fusion run at 2g/2C respectively.
    'ema-pairwise-groups-wide-no-pair-ln-residual-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_pairwise_group_projection': True,
        'use_four_group_ema_ghpa_pairwise_group_projection_without_norm': True,
        'use_four_group_ema_ghpa_pairwise_group_projection_preserve_channels': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Keep EMA's spatial mask Mi but use a group-specific projected value:
    # Yi = Xi + alpha_i * Conv1x1_i(Xi) * Mi. Alpha starts at zero, so the
    # residual EMA remains identity-initialized.
    'ema-pw-residual-ega': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_residual_value_projection': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Project each EMA group before all EMA computations: with Zi=PW_i(Xi),
    # both the spatial mask and residual use Zi, so Yi=Zi+alpha_i*Zi*M(Zi).
    'ema-pre-pw-residual-ega': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_pre_group_projection': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Replace each Star EMA group's feature with a local projection before
    # every EMA computation: Zi = DWConv3x3(GELU(PWConv1x1(Xi))). EMA builds
    # Mi from Zi, and the residual is Yi = Zi + alpha_i * Zi * Mi. GHPA
    # fusion and EGA v4 channel-wise alpha are unchanged.
    'star-four-ema-pre-pw-gelu-dw-residual-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_pre_group_pw_gelu_dw_projection': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Keep the residual four-group EMA and EGA v4 channel-wise alpha, but
    # concatenate the raw decoder feature with the edge/boundary maps and
    # use the raw encoder skip as the alpha-residual value. Both EGA-side
    # 1x1 projections are absent in this variant.
    'four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-direct-decoder-raw-skip': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'use_ega_v4_direct_decoder_context': True,
        'use_ega_v4_direct_skip_value': True,
    },
    # Keep the four residual EMA groups unchanged, but replace the final
    # fusion with LN -> split -> per-group DWConv3x3 dilations (1,2,5,7) ->
    # concat -> LN -> 1x1 output projection. No GELU follows these DWConvs.
    'ema-4-groups-post-fusion-dilated-1257': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_post_fusion_dilated_1257': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Add local refinement after the 1257 post-fusion mixer. The first 1x1
    # Conv remains C -> C; DWConv3x3 -> GELU -> final 1x1 performs C -> Cout.
    'ema-4-groups-post-fusion-dilated-1257-dw-gelu-pw': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_post_fusion_dilated_1257': True,
        'use_four_group_ema_ghpa_post_fusion_dilated_1257_dw_gelu_pw': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Replace parallel post-fusion branches with a residual-free serial
    # coarse-to-fine mixer. It grows C/4 -> C/2 -> 3C/4 -> C, fuses each
    # accumulated feature with the next EMA group through a PWConv, applies
    # a stage-aware dilated DWConv and GELU at every step, then projects to
    # the block's output width. Rates are 7/5/2/1 at H/8, 5/3/2/1 at H/16,
    # and 2/2/1/1 at H/32.
    'ema-pyramid-post-fusion': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_serial_post_fusion_stage_aware': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Hybrid residual attention: x1/x2/x3 retain independent EMA residual
    # gates, while x4 receives GHPA's learned Pxy prior through a separate
    # channel-wise beta initialized at zero. Fusion and EGA v4 are unchanged.
    'ema-4-groups-3-ema-1-residual-pxy': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_residual_pxy_last_group': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Groups 1--3 retain Star's residual EMA. Group 4 instead uses the
    # paper GHPA XY prior directly: Y4 = X4 * Conv_xy(Upsample(Pxy)), with
    # no sigmoid, residual, alpha, or zero-initialized beta on that group.
    'star-three-ema-one-direct-pxy-last-group-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_direct_pxy_last_group': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Groups 1--2 use Star's residual EMA. Groups 3--4 directly multiply
    # their features by group-specific GHPA-style projectors of one shared
    # XY prior; they have no sigmoid, residual, alpha, or beta path.
    'star-two-ema-two-direct-shared-pxy-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_direct_shared_pxy_last_two_groups': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Control for the preceding two-direct-Pxy variant: groups 3--4 share
    # both Pxy and one GHPA-style DW -> GELU -> PW projector, hence use the
    # identical direct modulation. Groups 1--2 retain residual EMA.
    'star-two-ema-two-direct-shared-pxy-shared-projector-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_direct_shared_pxy_last_two_groups_shared_projector': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Group 1 retains Star's residual EMA. Groups 2--4 directly multiply
    # their features by independent GHPA-style projectors of one shared XY
    # prior; they have no sigmoid, residual, alpha, or beta path.
    'star-one-ema-three-direct-shared-pxy-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_direct_shared_pxy_last_three_groups': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Hybrid residual attention: x1/x2 use independent EMA residual gates;
    # x3/x4 use one shared GHPA Pxy prior, with a distinct channel-wise beta
    # per group. Fusion and EGA v4 are unchanged.
    'ema-4-groups-2-ema-2-shared-residual-pxy': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_residual_shared_pxy_last_two_groups': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Pair each EMA group with one shared-Pxy group: (x1, x3), (x2, x4).
    # Each pair is concat -> LN -> 1x1 Conv; their concatenation then uses
    # 1x1 Conv -> GELU -> DWConv3x3. EGA v4 remains unchanged.
    'ema-4-groups-2-ema-2-shared-residual-pxy-paired-fusion': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_residual_shared_pxy_last_two_groups': True,
        'use_four_group_ema_ghpa_paired_ema_pxy_fusion': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Finer-grained residual EMA: split each GHPA replacement into eight
    # independently parameterized EMA groups. The local PW -> GELU ->
    # DWConv3x3 projector, residual alpha, fusion, and EGA v4 are unchanged.
    'ema-8-groups': {
        'use_four_group_ema_ghpa': True,
        'use_eight_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Keep four EMA groups everywhere except decoder1, the sole GHPA block
    # with 64 input channels. It uses eight groups (eight channels per group)
    # while the remaining stages retain their original four-group EMA.
    'ema-4-groups-8-groups-at-deepest-stage': {
        'use_four_group_ema_ghpa': True,
        'use_eight_group_ema_ghpa_highest_channel_stage': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Dense-convolution control for the residual EMA above. The local
    # PW -> GELU -> DWConv3x3 projector in every EMA group is replaced by one
    # ordinary Conv3x3; no GELU follows that convolution. Coordinate gates,
    # EMA masking, residual alpha, GHPA fusion, and EGA v4 remain unchanged.
    'ema-4-groups-3x3': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_local_dense_conv3x3': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Precondition each EMA block with fixed multi-scale spatial context:
    # LN -> four DWConv3x3 branches at dilations (1, 2, 5, 7) -> concat ->
    # LN -> Conv1x1. The output then enters the unchanged residual EMA block.
    # The 1/2/5/7 schedule is deliberately used at every stage, including
    # the H/32 blocks.
    'ema-4-groups-dialated-1257': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_pre_dilated_1257': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Stage-aware counterpart of the pre-EMA multi-scale adapter above. The
    # adapter uses dilations (1, 2, 5, 7) at H/8 and H/16, then (1, 1, 2, 2)
    # at the three H/32 GHPA blocks. EMA itself remains unchanged.
    'ema-4-groups-dialted-1257-1122': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_pre_dilated_stage_aware': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Four-group residual EMA with stage-aware multi-scale local branches.
    # At 32x32 and 16x16, group dilations are (1, 2, 5, 7); at 8x8 they are
    # capped at (1, 1, 2, 2), avoiding excessive zero-padding at H/32.
    'four_groups_ema_stage_dialation_residua_ega_v4': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_stage_aware_dilation': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Same four-group residual EMA, but reverse its local branch to
    # DWConv3x3 -> GELU -> Conv1x1. Coordinate gates, EMA masking, residual
    # alpha, concat/LN/ldw fusion, and EGA v4 channel-wise alpha are unchanged.
    'four-group-ema-dw-gelu-pw-residual-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_local_depthwise_first': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Centered residual EMA for all x1/x2/x3/x4 groups. EMA masks are mapped
    # from [0, 1] to [-1, 1], while tanh(gamma) bounds the total feature scale
    # in (0, 2). Thus high-mask locations can be boosted and low-mask
    # locations suppressed, starting from the exact residual identity.
    'four-group-ema-pw-gelu-dw-centered-residual-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_centered_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Hybrid residual EMA/GHPA: x1/x2/x3 use identity-initialized EMA
    # residual gates; x4 stays exactly on GHPA's local PW -> GELU -> DWConv3x3
    # branch. Concat, post-concat LN, ldw, and EGA v4 are unchanged.
    'four-group-ema-pw-gelu-dw-residual-x4-ghpa-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_original_x4_local_branch': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Centered residual hybrid: EMA's x1/x2/x3 mask is mapped from [0, 1]
    # to [-1, 1], so high-mask locations can be boosted while low-mask
    # locations can be suppressed. tanh(gamma) keeps the total feature scale
    # in (0, 2); x4 remains the original GHPA local branch.
    'four-group-ema-pw-gelu-dw-centered-residual-x4-ghpa-ega-v4-channelwise-alpha': {
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_four_group_ema_ghpa_centered_residual_gates': True,
        'use_four_group_ema_ghpa_original_x4_local_branch': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Replace fixed GHPA priors and GSAB cross-share with input-adaptive axis
    # gates: x1 uses a pooled XY map; x2/x3 use pooled row/column descriptors.
    'input-adaptive-multi-axis-ghpa': {
        'input_adaptive_multi_axis_ghpa': True,
    },
    # Identity-initialized residual version of input-adaptive multi-axis GHPA.
    # It learns one scalar residual scale for each XY/ZX/ZY gate per block.
    'input-adaptive-multi-axis-ghpa-residual-gates': {
        'input_adaptive_multi_axis_ghpa': True,
        'input_adaptive_multi_axis_residual_gates': True,
    },
    # Restore directional cross-share only for x1, then add it to x1's
    # input-adaptive XY spatial gate. x2/x3 retain their axis-only gates.
    'input-adaptive-multi-axis-ghpa-x1-cross-share': {
        'input_adaptive_multi_axis_ghpa': True,
        'input_adaptive_multi_axis_x1_cross_share': True,
    },
    # Input-adaptive priors plus independent cross-share paths for all three
    # active groups. x2/x3 operate respectively on C-by-H and C-by-W
    # descriptors, each with its own 1x3, 3x1, and Q projectors.
    'input-adaptive-multi-axis-ghpa-x123-cross-share': {
        'input_adaptive_multi_axis_ghpa': True,
        'input_adaptive_multi_axis_x1_cross_share': True,
        'input_adaptive_multi_axis_x23_descriptor_cross_share': True,
    },
    # Image-adaptive mixture of the original coarse X1 spatial residual and
    # local-fusion residual. A zero-initialized GAP/GMP gate starts at 0.5.
    'gsab-cross-share-x1-spatial-pool-adaptive-fusion': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
        'cross_feature_x1_spatial_pool_local_fusion': True,
        'cross_feature_x1_spatial_pool_adaptive_fusion': True,
    },
    # X1's existing AvgPool(8x8) branch is paired with an AdaptiveMaxPool(8x8)
    # branch only where X1 is larger than 8x8. Both use the same projector;
    # separate LayerNorms are summed directly, without a learned fusion layer.
    'gsab-cross-share-x1-avg-max-spatial-pool': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
        'cross_feature_x1_avg_max_spatial_pool': True,
    },
    # X1 keeps the original 8x8 spatial branch in every GSAB. At the 32x32
    # and 16x16 blocks only, a second 16x16 AvgPool branch is normalized,
    # concatenated with the 8x8 branch, and fused by 1x1 convolution.
    'gsab-cross-share-x1-dual-resolution-spatial-pool': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
        'cross_feature_x1_dual_resolution_spatial_pool': True,
    },
    # Original GAB receptive-field rates are retained at every decoder stage.
    # Within a bridge, the 1 -> 2 -> 5 -> 7 branches are connected
    # sequentially: each later group receives the preceding branch output.
    'gridding-gab': {
        'gab_mode': 'gridding_gab',
        'gab_dilation_lists': ((1, 2, 5, 7),) * 5,
    },
    # Joint experiment: the X1 spatial-pool residual in GSAB and gridding GAB
    # throughout the decoder. All five GABs use identical (1, 2, 5, 7) rates.
    'gsab-cross-share-x1-spatial-pool-gridding-gab': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
        'gab_mode': 'gridding_gab',
        'gab_dilation_lists': ((1, 2, 5, 7),) * 5,
    },
    # Replace only GAB1/GAB2/GAB3 with a pooled spatial pyramid.  Each bridge uses
    # one full-resolution branch and AvgPool x2/x4/x8 branches, all followed
    # by DWConv3x3; pooled outputs are bilinearly restored before fusion.
    'gab-pooled-pyramid-shallow': {
        'gab_pooled_pyramid_stages': (1, 2, 3),
    },
    # Joint ablation: GSAB's original X1 spatial-pool residual plus the
    # shallow GAB pooled pyramid. GAB4/GAB5 retain the paper dilation paths.
    'gsab-cross-share-x1-spatial-pool-gab-pooled-pyramid-shallow': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
        'gab_pooled_pyramid_stages': (1, 2, 3),
    },
    # Reference spatial-prior structure: 3/3/3 feature kernels at every GHPA,
    # with DW -> GELU -> 1x1 channel mixing in feature and prior branches.
    'gsab': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'prior_channel_mixing': True,
    },
    # Directional feature projectors only: omit spatial prior P and all prior
    # modulation, yielding Y_i = F_i,1x3 + F_i,3x1 for i in {1, 2, 3}.
    'gsab-feature-only': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
    },
    # For each of x1/x2/x3 independently, pool Xi to 8x8 and generate raw
    # horizontal and vertical depthwise gates.  The horizontal gate modulates
    # Fy and the vertical gate modulates Fx; there is no shared gate and no
    # Xi * Mi spatial-residual branch.
    'gsab-pooled-cross-axis-gate': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'pooled_cross_axis_gate': True,
    },
    # The pooled cross-axis gates above plus an independent coarse spatial
    # residual Xi * Mi for every directional group i in {1, 2, 3}.
    'gsab-pooled-cross-axis-gate-spatial-residual': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'pooled_cross_axis_gate': True,
        'pooled_cross_axis_spatial_residual': True,
    },
    # Feature-only dual cross-axis QKV attention.  For each x1/x2/x3 group,
    # horizontal features query vertical features along width and vice versa
    # along height.  The 1x1 Q/K/V/output projectors are shared across the
    # three groups.  Its residual scale starts at zero, so initialization is
    # exactly the feature-only ablation.
    'gsab-cross-qkv': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_qkv_attention': True,
        'share_cross_feature_projector': True,
    },
    # Feature-only cross-direction gating. A single 1x1 projector in each
    # GSAB block is reused for the x1/x2/x3 groups and both directions.
    'gsab-cross-feature-gate-shared-projection': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
    },
    # Controlled cross-share/EGA interaction experiment.  Retain the
    # feature-only shared cross-direction gate used by
    # ``gsab-cross-feature-gate-shared-projection`` and add EGA v4 at the E1
    # and E2 skips.  The channel-wise, zero-initialized alpha is used for the
    # EGA residual.  Do not enable ``use_original_ghpa`` here: that would
    # replace the cross-share GHPA path and confound this comparison.
    'gsab-cross-share-only-ega-v4-channelwise-alpha': {
        'bridge': True,
        'gt_ds': True,
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    },
    # Match the standard feature-only cross-share gate, but form each
    # directional feature as 1x1 channel mixing -> GELU -> directional
    # depth-wise convolution. x4 already uses this pointwise-first order in
    # its paper-local branch and is therefore unchanged.
    'gsab-cross-share-pointwise-first': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'feature_pointwise_first': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
    },
    # One axial receptive-field scale per directional group in every GHPA:
    # x1 uses 3, x2 uses 7, and x3 uses 11. x4 retains its paper DW branch.
    'gsab-cross-share-axial-3711': {
        'ghpa_feature_kernel_sizes': (3, 7, 11),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
    },
    # Cross share plus an XY branch for x1 only: adaptive average-pool to
    # 8x8, DWConv3x3 -> GELU -> Conv1x1, bilinear upsample, and multiplication
    # with x1. Its result is added to x1's regular cross-share fusion.
    'gsab-cross-share-x1-spatial-pool': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
    },
    # Replace X1's AdaptiveAvgPool(8x8) context with EGE-style fixed-window
    # MaxPool. The kernel/stride schedule follows 32x32/16x16/8x8 maps:
    # 3/2/1, respectively. The DWConv3x3 -> GELU -> Conv1x1 projector and
    # bilinear restoration are unchanged.
    'gsab-cross-share-x1-spatial-maxpool2d-321': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
        'x1_spatial_max_pool_strides': (3, 2, 1),
    },
    # Match the fixed 3/2/1 spatial-context schedule above, but average each
    # non-overlapping window instead of retaining its maximum activation.
    'gsab-cross-share-x1-spatial-avgpool2d-321': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
        'x1_spatial_max_pool_strides': (3, 2, 1),
        'x1_spatial_fixed_pool_mode': 'avg',
    },
    # Fuse all four ordinary GSAB outputs before spatial modulation. A 1x1
    # mixed feature is split in half: one half receives fixed-window AvgPool
    # 3/2/1 context and the other is modulated by a learned XY prior. Both
    # residual modulations are concatenated, normalized as one tensor, and
    # 1x1 fused. The usual GHPA output LN is deliberately not used.
    'gsab-cross-share-hybrid-avgpool-prior-321': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_hybrid_avgpool_prior': True,
        'x1_spatial_max_pool_strides': (3, 2, 1),
    },
    # The fixed AvgPool 3/2/1 X1 residual with a separate learned coefficient
    # in every GHPA block: cross-share + alpha * (X1 * mask), 0 < alpha < 1.
    # alpha starts at sigmoid(12), effectively preserving the unscaled branch.
    'gsab-cross-share-x1-spatial-avgpool2d-321-learnable-scale': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
        'x1_spatial_max_pool_strides': (3, 2, 1),
        'x1_spatial_fixed_pool_mode': 'avg',
        'cross_feature_x1_spatial_pool_learnable_scale': True,
    },
    # Preserve the X1 fixed AvgPool 3/2/1 branch unchanged. X2 receives a
    # separate spatial residual: fixed Sobel magnitude sqrt(Gx² + Gy²) ->
    # DWConv3x3 -> GELU -> Conv1x1. Its output is X2 * Mask2 and is added to
    # X2's ordinary cross-share fusion.
    'gsab-cross-share-x1-spatial-avgpool2d-321-x2-sobel-residual': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
        'x1_spatial_max_pool_strides': (3, 2, 1),
        'x1_spatial_fixed_pool_mode': 'avg',
        'cross_feature_x2_sobel_residual': True,
    },
    # Keep the fixed AvgPool 3/2/1 context and its original projector. A
    # parallel fixed depth-wise Sobel Gx/Gy branch is mixed to C channels,
    # then concatenated directly with the restored AvgPool map and fused by a
    # second 1x1 convolution to form the X1 spatial mask. No normalization is
    # used, so the pooling branch retains its original activation scale.
    'gsab-cross-share-x1-spatial-avgpool2d-321-sobel-fusion': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
        'x1_spatial_max_pool_strides': (3, 2, 1),
        'x1_spatial_fixed_pool_mode': 'avg',
        'cross_feature_x1_spatial_pool_sobel_fusion': True,
    },
    # Keep the fixed AvgPool 3/2/1 context, but bound its restored spatial
    # mask to [0, 1] before it modulates X1.  This isolates mask bounding
    # from the later residual-alpha ablation.
    'gsab-cross-share-x1-spatial-avgpool2d-321-sigmoid': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
        'x1_spatial_max_pool_strides': (3, 2, 1),
        'x1_spatial_fixed_pool_mode': 'avg',
        'cross_feature_x1_spatial_pool_sigmoid': True,
    },
    # Combine the fixed-window AvgPool schedule above with the ordinary
    # local-fusion-LN residual.  X1 receives a local DWConv3x3 map and a
    # restored coarse AvgPool map; separate LayerNorms precede their 1x1
    # fusion.  This deliberately excludes the axial local-fusion variants.
    'gsab-cross-share-x1-spatial-avgpool2d-321-local-fusion-ln': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
        'x1_spatial_max_pool_strides': (3, 2, 1),
        'x1_spatial_fixed_pool_mode': 'avg',
        'cross_feature_x1_spatial_pool_local_fusion': True,
    },
    # Four-group cross-share with an additive local dilated branch after each
    # group fusion.  There is no X1 spatial-pool branch.  Dilation rates are
    # resolution-aware: (7,5,2,1) at 32x32, (3,2,1,1) at 16x16, and all ones
    # at 8x8; X4 therefore cross-shares and retains a local rate-1 residual.
    'gsab-cross-share-all-groups-dilated-local-7521': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_gate_all_groups': True,
        'cross_feature_all_groups_dilated_local': True,
        'cross_feature_all_groups_dilation_rate_schedule': (
            (7, 5, 2, 1), (3, 2, 1, 1), (1, 1, 1, 1),
        ),
    },
    # Extend the all-group cross-share + dilated-local ablation above with an
    # X4-only fixed-window AvgPool residual at 3/2/1. The restored XY mask is
    # multiplied by X4 and added to its cross-share and dilated-local output.
    'gsab-cross-share-all-groups-dilated-local-7521-x4-avgpool2d-321': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_gate_all_groups': True,
        'cross_feature_all_groups_dilated_local': True,
        'cross_feature_all_groups_dilation_rate_schedule': (
            (7, 5, 2, 1), (3, 2, 1, 1), (1, 1, 1, 1),
        ),
        'cross_feature_all_groups_x4_avg_pool': True,
        'cross_feature_all_groups_x4_avg_pool_strides': (3, 2, 1),
    },
    # Apply fixed-window AvgPool2d and MaxPool2d in parallel at 3/2/1,
    # normalize each pooled map, concatenate them, and learn a 2C-to-C
    # pointwise fusion before the standard DWConv3x3 -> GELU -> Conv1x1 mask.
    'gsab-cross-share-x1-spatial-avg-maxpool2d-ln-fusion-321': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
        'x1_spatial_max_pool_strides': (3, 2, 1),
        'cross_feature_x1_fixed_avg_max_pool_fusion': True,
    },
    # Keep X1's fixed-window 3/2/1 MaxPool branch, but use progressively
    # wider axial feature kernels for its three cross-share groups in every
    # GHPA: x1 uses 1x3/3x1, x2 uses 1x5/5x1, and x3 uses 1x7/7x1. The
    # shared 1x1 cross-feature gate is unchanged.
    'gsab-cross-share-x1-spatial-maxpool2d-321-axial357': {
        'ghpa_feature_kernel_sizes': (3, 5, 7),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
        'x1_spatial_max_pool_strides': (3, 2, 1),
    },
    # Same fixed-window MaxPool branch, but use 2/2/1 at the
    # 32x32/16x16/8x8 maps to retain a denser 16x16 context at 32x32.
    'gsab-cross-share-x1-spatial-maxpool2d-221': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
        'x1_spatial_max_pool_strides': (2, 2, 1),
    },
    # Extend the 2/2/1 fixed-window MaxPool spatial residual from x1 to all
    # three directional groups. X1, x2, and x3 keep independent spatial
    # projectors, then each residual is added to its own cross-share fusion.
    'gsab-cross-share-x123-spatial-maxpool2d-221': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x123_spatial_pool': True,
        'x1_spatial_max_pool_strides': (2, 2, 1),
    },
    # Cross share plus an XY branch for x1 only: adaptive max-pool to 8x8,
    # DWConv3x3 -> GELU -> Conv1x1, bilinear upsample, and multiplication
    # with x1.  Its result is added to x1's regular cross-share fusion.
    'gsab_cross_share_x1_maxpool_8x8': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
        'cross_feature_x1_spatial_max_pool': True,
    },
    # Keep X1's 8x8 MaxPool branch in encoder GHPA blocks only. At every
    # decoder scale, replace GAB with direct EGA fusion followed by four
    # DWConv branches (dilation 1/2/5/7), per-branch LayerNorm, and a 1x1 mix.
    'gsab-x1-maxpool-encoder-ega-multidilation-fusion': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
        'cross_feature_x1_spatial_max_pool': True,
        'use_ega_decoder_multidilation_fusion': True,
    },
    # Keep the MaxPool(8x8) X1 residual, but factor its final pointwise
    # C/4-to-C/4 projector into C/4 -> ceil(C/16) -> C/4. No activation is
    # inserted between the pointwise layers, so this remains a true low-rank
    # projection following the original DWConv3x3 -> GELU transform.
    'gsab-cross-share-x1-spatial-maxpool-lowrank': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
        'cross_feature_x1_spatial_max_pool': True,
        'cross_feature_x1_spatial_low_rank_projection': True,
    },
    # X1's two-resolution residual: X1 multiplies each DWConv3x3 output at
    # native and AvgPool x2 half resolution before their LayerNorm, then the
    # normalized maps are concatenated, mixed back to C, and added to cross share.
    'gsab-cross-share-x1-half-resolution-pool-fusion': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_half_resolution_pool_fusion': True,
    },
    # The same X1 half-resolution fusion, but each local/pooled spatial map
    # is generated by DWConv3x3 -> GELU -> Conv1x1 before X1 multiplication
    # and LayerNorm.
    'gsab-cross-share-x1-half-resolution-pool-projected-fusion': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_half_resolution_pool_projected_fusion': True,
    },
    # The projected X1 fusion with fixed 8x8 average-pooled context instead
    # of a half-resolution context map.
    'gsab-cross-share-x1-8x8-pool-projected-fusion': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_fixed8_pool_projected_fusion': True,
    },
    # Four processed group outputs form one learned weighted summary. Its
    # MaxPool(8x8) context is transformed by DWConv3x3 -> GELU -> Conv1x1
    # (C/4 to C) and modulates the concatenated groups before norm2 + LDW.
    'gsab-cross-share-group-weighted-maxpool-fusion': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_group_weighted_max_pool_fusion': True,
    },
    # Compress C-channel fusion to C/4 at native resolution, then obtain a
    # coarse MaxPool(8x8) context. DWConv3x3 -> GELU -> Conv1x1(C/4 to C)
    # creates M, and the residual modulation is fusion * (1 + M).
    'gsab-cross-share-fusion-bottleneck-maxpool': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_fusion_bottleneck_max_pool': True,
    },
    # Concatenate all four processed groups, use a 1x1 C-to-C/4 bottleneck,
    # then apply EGE-style fixed MaxPool2d windows (3/2/1 at 32/16/8 maps).
    # DWConv3x3 -> GELU -> Conv1x1 restores C channels for F + F * M.
    'gsab-cross-share-fusion-bottleneck-maxpool2d-321': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_fusion_bottleneck_max_pool': True,
        'fusion_bottleneck_max_pool_strides': (3, 2, 1),
    },
    # Join x1/x2/x3/x4 into Z, then generate a raw C-channel mask from Z:
    # one half uses learned DWConv stride-2 context; the other fuses AvgPool2d
    # and MaxPool2d. The restored mask is applied as Z + Z * M, so this is a
    # standalone four-group spatial block rather than a cross-share variant.
    'gsab-cross-share-fusion-dualpool-downsample-mask': {
        'cross_feature_fusion_dual_pool_downsample_mask': True,
        # Retain the paper GAB: independent 1/2/5/7 branches in all bridges.
        'gab_mode': 'independent',
        'gab_dilation_lists': ((1, 2, 5, 7),) * 5,
        'gab_pooled_pyramid_stages': (),
    },
    # Same four-group Z-mask module, but bound the restored mask with sigmoid
    # before modulation: Z + Z * sigmoid(M).
    'gsab-cross-share-fusion-dualpool-downsample-sigmoid-mask': {
        'cross_feature_fusion_dual_pool_downsample_mask_sigmoid': True,
        # Retain the paper GAB: independent 1/2/5/7 branches in all bridges.
        'gab_mode': 'independent',
        'gab_dilation_lists': ((1, 2, 5, 7),) * 5,
        'gab_pooled_pyramid_stages': (),
    },
    # Controlled variant of the sigmoid dual-pool mask block: remove only
    # the LayerNorm immediately after the learned branch's stride-two DWConv.
    # The pooling branch, mask fusion, sigmoid gate, GAB, and decoder are
    # intentionally identical to the sigmoid dual-pool reference.
    'dualpool-sigmoid-no-learned-norm': {
        'cross_feature_fusion_dual_pool_downsample_mask_sigmoid': True,
        'cross_feature_fusion_dual_pool_learned_branch_norm': False,
        'gab_mode': 'independent',
        'gab_dilation_lists': ((1, 2, 5, 7),) * 5,
        'gab_pooled_pyramid_stages': (),
    },
    # Project to C_out before splitting Z into four groups. Three groups use
    # stride-two DWConv context at dilation 1/2/5; the fourth fuses AvgPool2d
    # and MaxPool2d. The restored sigmoid mask gates Z as Z + Z * sigmoid(M).
    'tridilated-dualpool-sigmoid-gate': {
        'cross_feature_fusion_tridilated_dual_pool_sigmoid_gate': True,
        # Retain the paper GAB: independent 1/2/5/7 branches in all bridges.
        'gab_mode': 'independent',
        'gab_dilation_lists': ((1, 2, 5, 7),) * 5,
        'gab_pooled_pyramid_stages': (),
    },
    # Apply feature-only cross-share with pointwise-first x1/x2/x3
    # projectors before the tri-dilated dual-pool sigmoid gate; no Z4 router.
    'tridilated-dualpool-sigmoid-cross-share-pointwise-first': {
        'cross_feature_fusion_tridilated_dual_pool_sigmoid_gate': True,
        'cross_feature_fusion_tridilated_dual_pool_cross_share_pointwise_first': True,
        'gab_mode': 'independent',
        'gab_dilation_lists': ((1, 2, 5, 7),) * 5,
        'gab_pooled_pyramid_stages': (),
    },
    # Combine the strongest full-width GHPA candidate with EGA v4 at the E1
    # and E2 skips. EGA's residual scale is learned independently for each
    # encoder channel and starts at zero, so both EGA blocks are identities at
    # initialization. This is intentionally not a GHPA-only entry.
    'tridilated-dualpool-sigmoid-cross-share-pointwise-first-ega-v4-channelwise-alpha': {
        'bridge': True,
        'gt_ds': True,
        'cross_feature_fusion_tridilated_dual_pool_sigmoid_gate': True,
        'cross_feature_fusion_tridilated_dual_pool_cross_share_pointwise_first': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'gab_mode': 'independent',
        'gab_dilation_lists': ((1, 2, 5, 7),) * 5,
        'gab_pooled_pyramid_stages': (),
    },
    # x1/x2/x3 use pointwise-first cross-share. Its output Z is refined as a
    # whole: AvgPool2d -> DWConv3x3 -> GELU -> pointwise Conv generates a
    # C-channel sigmoid mask. A raw, zero-initialized channel-wise residual
    # alpha gates Z * mask. EGA v4 retains its independent channel-wise alpha.
    'cross-share-pointwise-first-avgpool-gate-ega-v4-channelwise-alpha': {
        'bridge': True,
        'gt_ds': True,
        'cross_feature_fusion_cross_share_avgpool_gate_channelwise_alpha': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
        'gab_mode': 'independent',
        'gab_dilation_lists': ((1, 2, 5, 7),) * 5,
        'gab_pooled_pyramid_stages': (),
    },
    # Normalize and split the original C_in feature before tri-dilated
    # dual-pool gating, then apply pointwise-first cross-share. The gate has
    # no input 1x1 projection, so Cross-Share performs the only C_in -> C_out
    # width change in each GHPA block.
    'tridilated-dualpool-sigmoid-first-cross-share-pointwise-first': {
        'cross_feature_fusion_tridilated_dual_pool_sigmoid_gate': True,
        'cross_feature_fusion_tridilated_dual_pool_sigmoid_first_cross_share_pointwise_first': True,
        'gab_mode': 'independent',
        'gab_dilation_lists': ((1, 2, 5, 7),) * 5,
        'gab_pooled_pyramid_stages': (),
    },
    # Apply full pointwise-first cross-share -> tri-dilated processing only
    # at E4 (the H/8 feature map). Every other GHPA remains the full-width
    # tri-dilated sigmoid reference.
    'tridilated-dualpool-sigmoid-cross-share-pointwise-first-encoder4-only': {
        'cross_feature_fusion_tridilated_dual_pool_sigmoid_gate': True,
        'cross_feature_fusion_tridilated_dual_pool_cross_share_pointwise_first_encoder4_only': True,
        'gab_mode': 'independent',
        'gab_dilation_lists': ((1, 2, 5, 7),) * 5,
        'gab_pooled_pyramid_stages': (),
    },
    # First apply feature-only cross-share with the original DW-first
    # directional projectors, then use z4's projected dual-pool tensor to
    # route the dilation-1/2/5 maps. The zero-initialized router starts with
    # a unit weight for every dilated branch.
    'tridilated-dualpool-sigmoid-z4-router': {
        'cross_feature_fusion_tridilated_dual_pool_sigmoid_gate': True,
        'cross_feature_fusion_tridilated_dual_pool_z4_router': True,
        'gab_mode': 'independent',
        'gab_dilation_lists': ((1, 2, 5, 7),) * 5,
        'gab_pooled_pyramid_stages': (),
    },
    # Same routed cross-share architecture, but x1/x2/x3 use pointwise-first
    # directional projectors rather than the DW-first reference projectors.
    'tridilated-dualpool-sigmoid-z4-router-cross-share-pointwise-first': {
        'cross_feature_fusion_tridilated_dual_pool_sigmoid_gate': True,
        'cross_feature_fusion_tridilated_dual_pool_z4_router': True,
        'cross_feature_fusion_tridilated_dual_pool_z4_router_cross_share_pointwise_first': True,
        'gab_mode': 'independent',
        'gab_dilation_lists': ((1, 2, 5, 7),) * 5,
        'gab_pooled_pyramid_stages': (),
    },
    # Keep the x1-only 8x8 spatial residual, but process x4 with its own
    # horizontal/vertical feature projectors and the shared cross gate, just
    # like x2/x3. This replaces x4's independent 1x1 -> DWConv3x3 branch.
    'gsab-cross-share-x1-spatial-pool-all-groups': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
        'cross_feature_gate_all_groups': True,
    },
    # Keep x1's cross-share + 8x8 spatial residual. Replace the directional
    # x2/x3 paths and paper x4 branch with independent local projectors:
    # DWConv3x3 -> GELU -> Conv1x1 for each of x2, x3, and x4.
    'gsab-cross-share-x1-spatial-pool-x234-local-projectors': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
        'cross_feature_x234_local_projectors': True,
    },
    # Replace X1's direct X1 * M1 spatial residual with a local/coarse
    # fusion.  Separate LayerNorms balance Local(X1) and the pooled map M1
    # before R1 mixes them; Y1 then adds X1 * R1 to cross-share fusion.
    'gsab-cross-share-x1-spatial-pool-local-fusion': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
        'cross_feature_x1_spatial_pool_local_fusion': True,
    },
    # Keep the ordinary local-fusion-LN branch: LN(LocalProjection(X1)) is
    # fused with LN(CoarseProjection(X1)). Only the coarse input changes from
    # AdaptiveAvgPool(8x8) to AdaptiveMaxPool(8x8); this is not the axial
    # LN(H1 + V1) local-fusion variant.
    'gsab-cross-share-x1-spatial-maxpool-local-fusion-ln': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
        'cross_feature_x1_spatial_max_pool': True,
        'cross_feature_x1_spatial_pool_local_fusion': True,
    },
    # Use the existing axial GSAB features as X1's local map: LN(H1 + V1)
    # is fused with the normalized 8x8 coarse map. No local 3x3 projector.
    'gsab-cross-share-x1-spatial-pool-axial-local-fusion-ln': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
        'cross_feature_x1_spatial_pool_local_fusion': True,
        'cross_feature_x1_spatial_pool_axial_local_fusion': True,
    },
    # MaxPool local-fusion variant whose axial local map is a learned convex
    # sum: LN(sigmoid(a) * H1 + (1 - sigmoid(a)) * V1). One scalar a per
    # GHPA block starts at zero, i.e. the equal-weight axial sum.
    'gsab-cross-share-x1-spatial-maxpool-axial-weighted-sum-ln': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
        'cross_feature_x1_spatial_max_pool': True,
        'cross_feature_x1_spatial_pool_local_fusion': True,
        'cross_feature_x1_spatial_pool_axial_weighted_sum': True,
    },
    # Apply the same coarse XY refinement to every directional group.  x1,
    # x2, and x3 have independent pool -> DWConv3x3 -> GELU -> Conv1x1
    # projectors; each residual is added to its own cross-share fusion.
    'gsab-self-prior-plus-feature-plus-sigmoid-cross-share': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x123_spatial_pool': True,
    },
    # Start as X1-only self-prior injection and let each GHPA block learn
    # whether to admit x2/x3 spatial residuals.  Alpha starts at [1, 1e-5, 1e-5].
    'gsab-self-prior-plus-feature-plus-sigmoid-cross-share-alpha': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x123_spatial_pool': True,
        'cross_feature_x123_spatial_alpha': True,
    },
    # Keep x1/x2/x3 as ordinary sigmoid cross-share.  Add a single coarse XY
    # spatial residual to the otherwise independent x4 branch: Y4 = D4 + S4.
    'gsab-cross-share-x4-spatial-pool': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x4_spatial_pool': True,
    },
    # Same self-prior + feature + cross-share architecture, except the shared
    # cross-feature projector is used directly rather than through sigmoid.
    'gsab-self-prior-plus-feature-plus-cross-share': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x123_spatial_pool': True,
        'cross_feature_gate_sigmoid': False,
    },
    # Spatial-only control for the x123 spatial-pool ablation.  It removes
    # the directional feature paths and cross-share fusion entirely: Yi = Si.
    'gsab-cross-share-x123-spatial-only': {
        'cross_feature_x123_spatial_only': True,
    },
    # Add independent feature-only paths to self-prior-only.  For each of
    # x1/x2/x3: Yi = Fi,1x3 + Fi,3x1 + Si.  There is no cross-share gate.
    'gsab-self-prior-plus-feature': {
        'cross_feature_x123_spatial_feature_only': True,
    },
    # Same X1 spatial branch, but use a bounded [0, 1] spatial gate before
    # multiplying X1 and add it directly to the cross-share fusion.
    'gsab-cross-share-x1-spatial-pool-sigmoid-no-alpha': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
        'cross_feature_x1_spatial_pool_sigmoid': True,
    },
    # Same bounded X1 spatial gate, but a per-block alpha starts at zero.
    # This begins as ordinary cross share and learns whether to inject the
    # spatial branch.
    'gsab-cross-share-x1-spatial-pool-sigmoid-alpha': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
        'cross_feature_x1_spatial_pool_sigmoid': True,
        'cross_feature_x1_spatial_pool_alpha': True,
    },
    # Preserve the shared sigmoid gate and add an independent identity-
    # initialized 1x1 channel mixer after H_i + V_i for each x1/x2/x3 group.
    'gsab-cross-share-postmix': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_postmix': True,
    },
    # Preserve the shared sigmoid gate, then give each x1/x2/x3 group its own
    # local post-fusion mixer: DWConv3x3 -> GELU -> Conv1x1.
    'gsab-cross-share-local-postmix': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_local_postmix': True,
    },
    # Apply the same shared sigmoid cross-feature gate to all four channel
    # groups.  x4 therefore uses directional feature branches instead of its
    # separate depthwise branch.
    'gsab-cross-share-all-groups': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_gate_all_groups': True,
    },
    # Preserve the shared sigmoid cross gate, then learn a residual fusion of
    # its horizontal/vertical outputs: x_i + Conv1x1([H_i, V_i]).  The fusion
    # projector is shared across x1/x2/x3 in each GHPA block.
    'gsab-cross-share-residual': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_residual_fusion': True,
    },
    # Target-oriented local cross gates. The DWConv(1x3) projector receives
    # F_y to gate F_x; the DWConv(3x1) projector receives F_x to gate F_y.
    # Both projectors are shared across x1/x2/x3, but not with each other.
    'gsab-cross-axel-attention': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_gate_kernel': 'directional',
    },
    # Local cross gate with DWConv(3x3) -> GELU -> 1x1.  One projector is
    # shared by both directions and by x1/x2/x3 in every GSAB block.
    'gsab-cross-spatial-attention': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_gate_kernel': 'spatial',
    },
    # Cross-feature gating with zero-initialized residual scales. This starts
    # exactly as feature-only and learns whether to amplify or suppress each
    # cross-direction gate.
    'gsab-cross-shared-gated': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_residual_scaling': True,
    },
    # As above, but x1, x2, and x3 have independent 1x1 gate projectors.
    'gsab-cross-feature-gate-separate-projection': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': False,
    },
    # Same-axis prior modulation: 1x3 features use the 1x3 prior and 3x1
    # features use the 3x1 prior, instead of GSAB's cross-axis pairing.
    'gsab-same-axis-prior': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'prior_channel_mixing': True,
        'cross_axis_modulation': False,
    },
    # GSAB with bounded, residual spatial modulation.  Each directional
    # prior is sigmoid-normalized and has a learnable gate initialized at 0.
    'gsab-gated': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'prior_channel_mixing': True,
        'gated_spatial_modulation': True,
    },
    # x1, x2, and x3 share one directional feature projector per GSAB block;
    # spatial-prior projectors remain group-specific.
    'gsab-shared-projection': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'prior_channel_mixing': True,
        'share_feature_projectors': True,
    },
    # Parameter-reduced GSAB with the same bounded residual modulation as
    # gsab-gated. Feature projectors are shared; prior projectors are not.
    'gsab-shared-projection-gated': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'prior_channel_mixing': True,
        'share_feature_projectors': True,
        'gated_spatial_modulation': True,
    },
}

# These experiments isolate changes inside GHPA/cross-share.  Their decoder
# GAB configuration must remain the baseline configuration, and EGA must not
# be enabled through command-line flags.
GHPA_ONLY_ABLATIONS = frozenset({
    'four-group-mca-37',
    # Feature-only directional cross-share.  Like the spatial variants below,
    # this changes GHPA only and must keep the paper GAB/decoder unchanged.
    'gsab-cross-feature-gate-shared-projection',
    'gsab-cross-share-pointwise-first',
    'gsab-cross-share-axial-3711',
    'gsab-cross-share-x1-spatial-maxpool2d-321-axial357',
    'gsab-cross-share-x1-spatial-avgpool2d-321',
    'gsab-cross-share-hybrid-avgpool-prior-321',
    'gsab-cross-share-x1-spatial-avgpool2d-321-learnable-scale',
    'gsab-cross-share-x1-spatial-avgpool2d-321-x2-sobel-residual',
    'gsab-cross-share-x1-spatial-avgpool2d-321-sobel-fusion',
    'gsab-cross-share-x1-spatial-avgpool2d-321-sigmoid',
    'gsab-cross-share-x1-spatial-avgpool2d-321-local-fusion-ln',
    'gsab-cross-share-all-groups-dilated-local-7521',
    'gsab-cross-share-all-groups-dilated-local-7521-x4-avgpool2d-321',
    'gsab-cross-share-x1-spatial-avg-maxpool2d-ln-fusion-321',
    'dualpool-sigmoid-no-learned-norm',
    'tridilated-dualpool-sigmoid-gate',
    'tridilated-dualpool-sigmoid-cross-share-pointwise-first',
    'tridilated-dualpool-sigmoid-first-cross-share-pointwise-first',
    'tridilated-dualpool-sigmoid-cross-share-pointwise-first-encoder4-only',
    'tridilated-dualpool-sigmoid-z4-router',
    'tridilated-dualpool-sigmoid-z4-router-cross-share-pointwise-first',
})

# These settings define the unmodified paper network outside GHPA.  Keep them
# explicit so a GHPA-only experiment cannot silently inherit a decoder/GAB/EGA
# change from a future config or ablation entry.
GHPA_ONLY_BASELINE_MODEL_SETTINGS = {
    'bridge': True,
    'gt_ds': True,
    'gab_pooled_pyramid_stages': (),
    'gab_mode': 'independent',
    'gab_dilation_lists': ((1, 2, 5, 7),) * 5,
    'use_ega_v2': False,
    'use_ega_v4': False,
    'use_ega_v4_e2_only': False,
    'use_ega_v4_channelwise_alpha': False,
    'use_ega_decoder_multidilation_fusion': False,
    'use_ega_split_sequential_context': False,
    'use_ega_split_post_cbam_dilation': False,
}

# Backward-compatible aliases for commands created before the experiments were
# renamed. New runs should use the two attention names above.
ABLATION_OPTIONS['gsab-cross-directional-local-shared'] = (
    ABLATION_OPTIONS['gsab-cross-axel-attention']
)
ABLATION_OPTIONS['gsab-cross-3x3-local-shared'] = (
    ABLATION_OPTIONS['gsab-cross-spatial-attention']
)


def configure_run(config, args):
    """Apply command-line run settings before configuration is logged."""
    # Keep experiment defaults in config_setting.py, but retain optional CLI
    # overrides for one-off ablations.
    config.rank_loss_weight = (
        config.rank_loss_weight
        if args.rank_loss_weight is None else args.rank_loss_weight
    )
    config.rank_loss_k = (
        config.rank_loss_k if args.rank_loss_k is None else args.rank_loss_k
    )
    config.rank_loss_margin = (
        config.rank_loss_margin
        if args.rank_loss_margin is None else args.rank_loss_margin
    )
    if args.rank_loss_pre_final is not None:
        config.rank_loss_pre_final = args.rank_loss_pre_final
    config.rank_foreground_threshold_weight = (
        config.rank_foreground_threshold_weight
        if args.rank_foreground_threshold_weight is None
        else args.rank_foreground_threshold_weight
    )
    config.rank_background_threshold_weight = (
        config.rank_background_threshold_weight
        if args.rank_background_threshold_weight is None
        else args.rank_background_threshold_weight
    )
    if not 0.0 <= args.small_lesion_alpha <= 1.0:
        raise ValueError('small_lesion_alpha must be in [0, 1]')
    if not 0.0 <= args.bce_tversky_alpha <= 1.0:
        raise ValueError('bce_tversky_alpha must be in [0, 1]')
    if not 0.0 <= args.bce_tversky_beta <= 1.0:
        raise ValueError('bce_tversky_beta must be in [0, 1]')
    if args.bce_tversky_alpha + args.bce_tversky_beta <= 0.0:
        raise ValueError(
            'bce_tversky_alpha and bce_tversky_beta cannot both be zero'
        )
    if not 0.0 <= args.small_lesion_tversky_blend_weight <= 1.0:
        raise ValueError('small_lesion_tversky_blend_weight must be in [0, 1]')
    if config.rank_loss_weight < 0.0:
        raise ValueError('rank_loss_weight must be non-negative')
    if config.rank_loss_k < 1:
        raise ValueError('rank_loss_k must be at least one')
    if config.rank_loss_margin < 0.0:
        raise ValueError('rank_loss_margin must be non-negative')
    if config.rank_foreground_threshold_weight < 0.0:
        raise ValueError(
            'rank_foreground_threshold_weight must be non-negative'
        )
    if config.rank_background_threshold_weight < 0.0:
        raise ValueError(
            'rank_background_threshold_weight must be non-negative'
        )
    if (args.no_size_aware_group_balance
            and not args.size_aware_tversky_loss):
        raise ValueError(
            '--no-size-aware-group-balance requires '
            '--size-aware-tversky-loss'
        )
    tversky_loss_flags = (
        args.area_adaptive_tversky_loss,
        args.continuous_size_tversky_loss,
        args.size_aware_tversky_loss,
        args.four_group_tversky_loss,
        args.four_group_extreme_tversky_loss,
        args.four_group_extreme_strong_tversky_loss,
        args.extreme_10_50_tversky_loss,
        args.small_lesion_tversky_blend,
        args.bce_tversky_loss,
        args.bce_focal_tversky_loss,
    )
    if sum(tversky_loss_flags) > 1:
        raise ValueError(
            'Select only one BCE + Tversky loss variant'
        )
    if args.rank_loss and any(tversky_loss_flags):
        raise ValueError(
            '--rank-loss is implemented for the default BCE + Dice criterion; '
            'do not combine it with a Tversky-loss variant'
        )
    if config.rank_loss_pre_final and not args.rank_loss:
        raise ValueError('--rank-loss-pre-final requires --rank-loss')
    if (args.ega_split_sequential_context
            and args.ega_split_post_cbam_dilation):
        raise ValueError(
            'Select only one channel-split EGA decoder replacement variant'
        )
    if (args.ghpa_ablation in GHPA_ONLY_ABLATIONS
            and (args.ega_v2 or args.ega_v4 or args.ega_v4_e2_only
                 or args.ega_v4_channelwise_alpha
                 or args.ega_split_sequential_context
                 or args.ega_split_post_cbam_dilation)):
        raise ValueError(
            f"{args.ghpa_ablation} is a GHPA-only ablation and cannot be "
            "combined with EGA"
        )
    config.model_config = dict(config.model_config)
    config.model_config.update(ABLATION_OPTIONS[args.ghpa_ablation])
    if args.ega_v2:
        config.model_config['use_ega_v2'] = True
    if args.ega_v4 or args.ega_v4_e2_only or args.ega_v4_channelwise_alpha:
        config.model_config['use_ega_v4'] = True
    if args.ega_v4_e2_only:
        config.model_config['use_ega_v4_e2_only'] = True
    if args.ega_v4_channelwise_alpha:
        config.model_config['use_ega_v4_channelwise_alpha'] = True
    if args.ega_split_sequential_context:
        config.model_config['use_ega_split_sequential_context'] = True
    if args.ega_split_post_cbam_dilation:
        config.model_config['use_ega_split_post_cbam_dilation'] = True
    boundary_weight = (
        args.boundary_loss_weight if args.boundary_supervision else 0.0
    )
    if args.continuous_size_tversky_loss:
        config.criterion = GT_BceContinuousSizeTverskyLoss(
            wb=1.0,
            wo=1.0,
            alpha_small=0.6,
            alpha_large=0.5,
            area_median=(
                args.continuous_size_tversky_area_median
                if args.continuous_size_tversky_area_median is not None
                else 0.1
            ),
            tau=args.continuous_size_tversky_tau,
            boundary_weight=boundary_weight,
        )
    elif args.area_adaptive_tversky_loss:
        config.criterion = GT_BceDiceAreaAdaptiveTverskyLoss(
            wb=1.0,
            wd=1.0,
            tversky_weight=0.1,
            alpha_small=0.6,
            alpha_large=0.45,
            area_median=(
                args.area_adaptive_tversky_area_median
                if args.area_adaptive_tversky_area_median is not None else 0.1
            ),
            eta=0.25,
            tau=0.5,
            min_weight=0.001,
            max_weight=3.0,
            boundary_weight=boundary_weight,
        )
    elif args.small_lesion_tversky_blend:
        config.criterion = GT_BceBlendedSmallTverskyLoss(
            wb=1,
            wo=1,
            small_lesion_threshold=0.05,
            small_alpha=0.6,
            tversky_weight=args.small_lesion_tversky_blend_weight,
            boundary_weight=boundary_weight,
        )
    elif args.extreme_10_50_tversky_loss:
        config.criterion = GT_BceExtremeSizeTverskyLoss(
            wb=1,
            wt=1,
            boundary_weight=boundary_weight,
        )
    elif args.four_group_extreme_strong_tversky_loss:
        config.criterion = GT_BceFourGroupTverskyLoss(
            wb=1,
            wt=1,
            first_alpha=0.6,
            second_alpha=None,
            fourth_alpha=0.4,
            boundary_weight=boundary_weight,
        )
    elif args.four_group_extreme_tversky_loss:
        config.criterion = GT_BceFourGroupTverskyLoss(
            wb=1,
            wt=1,
            first_alpha=0.55,
            second_alpha=None,
            fourth_alpha=0.45,
            boundary_weight=boundary_weight,
        )
    elif args.four_group_tversky_loss:
        config.criterion = GT_BceFourGroupTverskyLoss(
            wb=1,
            wt=1,
            boundary_weight=boundary_weight,
        )
    elif args.size_aware_tversky_loss:
        config.criterion = GT_BceSizeAwareTverskyLoss(
            wb=1,
            wt=1,
            small_lesion_threshold=0.05,
            small_alpha=args.small_lesion_alpha,
            small_beta=1.0 - args.small_lesion_alpha,
            boundary_weight=boundary_weight,
            group_balance=not args.no_size_aware_group_balance,
        )
    elif args.bce_tversky_loss:
        config.criterion = GT_BceTverskyLoss(
            wb=1,
            wt=1,
            alpha=args.bce_tversky_alpha,
            beta=args.bce_tversky_beta,
            boundary_weight=boundary_weight,
        )
    elif args.bce_focal_tversky_loss:
        config.criterion = GT_BceFocalTverskyLoss(
            wb=1,
            wf=1,
            alpha=0.3,
            beta=0.7,
            gamma=4 / 3,
            boundary_weight=boundary_weight,
        )
    elif args.boundary_supervision or args.rank_loss:
        config.criterion = GT_BceDiceLoss(
            wb=1,
            wd=1,
            boundary_weight=boundary_weight,
            rank_weight=config.rank_loss_weight if args.rank_loss else 0.0,
            rank_k=config.rank_loss_k,
            rank_margin=config.rank_loss_margin,
            rank_pre_final=config.rank_loss_pre_final,
            rank_foreground_threshold_weight=(
                config.rank_foreground_threshold_weight
            ),
            rank_background_threshold_weight=(
                config.rank_background_threshold_weight
            ),
        )
    if args.ghpa_ablation in GHPA_ONLY_ABLATIONS:
        baseline_mismatches = {
            key: config.model_config.get(key, expected)
            for key, expected in GHPA_ONLY_BASELINE_MODEL_SETTINGS.items()
            if config.model_config.get(key, expected) != expected
        }
        if baseline_mismatches:
            raise ValueError(
                f"{args.ghpa_ablation} must retain the paper baseline outside "
                f"GHPA; found overrides: {baseline_mismatches}"
            )

    if args.dataset is not None:
        config.datasets = args.dataset
        config.data_path = {
            'isic17': './data/isic2017/',
            'isic18': './data/isic2018/',
        }[args.dataset]

    if args.dataset is not None:
        # Seed before rebuilding transforms so sequential ablations start from
        # the same reproducible augmentation sequence.
        random.seed(config.seed)
        config.train_transformer = transforms.Compose([
            myNormalize(args.dataset, train=True),
            myToTensor(),
            myRandomHorizontalFlip(p=0.5),
            myRandomVerticalFlip(p=0.5),
            myRandomRotation(p=0.5, degree=[0, 360]),
            myResize(config.input_size_h, config.input_size_w),
        ])
        config.test_transformer = transforms.Compose([
            myNormalize(args.dataset, train=False),
            myToTensor(),
            myResize(config.input_size_h, config.input_size_w),
        ])

    if args.work_dir is not None:
        config.work_dir = args.work_dir.rstrip('/') + '/'



def main(config):

    print('#----------Creating logger----------#')
    sys.path.append(config.work_dir + '/')
    log_dir = os.path.join(config.work_dir, 'log')
    checkpoint_dir = os.path.join(config.work_dir, 'checkpoints')
    resume_model = os.path.join(checkpoint_dir, 'latest.pth')
    outputs = os.path.join(config.work_dir, 'outputs')
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)
    if not os.path.exists(outputs):
        os.makedirs(outputs)

    global logger
    logger = get_logger('train', log_dir)
    global writer
    writer = SummaryWriter(config.work_dir + 'summary')

    log_config_info(config, logger)





    print('#----------GPU init----------#')
    os.environ["CUDA_VISIBLE_DEVICES"] = config.gpu_id
    set_seed(config.seed)
    torch.cuda.empty_cache()





    print('#----------Preparing dataset----------#')
    train_dataset = NPY_datasets(
        config.data_path, config, split=config.train_split
    )
    if args.area_adaptive_tversky_loss:
        area_median = (
            args.area_adaptive_tversky_area_median
            if args.area_adaptive_tversky_area_median is not None
            else train_mask_area_median(train_dataset)
        )
        config.criterion.set_area_median(area_median)
        logger.info(
            'area_adaptive_tversky: train_mask_area_median=%.8f, '
            'alpha_small=0.60, alpha_large=0.45, tversky_weight=0.10, '
            'eta=0.25, tau=0.50, weight_range=[0.001, 3.00]',
            area_median,
        )
    elif args.continuous_size_tversky_loss:
        area_median = (
            args.continuous_size_tversky_area_median
            if args.continuous_size_tversky_area_median is not None
            else train_mask_area_median(train_dataset)
        )
        config.criterion.set_area_median(area_median)
        logger.info(
            'continuous_size_tversky: train_mask_area_median=%.8f, '
            'alpha_small=0.60, alpha_large=0.50, tau=%.3f',
            area_median,
            args.continuous_size_tversky_tau,
        )
    train_loader = DataLoader(train_dataset,
                                batch_size=config.batch_size,
                                shuffle=True,
                                pin_memory=True,
                                num_workers=config.num_workers)
    val_dataset = NPY_datasets(
        config.data_path, config, split=config.val_split
    )
    val_loader = DataLoader(val_dataset,
                                batch_size=1,
                                shuffle=False,
                                pin_memory=True,
                                num_workers=config.num_workers,
                                drop_last=False)
    test_dataset = NPY_datasets(
        config.data_path,
        config,
        split=config.test_split,
        return_id=True,
    )
    test_loader = DataLoader(test_dataset,
                                batch_size=1,
                                shuffle=False,
                                pin_memory=True,
                                num_workers=config.num_workers,
                                drop_last=False)





    print('#----------Prepareing Model----------#')
    model_cfg = config.model_config
    if config.network == 'egeunet':
        model = EGEUNet(**model_cfg)
    else: raise Exception('network in not right!')
    model = model.cuda()





    print('#----------Prepareing loss, opt, sch and amp----------#')
    criterion = config.criterion
    optimizer = get_optimizer(config, model)
    scheduler = get_scheduler(config, optimizer)





    print('#----------Set other params----------#')
    start_epoch = 1
    top_candidates = []





    if os.path.exists(resume_model):
        print('#----------Resume Model and Other params----------#')
        checkpoint = torch.load(resume_model, map_location=torch.device('cpu'))
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        saved_epoch = checkpoint['epoch']
        start_epoch += saved_epoch
        top_candidates = checkpoint.get('top_candidates', [])
        min_loss = checkpoint.get('min_loss', 999)
        min_epoch = checkpoint.get('min_epoch', 1)
        loss = checkpoint['loss']

        log_info = f'resuming model from {resume_model}. resume_epoch: {saved_epoch}, min_loss: {min_loss:.4f}, min_epoch: {min_epoch}, loss: {loss:.4f}, top_candidates: {len(top_candidates)}'
        logger.info(log_info)




    step = 0
    print('#----------Training----------#')
    for epoch in range(start_epoch, config.epochs + 1):

        torch.cuda.empty_cache()

        step = train_one_epoch(
            train_loader,
            model,
            criterion,
            optimizer,
            scheduler,
            epoch,
            step,
            logger,
            config,
            writer
        )

        val_metrics = val_one_epoch(
                val_loader,
                model,
                criterion,
                epoch,
                logger,
                config
            )
        loss = val_metrics['loss']

        candidate_path = os.path.join(
            checkpoint_dir, f'candidate-epoch{epoch}-loss{loss:.4f}.pth'
        )
        candidate = {
            'epoch': epoch,
            'val_loss': float(loss),
            'val_pixel_dsc': val_metrics['pixel_dsc'],
            'val_mean_per_image_dsc': val_metrics['mean_per_image_dsc'],
            'path': candidate_path,
        }
        top_candidates.append(candidate)
        top_candidates.sort(key=lambda item: (item['val_loss'], item['epoch']))

        # Keep only the checkpoints with the K lowest validation losses.
        while len(top_candidates) > config.top_k_checkpoints:
            removed_candidate = top_candidates.pop()
            if os.path.exists(removed_candidate['path']):
                os.remove(removed_candidate['path'])

        if candidate in top_candidates:
            torch.save(model.state_dict(), candidate_path)

        min_loss = top_candidates[0]['val_loss']
        min_epoch = top_candidates[0]['epoch']

        torch.save(
            {
                'epoch': epoch,
                'min_loss': min_loss,
                'min_epoch': min_epoch,
                'loss': loss,
                'top_candidates': top_candidates,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
            }, os.path.join(checkpoint_dir, 'latest.pth'))

    if top_candidates:
        selection_dsc_fields = {
            'pixel': 'val_pixel_dsc',
            'mean_per_image': 'val_mean_per_image_dsc',
        }
        if config.selection_dsc not in selection_dsc_fields:
            raise ValueError(
                "selection_dsc must be either 'pixel' or 'mean_per_image'"
            )
        selection_dsc_field = selection_dsc_fields[config.selection_dsc]
        results_path = os.path.join(config.work_dir, 'candidate_validation_metrics.csv')
        with open(results_path, 'w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    'epoch', 'val_loss', 'val_pixel_dsc',
                    'val_mean_per_image_dsc', 'selection_dsc_type',
                    'selection_dsc', 'checkpoint_path',
                ],
            )
            writer.writeheader()
            for candidate in top_candidates:
                writer.writerow({
                    'epoch': candidate['epoch'],
                    'val_loss': candidate['val_loss'],
                    'val_pixel_dsc': candidate['val_pixel_dsc'],
                    'val_mean_per_image_dsc': candidate['val_mean_per_image_dsc'],
                    'selection_dsc_type': config.selection_dsc,
                    'selection_dsc': candidate[selection_dsc_field],
                    'checkpoint_path': candidate['path'],
                })

        selected = max(
            top_candidates,
            key=lambda item: (
                item[selection_dsc_field], -item['val_loss'], -item['epoch']
            ),
        )
        logger.info(
            f"selected epoch {selected['epoch']} from top {len(top_candidates)} validation-loss "
            f"checkpoints: val_loss={selected['val_loss']:.4f}, "
            f"{config.selection_dsc}_dsc={selected[selection_dsc_field]:.6f}; "
            f"candidate validation metrics saved to: {results_path}"
        )

        selected_weight = torch.load(selected['path'], map_location=torch.device('cpu'))
        model.load_state_dict(selected_weight)
        test_one_epoch(
            test_loader,
            model,
            criterion,
            logger,
            config,
            metrics_path=os.path.join(config.work_dir, config.test_metrics_filename),
            model_name=f"selected epoch {selected['epoch']}",
        )
        torch.save(
            selected_weight,
            os.path.join(
                checkpoint_dir,
                f"best-epoch{selected['epoch']}-valloss{selected['val_loss']:.4f}-val{config.selection_dsc}dsc{selected[selection_dsc_field]:.4f}.pth",
            ),
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--ghpa-ablation', choices=ABLATION_OPTIONS,
        default='gsab',
        help='GHPA ablation variant to train.',
    )
    parser.add_argument(
        '--ega-v2', action='store_true',
        help=(
            'Enable EGA v2 at E1 and E2: scale-matched image-edge and '
            'prediction-boundary residuals before GAB1/GAB2.'
        ),
    )
    parser.add_argument(
        '--ega-v4', action='store_true',
        help=(
            'Enable decoder-conditioned EGA v4 at E1 and E2 while retaining '
            'the selected GHPA variant and all GAB modules.'
        ),
    )
    parser.add_argument(
        '--ega-v4-e2-only', action='store_true',
        help=(
            'Enable EGA v4 only at E2 (the H/4 skip). This implies EGA v4 '
            'and leaves E1 (the H/2 skip) unchanged.'
        ),
    )
    parser.add_argument(
        '--ega-v4-channelwise-alpha', action='store_true',
        help=(
            'Ablate EGA v4 with one identity-initialized residual alpha per '
            'encoder channel at E1 and E2. This implies --ega-v4.'
        ),
    )
    parser.add_argument(
        '--size-aware-tversky-loss', action='store_true',
        help=(
            'Use group-balanced BCE + Tversky: images whose binarized '
            'ground-truth lesion covers less than 5 percent use '
            'alpha_FP=0.7 and beta_FN=0.3; other images use the original '
            'BCE + Dice formula. Applied to the output and all five deep-'
            'supervision heads.'
        ),
    )
    parser.add_argument(
        '--area-adaptive-tversky-loss', action='store_true',
        help=(
            'Use one area-adaptive BCE + Dice + Tversky loss for every '
            'image and deep-supervision head. Lesion area continuously '
            'sets the image weight and Tversky alpha; defaults are '
            'alpha_small=0.60, alpha_large=0.45, and Tversky weight=0.10.'
        ),
    )
    parser.add_argument(
        '--area-adaptive-tversky-area-median', type=float, default=None,
        help=(
            'Optional fixed median lesion coverage in (0, 1] for '
            '--area-adaptive-tversky-loss. By default it is measured from '
            'the raw training masks once before training.'
        ),
    )
    parser.add_argument(
        '--continuous-size-tversky-loss', action='store_true',
        help=(
            'Use BCE plus a continuous Dice/Tversky blend for every image. '
            'The blend and Tversky alpha depend smoothly on lesion coverage '
            'relative to the training-set median, with no hard threshold. '
            'alpha ranges from 0.60 for small lesions to 0.50 for large ones.'
        ),
    )
    parser.add_argument(
        '--continuous-size-tversky-tau', type=float, default=0.25,
        help=(
            'Temperature for --continuous-size-tversky-loss. Smaller values '
            'make the Dice/Tversky transition sharper; defaults to 0.25.'
        ),
    )
    parser.add_argument(
        '--continuous-size-tversky-area-median', type=float, default=None,
        help=(
            'Optional fixed median lesion coverage in (0, 1] for '
            '--continuous-size-tversky-loss. By default it is measured from '
            'the raw training masks once before training.'
        ),
    )
    parser.add_argument(
        '--four-group-tversky-loss', action='store_true',
        help=(
            'Use no-group-balance BCE + Tversky with alpha_FP=0.6 below '
            '5.166626 percent lesion coverage, alpha_FP=0.55 from there to '
            'below 13.804626 percent, original BCE + Dice below 31.852722 '
            'percent, and alpha_FP=0.45 at or above 31.852722 percent. '
            'Applied to the output and all five deep-supervision heads.'
        ),
    )
    parser.add_argument(
        '--four-group-extreme-tversky-loss', action='store_true',
        help=(
            'Use no-group-balance BCE + Tversky with alpha_FP=0.55 below '
            '5.166626 percent lesion coverage, original BCE + Dice through '
            '31.852722 percent, and alpha_FP=0.45 at or above 31.852722 '
            'percent. Applied to the output and all five deep-supervision '
            'heads.'
        ),
    )
    parser.add_argument(
        '--four-group-extreme-strong-tversky-loss', action='store_true',
        help=(
            'Use no-group-balance BCE + Tversky with alpha_FP=0.6 below '
            '5.166626 percent lesion coverage, original BCE + Dice through '
            '31.852722 percent, and alpha_FP=0.4 at or above 31.852722 '
            'percent. Applied to the output and all five deep-supervision '
            'heads.'
        ),
    )
    parser.add_argument(
        '--extreme-10-50-tversky-loss', action='store_true',
        help=(
            'Use no-group-balance BCE + Tversky(alpha_FP=0.6, beta_FN=0.4) '
            'below 10-percent ground-truth lesion coverage, original BCE + '
            'Dice from 10 to below 50 percent, and BCE + '
            'Tversky(alpha_FP=0.4, beta_FN=0.6) at or above 50 percent. '
            'Applied to the output and all five deep-supervision heads.'
        ),
    )
    parser.add_argument(
        '--small-lesion-tversky-blend', action='store_true',
        help=(
            'Use no-group-balance BCE + Dice everywhere, but for images '
            'below 5-percent ground-truth lesion coverage replace the Dice '
            'term with a convex blend of Dice and Tversky '
            '(alpha_FP=0.6, beta_FN=0.4). Applied to the output and all '
            'five deep-supervision heads.'
        ),
    )
    parser.add_argument(
        '--small-lesion-tversky-blend-weight', type=float, default=0.25,
        help=(
            'Tversky weight lambda in --small-lesion-tversky-blend: 0 '
            'reproduces BCE + Dice and 1 fully replaces Dice with Tversky '
            'for lesions below 5 percent. Defaults to 0.25.'
        ),
    )
    parser.add_argument(
        '--small-lesion-alpha', type=float, default=0.7,
        help=(
            'False-positive Tversky penalty for small lesions when '
            '--size-aware-tversky-loss is enabled; beta is always set to '
            '1 - alpha. Defaults to 0.7.'
        ),
    )
    parser.add_argument(
        '--no-size-aware-group-balance', action='store_true',
        help=(
            'With --size-aware-tversky-loss, average per-image losses across '
            'the batch instead of weighting small- and large-lesion groups '
            'equally.'
        ),
    )
    parser.add_argument(
        '--bce-tversky-loss', action='store_true',
        help=(
            'Replace Dice in the default BCE + Dice criterion with Tversky '
            '(configured by --bce-tversky-alpha/--bce-tversky-beta), applied to the output and all '
            'five deep-supervision heads.'
        ),
    )
    parser.add_argument(
        '--bce-tversky-alpha', type=float, default=0.3,
        help=(
            'False-positive penalty alpha_FP for global --bce-tversky-loss; '
            'defaults to 0.3 to preserve the previous behavior.'
        ),
    )
    parser.add_argument(
        '--bce-tversky-beta', type=float, default=0.7,
        help=(
            'False-negative penalty beta_FN for global --bce-tversky-loss; '
            'defaults to 0.7 to preserve the previous behavior.'
        ),
    )
    parser.add_argument(
        '--bce-focal-tversky-loss', action='store_true',
        help=(
            'Replace Dice in the default BCE + Dice criterion with '
            'Focal-Tversky (alpha_FP=0.3, beta_FN=0.7, gamma=4/3), applied '
            'to the output and all five deep-supervision heads.'
        ),
    )
    parser.add_argument(
        '--boundary-supervision', action='store_true',
        help=(
            'Add BCE + Dice supervision on morphological boundaries from only '
            'the two shallowest deep-supervision heads (E1/E2), matching EGA.'
        ),
    )
    parser.add_argument(
        '--boundary-loss-weight', type=float, default=0.2,
        help=(
            'Global weight for --boundary-supervision; defaults to 0.2. '
            'Set to zero to disable its contribution while retaining the flag.'
        ),
    )
    parser.add_argument(
        '--rank-loss', action='store_true',
        help=(
            'Add the hard-pixel ranking loss to the final segmentation output. '
            'Use --rank-loss-pre-final to also supervise gt_pre1.'
        ),
    )
    parser.add_argument(
        '--rank-loss-pre-final', action='store_true', default=None,
        help=(
            'Also apply rank loss to gt_pre1, the auxiliary head immediately '
            'before final output, with its deep-supervision weight of 0.5. '
            'Overrides rank_loss_pre_final in config_setting.py.'
        ),
    )
    parser.add_argument(
        '--rank-loss-weight', type=float, default=None,
        help=(
            'Override rank_loss_weight in config_setting.py when --rank-loss '
            'is enabled.'
        ),
    )
    parser.add_argument(
        '--rank-loss-k', type=int, default=None,
        help='Override rank_loss_k in config_setting.py.',
    )
    parser.add_argument(
        '--rank-loss-margin', type=float, default=None,
        help='Override rank_loss_margin in config_setting.py.',
    )
    parser.add_argument(
        '--rank-foreground-threshold-weight', type=float, default=None,
        help=(
            'Override rank_foreground_threshold_weight in '
            'config_setting.py.'
        ),
    )
    parser.add_argument(
        '--rank-background-threshold-weight', type=float, default=None,
        help=(
            'Override rank_background_threshold_weight in '
            'config_setting.py.'
        ),
    )
    parser.add_argument(
        '--ega-split-sequential-context', action='store_true',
        help=(
            'Retain GAB5 and replace GAB1-GAB4 with channel-split EGAs. The fourth '
            'channel group uses residual sequential DW dilations (1,2,5,7) '
            'before CBAM.'
        ),
    )
    parser.add_argument(
        '--ega-split-post-cbam-dilation', action='store_true',
        help=(
            'Retain GAB5 and replace GAB1-GAB4 with channel-split EGAs. The fourth '
            'channel group is local before CBAM; parallel DW dilations '
            '(1,2,5,7) refine all groups after CBAM.'
        ),
    )
    parser.add_argument(
        '--dataset', choices=('isic17', 'isic18'),
        help='Override the dataset configured in config_setting.py.',
    )
    parser.add_argument(
        '--work-dir',
        help='Result directory for this run. A trailing slash is optional.',
    )
    args = parser.parse_args()
    config = setting_config
    configure_run(config, args)
    main(config)
