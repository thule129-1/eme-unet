"""LB-UNet with soft label decoupling and per-stage segmentation heads.

The backbone follows the official LB-UNet implementation.  Its prediction-map
auxiliary modules are extended so that every decoder stage predicts a soft
region, a soft boundary, and a segmentation map fused from those predictions.
"""

import math
from typing import Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_


class LayerNorm(nn.Module):
    """ConvNeXt-style LayerNorm supporting channels-first tensors."""

    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if data_format not in ("channels_last", "channels_first"):
            raise NotImplementedError(f"Unsupported data format: {data_format}")
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(
                x,
                self.normalized_shape,
                self.weight,
                self.bias,
                self.eps,
            )

        mean = x.mean(1, keepdim=True)
        variance = (x - mean).pow(2).mean(1, keepdim=True)
        x = (x - mean) / torch.sqrt(variance + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class LearnedDownsample(nn.Module):
    """The learned 2x downsampling operation used by LB-UNet stages 1-3."""

    def __init__(self, channels):
        super().__init__()
        self.norm = nn.BatchNorm2d(channels)
        self.conv = nn.Conv2d(channels, channels, kernel_size=2, stride=2)

    def forward(self, x):
        return self.conv(self.norm(x))


class ConvLayer(nn.Module):
    """ConvUNeXt block inserted in the third LB-UNet encoder stage."""

    def __init__(self, dim):
        super().__init__()
        self.depthwise = nn.Conv2d(
            dim,
            dim,
            kernel_size=7,
            padding=3,
            groups=dim,
            padding_mode="reflect",
        )
        self.norm1 = nn.BatchNorm2d(dim)
        self.expand = nn.Conv2d(dim, 4 * dim, kernel_size=1)
        self.project = nn.Conv2d(4 * dim, dim, kernel_size=1)
        self.norm2 = nn.BatchNorm2d(dim)

    def forward(self, x):
        x = self.norm1(self.depthwise(x))
        x = F.gelu(self.expand(x))
        x = self.norm2(self.project(x))
        return F.gelu(x)


class GroupShuffleAttention(nn.Module):
    """Group Shuffle Attention (GSA) from LB-UNet."""

    def __init__(self, dim_in, dim_out, memory_size=8):
        super().__init__()
        if dim_in % 4 != 0:
            raise ValueError("GSA input channels must be divisible by four")

        group_channels = dim_in // 4
        self.shared_memories = nn.ParameterList(
            [
                nn.Parameter(
                    torch.ones(1, group_channels, memory_size, memory_size)
                )
                for _ in range(4)
            ]
        )
        self.memory_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        group_channels,
                        group_channels,
                        kernel_size=3,
                        padding=1,
                        groups=group_channels,
                    ),
                    nn.GELU(),
                    nn.Conv2d(group_channels, group_channels, kernel_size=1),
                )
                for _ in range(4)
            ]
        )
        self.norm1 = LayerNorm(dim_in, data_format="channels_first")
        self.norm2 = LayerNorm(dim_in, data_format="channels_first")
        self.fuse = nn.Sequential(
            nn.Conv2d(dim_in, dim_in, kernel_size=3, padding=1, groups=dim_in),
            nn.GELU(),
            nn.Conv2d(dim_in, dim_out, kernel_size=1),
        )

    def forward(self, x):
        groups = torch.chunk(self.norm1(x), 4, dim=1)
        attended_groups = []
        for group, memory, memory_conv in zip(
            groups, self.shared_memories, self.memory_convs
        ):
            attention = F.interpolate(
                memory,
                size=group.shape[-2:],
                mode="bilinear",
                align_corners=True,
            )
            attended_groups.append(group * memory_conv(attention))

        # The [2, 4, 1, 3] group shuffle order from the official implementation.
        x = torch.cat(
            [
                attended_groups[1],
                attended_groups[3],
                attended_groups[0],
                attended_groups[2],
            ],
            dim=1,
        )
        return self.fuse(self.norm2(x))


class SoftDecoupledPredictionHead(nn.Module):
    """Predict region/boundary maps and fuse their probabilities into a mask."""

    def __init__(self, in_channels):
        super().__init__()
        self.region_conv = nn.Conv2d(in_channels, 1, kernel_size=1)
        self.boundary_conv = nn.Conv2d(in_channels, 1, kernel_size=1)
        self.segmentation_conv = nn.Conv2d(2, 1, kernel_size=1)

    def forward(self, feature):
        region = torch.sigmoid(self.region_conv(feature))
        boundary = torch.sigmoid(self.boundary_conv(feature))
        segmentation = torch.sigmoid(
            self.segmentation_conv(torch.cat((region, boundary), dim=1))
        )
        preserved_feature = feature + feature * region + feature * boundary
        return preserved_feature, region, boundary, segmentation


class PredictionInformationFusion(nn.Module):
    """Prediction-guided skip fusion (PIF) used at every decoder stage."""

    def forward(
        self,
        decoder_feature,
        encoder_feature,
        region,
        boundary,
        region_weight,
        boundary_weight,
    ):
        return (
            decoder_feature
            + encoder_feature
            + region_weight * encoder_feature * region
            + boundary_weight * encoder_feature * boundary
        )


class SoftDecoupleLBUNet(nn.Module):
    """LB-UNet improved with soft-label decoupling at all decoder stages.

    Stage ordering in both returned predictions and configured weights is from
    the deepest decoder stage to the shallowest one.
    """

    def __init__(
        self,
        num_classes: int = 1,
        input_channels: int = 3,
        c_list: Sequence[int] = (8, 16, 24, 32, 48, 64),
        region_feedback_weights: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5),
        boundary_feedback_weights: Sequence[float] = (
            0.025,
            0.05,
            0.1,
            0.2,
            0.3,
        ),
    ):
        super().__init__()
        if num_classes != 1:
            raise ValueError("SoftDecoupleLBUNet only supports num_classes=1")
        if len(c_list) != 6:
            raise ValueError("c_list must contain six channel dimensions")
        if len(region_feedback_weights) != 5:
            raise ValueError("region_feedback_weights must contain five values")
        if len(boundary_feedback_weights) != 5:
            raise ValueError("boundary_feedback_weights must contain five values")

        self.region_feedback_weights = tuple(region_feedback_weights)
        self.boundary_feedback_weights = tuple(boundary_feedback_weights)

        self.encoder1 = nn.Conv2d(input_channels, c_list[0], 3, padding=1)
        self.encoder2 = nn.Conv2d(c_list[0], c_list[1], 3, padding=1)
        self.encoder3 = nn.Sequential(
            nn.Conv2d(c_list[1], c_list[2], 3, padding=1),
            ConvLayer(c_list[2]),
        )
        self.encoder4 = GroupShuffleAttention(c_list[2], c_list[3])
        self.encoder5 = GroupShuffleAttention(c_list[3], c_list[4])
        self.encoder6 = GroupShuffleAttention(c_list[4], c_list[5])

        self.downsamples = nn.ModuleList(
            [LearnedDownsample(channels) for channels in c_list[:3]]
        )

        self.decoders = nn.ModuleList(
            [
                GroupShuffleAttention(c_list[5], c_list[4]),
                GroupShuffleAttention(c_list[4], c_list[3]),
                GroupShuffleAttention(c_list[3], c_list[2]),
                nn.Conv2d(c_list[2], c_list[1], 3, padding=1),
                nn.Conv2d(c_list[1], c_list[0], 3, padding=1),
            ]
        )
        decoder_channels = (c_list[4], c_list[3], c_list[2], c_list[1], c_list[0])
        self.decoder_norms = nn.ModuleList(
            [nn.GroupNorm(4, channels) for channels in decoder_channels]
        )
        self.prediction_heads = nn.ModuleList(
            [SoftDecoupledPredictionHead(channels) for channels in decoder_channels]
        )
        self.pif = PredictionInformationFusion()

        self.encoder_norms = nn.ModuleList(
            [nn.GroupNorm(4, channels) for channels in c_list[:5]]
        )
        self.final = nn.Conv2d(c_list[0], num_classes, kernel_size=1)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Conv1d):
            fan_out = module.kernel_size[0] * module.out_channels
            module.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
        elif isinstance(module, nn.Conv2d):
            fan_out = (
                module.kernel_size[0]
                * module.kernel_size[1]
                * module.out_channels
            )
            fan_out //= module.groups
            module.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if module.bias is not None:
                module.bias.data.zero_()

    @staticmethod
    def _resize_prediction(prediction, size):
        return F.interpolate(
            prediction,
            size=size,
            mode="bilinear",
            align_corners=True,
        )

    def forward(self, x) -> Tuple[Tuple[Tuple[torch.Tensor, ...], ...], torch.Tensor]:
        input_size = x.shape[-2:]

        out = self.encoder1(x)
        out = F.gelu(self.downsamples[0](self.encoder_norms[0](out)))
        t1 = out

        out = self.encoder2(out)
        out = F.gelu(self.downsamples[1](self.encoder_norms[1](out)))
        t2 = out

        out = self.encoder3(out)
        out = F.gelu(self.downsamples[2](self.encoder_norms[2](out)))
        t3 = out

        out = self.encoder4(out)
        out = F.gelu(F.max_pool2d(self.encoder_norms[3](out), 2))
        t4 = out

        out = self.encoder5(out)
        out = F.gelu(F.max_pool2d(self.encoder_norms[4](out), 2))
        t5 = out

        out = F.gelu(self.encoder6(out))
        skip_features = (t5, t4, t3, t2, t1)

        stage_predictions = []
        for stage_index, (decoder, norm, head, skip) in enumerate(
            zip(
                self.decoders,
                self.decoder_norms,
                self.prediction_heads,
                skip_features,
            )
        ):
            out = norm(decoder(out))
            if out.shape[-2:] != skip.shape[-2:]:
                out = F.interpolate(
                    out,
                    size=skip.shape[-2:],
                    mode="bilinear",
                    align_corners=True,
                )
            out = F.gelu(out)

            out, region, boundary, segmentation = head(out)
            out = self.pif(
                out,
                skip,
                region,
                boundary,
                self.region_feedback_weights[stage_index],
                self.boundary_feedback_weights[stage_index],
            )
            stage_predictions.append(
                (
                    self._resize_prediction(region, input_size),
                    self._resize_prediction(boundary, input_size),
                    self._resize_prediction(segmentation, input_size),
                )
            )

        final_segmentation = torch.sigmoid(
            self._resize_prediction(self.final(out), input_size)
        )
        return tuple(stage_predictions), final_segmentation

