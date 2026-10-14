import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange
from torchvision.transforms.functional import rgb_to_grayscale

from timm.layers import trunc_normal_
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


def make_base_laplace_pyramid(img, level, channels):
    """Propagate one input-image Laplacian band to progressively coarser scales.

    This follows the EGA paper's use of a single high-frequency image feature
    as the source for every decoder scale, rather than recomputing a new
    Laplacian band after each downsampling operation.
    """
    if level < 0:
        raise ValueError("level must be non-negative")
    current = make_laplace(img, channels)
    pyramid = [current]
    for _ in range(level):
        current = F.avg_pool2d(current, kernel_size=2, stride=2)
        pyramid.append(current)
    return pyramid


def _normalize_image_range(image):
    """Convert the current pipeline's image tensor to the [0, 1] range."""
    image_max = image.amax(dim=(1, 2, 3), keepdim=True)
    scale = torch.where(
        image_max > 1.5,
        image.new_tensor(255.0),
        image.new_tensor(1.0),
    )
    return (image / scale).clamp(0.0, 1.0)


def _directional_extreme(x, radius, dy, dx, take_max):
    """Apply flat grayscale morphology along one discrete line direction."""
    padded = F.pad(x, (radius, radius, radius, radius), mode="replicate")
    height, width = x.shape[2:]
    samples = []
    for offset in range(-radius, radius + 1):
        y_start = radius + offset * dy
        x_start = radius + offset * dx
        samples.append(
            padded[
                :,
                :,
                y_start : y_start + height,
                x_start : x_start + width,
            ]
        )
    samples = torch.stack(samples, dim=0)
    return samples.amax(dim=0) if take_max else samples.amin(dim=0)


def _zero_based_soft_threshold(x, threshold, temperature):
    """Sigmoid threshold whose response is exactly zero when x is zero."""
    baseline = torch.sigmoid(x.new_tensor(-threshold / temperature))
    response = torch.sigmoid((x - threshold) / temperature)
    return ((response - baseline) / (1.0 - baseline)).clamp(0.0, 1.0)


def make_directional_dark_hair_mask(
    image,
    kernel_size=7,
    threshold=0.08,
    temperature=0.02,
    density_kernel_size=9,
    density_threshold=0.5,
    density_temperature=0.15,
    min_length=17,
):
    """Detect long, thin dark lines while rejecting compact dark regions."""
    if image.ndim != 4 or image.shape[1] not in (1, 3):
        raise ValueError("Hair-mask input must be BCHW with one or three channels")
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("Hair-mask kernel_size must be an odd integer at least 3")
    if not 0.0 < threshold < 1.0:
        raise ValueError("Hair-mask threshold must be between zero and one")
    if temperature <= 0.0:
        raise ValueError("Hair-mask temperature must be positive")
    if density_kernel_size < 3 or density_kernel_size % 2 == 0:
        raise ValueError(
            "Hair-mask density_kernel_size must be an odd integer at least 3"
        )
    if not 0.0 < density_threshold < 1.0:
        raise ValueError("Hair-mask density_threshold must be between zero and one")
    if density_temperature <= 0.0:
        raise ValueError("Hair-mask density_temperature must be positive")
    if min_length < 3 or min_length % 2 == 0:
        raise ValueError("Hair-mask min_length must be an odd integer at least 3")

    image = _normalize_image_range(image)
    gray = rgb_to_grayscale(image) if image.shape[1] == 3 else image
    radius = kernel_size // 2
    responses = []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        dilated = _directional_extreme(gray, radius, dy, dx, take_max=True)
        closed = _directional_extreme(
            dilated, radius, dy, dx, take_max=False
        )
        responses.append((closed - gray).clamp_min(0.0))

    black_hat = torch.stack(responses, dim=0).amax(dim=0)
    mask = _zero_based_soft_threshold(black_hat, threshold, temperature)

    # A black-hat response alone also fires on small, dark lesions. Reject
    # locally dense candidates, then require support along a long line. This
    # preserves hair/ruler-like structures and removes compact dark blobs.
    density = F.avg_pool2d(
        (mask > 0.5).to(mask.dtype),
        kernel_size=density_kernel_size,
        stride=1,
        padding=density_kernel_size // 2,
    )
    thinness = (
        (density_threshold - density) / density_temperature + 0.5
    ).clamp(0.0, 1.0)
    mask = mask * thinness

    line_radius = min_length // 2
    opened = []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        eroded = _directional_extreme(
            mask, line_radius, dy, dx, take_max=False
        )
        opened.append(
            _directional_extreme(
                eroded, line_radius, dy, dx, take_max=True
            )
        )
    mask = torch.stack(opened, dim=0).amax(dim=0)
    # Cover the immediate edge halo produced around a detected dark line.
    return F.max_pool2d(mask, kernel_size=3, stride=1, padding=1)


def make_dark_corner_mask(
    image,
    threshold=0.12,
    temperature=0.02,
    margin_ratio=0.25,
):
    """Detect dark pixels near image corners without masking central lesions."""
    if image.ndim != 4 or image.shape[1] not in (1, 3):
        raise ValueError("Dark-corner input must be BCHW with one or three channels")
    if not 0.0 < threshold < 1.0:
        raise ValueError("Dark-corner threshold must be between zero and one")
    if temperature <= 0.0:
        raise ValueError("Dark-corner temperature must be positive")
    if not 0.0 < margin_ratio <= 0.5:
        raise ValueError("Dark-corner margin_ratio must be in (0, 0.5]")

    image = _normalize_image_range(image)
    gray = rgb_to_grayscale(image) if image.shape[1] == 3 else image
    height, width = gray.shape[2:]
    y = torch.arange(height, device=image.device, dtype=image.dtype)
    x = torch.arange(width, device=image.device, dtype=image.dtype)
    distances = torch.stack(
        (
            torch.sqrt(y[:, None].square() + x[None, :].square()),
            torch.sqrt(y[:, None].square() + (width - 1 - x)[None, :].square()),
            torch.sqrt((height - 1 - y)[:, None].square() + x[None, :].square()),
            torch.sqrt(
                (height - 1 - y)[:, None].square()
                + (width - 1 - x)[None, :].square()
            ),
        ),
        dim=0,
    ).amin(dim=0)
    margin = min(height, width) * margin_ratio
    corner_prior = (1.0 - distances / margin).clamp(0.0, 1.0)[None, None]

    darkest = torch.sigmoid(gray.new_tensor(threshold / temperature))
    brightest = torch.sigmoid(
        gray.new_tensor((threshold - 1.0) / temperature)
    )
    dark_score = (
        (torch.sigmoid((threshold - gray) / temperature) - brightest)
        / (darkest - brightest)
    ).clamp(0.0, 1.0)
    mask = dark_score * corner_prior
    mask = F.max_pool2d(mask, kernel_size=5, stride=1, padding=2)
    mask = F.avg_pool2d(
        F.pad(mask, (4, 4, 4, 4), mode="replicate"),
        kernel_size=9,
        stride=1,
    )
    return mask.clamp(0.0, 1.0)


def make_artifact_mask(
    image,
    output_size,
    hair_kernel_size=7,
    hair_threshold=0.08,
    hair_temperature=0.02,
    hair_density_kernel_size=9,
    hair_density_threshold=0.5,
    hair_density_temperature=0.15,
    hair_min_length=17,
    corner_threshold=0.12,
    corner_temperature=0.02,
    corner_margin_ratio=0.25,
):
    """Union of directional dark-hair and dark-corner masks."""
    image = F.interpolate(
        image,
        size=output_size,
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    hair_mask = make_directional_dark_hair_mask(
        image,
        kernel_size=hair_kernel_size,
        threshold=hair_threshold,
        temperature=hair_temperature,
        density_kernel_size=hair_density_kernel_size,
        density_threshold=hair_density_threshold,
        density_temperature=hair_density_temperature,
        min_length=hair_min_length,
    )
    corner_mask = make_dark_corner_mask(
        image,
        threshold=corner_threshold,
        temperature=corner_temperature,
        margin_ratio=corner_margin_ratio,
    )
    return 1.0 - (1.0 - hair_mask) * (1.0 - corner_mask)


class EGALite(nn.Module):
    """Add a learned edge-boundary residual to an encoder feature."""

    def __init__(
        self,
        channels,
        eps=1e-6,
        use_artifact_mask=False,
        use_region_attention=False,
        use_attention_mask=False,
        use_reverse_attention=False,
        region_kernel_size=3,
    ):
        super().__init__()
        if channels <= 0:
            raise ValueError("EGALite channels must be positive")
        if eps <= 0:
            raise ValueError("EGALite eps must be positive")
        if region_kernel_size < 1 or region_kernel_size % 2 == 0:
            raise ValueError("region_kernel_size must be a positive odd integer")
        self.eps = eps
        self.use_artifact_mask = use_artifact_mask
        self.use_region_attention = use_region_attention
        self.use_attention_mask = use_attention_mask
        self.use_reverse_attention = use_reverse_attention
        self.region_kernel_size = region_kernel_size
        self.branch_names = ["edge", "boundary"]
        if use_region_attention:
            self.branch_names.append("region")
        if use_reverse_attention:
            self.branch_names.append("reverse")
        # The original EGA-style attention-mask variant uses its spatial mask
        # as the residual scale. Keep alpha only for the pre-existing Lite v2
        # variants so their architecture and checkpoints remain unchanged.
        if not use_attention_mask:
            # Alpha starts at one because the fusion below is zero-initialized;
            # initializing both to zero would block gradients to both parameters.
            self.alpha = nn.Parameter(torch.tensor(1.0))
        self.fusion = nn.Conv2d(
            channels * len(self.branch_names),
            channels,
            kernel_size=1,
            groups=1,
            bias=True,
        )
        # Begin as an exact identity mapping. The linear fusion then learns a
        # signed correction without perturbing the baseline at initialization.
        nn.init.zeros_(self.fusion.weight)
        nn.init.zeros_(self.fusion.bias)
        if use_attention_mask:
            # This is the spatial attention mask from the original EGA block.
            # It gates the fused correction, rather than independently gating
            # the handcrafted edge and boundary maps.
            self.attention_mask = nn.Conv2d(
                channels, 1, kernel_size=3, padding=1, bias=True
            )

    def _normalize_spatial(self, x):
        x_min = x.amin(dim=(2, 3), keepdim=True)
        x_max = x.amax(dim=(2, 3), keepdim=True)
        return (x - x_min) / (x_max - x_min + self.eps)

    def forward(self, x, edge_feature, pred, artifact_mask=None):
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
        if self.use_artifact_mask:
            if artifact_mask is None:
                raise ValueError("Artifact-aware EGALite requires artifact_mask")
            if artifact_mask.ndim != 4 or artifact_mask.shape[1] != 1:
                raise ValueError("artifact_mask must be BCHW with one channel")
            if artifact_mask.shape[0] != x.shape[0]:
                raise ValueError("artifact_mask and x must have the same batch size")
            if artifact_mask.device != x.device or artifact_mask.dtype != x.dtype:
                raise ValueError("artifact_mask and x must share device and dtype")

        # Prediction heads are already trained by deep supervision. Detaching
        # here avoids an extra feedback path through a still-uncertain gate.
        pred_prob = torch.sigmoid(pred.detach())

        edge_map = F.interpolate(
            edge_feature, size=x.shape[2:], mode="bilinear", align_corners=False
        )
        boundary_map = make_laplace(pred_prob, 1)

        edge_att = self._normalize_spatial(torch.abs(edge_map))
        boundary_att = self._normalize_spatial(torch.abs(boundary_map))

        if self.use_artifact_mask:
            artifact_mask = F.interpolate(
                artifact_mask,
                size=x.shape[2:],
                mode="bilinear",
                align_corners=False,
            ).clamp(0.0, 1.0)
            edge_att = edge_att * (1.0 - artifact_mask)

        guided_features = [x * edge_att, x * boundary_att]
        if self.use_region_attention:
            region_att = F.max_pool2d(
                pred_prob,
                kernel_size=self.region_kernel_size,
                stride=1,
                padding=self.region_kernel_size // 2,
            )
            guided_features.append(x * region_att)
        if self.use_reverse_attention:
            guided_features.append(x * (1.0 - pred_prob))

        guided = torch.cat(guided_features, dim=1)
        delta = self.fusion(guided)
        if self.use_attention_mask:
            attention_mask = torch.sigmoid(self.attention_mask(delta))
            return x + delta * attention_mask
        return x + self.alpha * delta


class EGAAgreement(nn.Module):
    """EGA v4: decoder-conditioned agreement gating for an encoder residual.

    A mask is learned from input-image edge evidence, the boundary of the
    decoder prediction, and projected decoder context.  Optionally, an
    edge-boundary agreement is validated by a soft foreground-region support
    map. The default mask gates a projected encoder residual. The lightweight
    channel-wise variant uses a single pointwise projection to generate one
    gate per encoder channel and modulates the encoder feature directly. In
    both cases, the zero-initialized residual scale preserves the unmodified
    skip feature at the start of training.
    """

    def __init__(
        self,
        channels,
        hidden_channels=None,
        eps=1e-6,
        explicit_relations=False,
        region_validated=False,
        context_dilated_edge_gate=False,
        channelwise_lite=False,
        channelwise_region=False,
        decoder_context_group_norm=False,
    ):
        super().__init__()
        if channels <= 0:
            raise ValueError("EGAAgreement channels must be positive")
        if eps <= 0:
            raise ValueError("EGAAgreement eps must be positive")
        if hidden_channels is None:
            hidden_channels = max(4, channels // 2)
        if hidden_channels <= 0:
            raise ValueError("EGAAgreement hidden_channels must be positive")
        if channelwise_region and not channelwise_lite:
            raise ValueError("channelwise_region requires channelwise_lite=True")
        if region_validated and decoder_context_group_norm:
            raise ValueError(
                "decoder_context_group_norm cannot be combined with region_validated"
            )

        self.eps = eps
        self.explicit_relations = explicit_relations
        self.region_validated = region_validated
        self.context_dilated_edge_gate = context_dilated_edge_gate
        self.channelwise_lite = channelwise_lite
        self.channelwise_region = channelwise_region
        self.decoder_context_group_norm = decoder_context_group_norm
        self.decoder_project = nn.Conv2d(channels, hidden_channels, kernel_size=1)
        # The validated agreement is an additional one-channel prior:
        # edge * boundary * region_support.  Keep the original channel count
        # for all existing EGA v4 variants so their checkpoints remain valid.
        attention_channels = 4 if explicit_relations else 2
        if region_validated:
            attention_channels += 1
            # E1/E2 use 4/8 hidden channels in the default configuration.
            # Fall back to one group for an odd custom channel count.
            norm_groups = 2 if hidden_channels % 2 == 0 else 1
            self.context_norm = nn.GroupNorm(norm_groups, hidden_channels)
        if decoder_context_group_norm:
            # Keep E and B as their [0, 1] spatial priors and normalize only
            # decoder context before the original EGA v4 [E, B, D] fusion.
            norm_groups = 2 if hidden_channels % 2 == 0 else 1
            self.decoder_context_norm = nn.GroupNorm(norm_groups, hidden_channels)
        if channelwise_region:
            # The Lite-region ablation supplies a soft foreground-support map
            # directly to the channel-wise gate, rather than modifying the
            # edge-boundary product used by ``region_validated``.
            attention_channels += 1
        if channelwise_lite:
            # EGA v4 channel-wise Lite: retain edge, boundary, and decoder
            # context evidence, but map it directly to one gate per encoder
            # channel. There is deliberately no GELU, 3x3 refinement, or
            # learned value projection in this ablation.
            self.channelwise_mask = nn.Conv2d(
                hidden_channels + attention_channels, channels, kernel_size=1
            )
        else:
            self.mask_fusion = nn.Conv2d(
                hidden_channels + attention_channels, hidden_channels, kernel_size=1
            )
            self.mask_refine = nn.Conv2d(hidden_channels, 1, kernel_size=3, padding=1)
            self.value_project = nn.Conv2d(channels, channels, kernel_size=1)
        self.alpha = nn.Parameter(torch.tensor(0.0))
        if context_dilated_edge_gate:
            # The gate receives one input-edge channel plus the existing
            # decoder context.  Eight channels keep four two-channel dilated
            # branches viable even for E1, whose context has only four
            # channels in the default EGE-UNet configuration.
            self.edge_gate_project = nn.Conv2d(
                hidden_channels + 1, 8, kernel_size=1
            )
            # Batch size is small in the training configuration. Four groups
            # normalize the four two-channel dilation branches independently
            # before they receive different receptive fields.
            self.edge_gate_norm = nn.GroupNorm(4, 8)
            self.edge_gate_branches = nn.ModuleList(
                nn.Conv2d(
                    2,
                    2,
                    kernel_size=3,
                    padding=dilation,
                    dilation=dilation,
                    groups=2,
                )
                for dilation in (1, 2, 3, 5)
            )
            self.edge_gate_fuse = nn.Conv2d(8, 1, kernel_size=1)
            # Start close to the original unfiltered edge prior: sigmoid(2.94)
            # is approximately 0.95. The residual scale alpha remains zero at
            # initialization, preserving the exact baseline prediction.
            nn.init.zeros_(self.edge_gate_fuse.weight)
            nn.init.constant_(self.edge_gate_fuse.bias, 2.94)
            # Learn a bounded lower and upper edge-retention range. The lower
            # bound starts at 0.25; the upper bound starts near 0.99.
            self.edge_gate_min_logit = nn.Parameter(torch.tensor(-1.0986123))
            self.edge_gate_range_logit = nn.Parameter(torch.tensor(4.3040651))

    def _normalize_spatial(self, x):
        x_min = x.amin(dim=(2, 3), keepdim=True)
        x_max = x.amax(dim=(2, 3), keepdim=True)
        return (x - x_min) / (x_max - x_min + self.eps)

    def _context_gate_edge(self, edge_attention, decoder_context):
        """Use multi-scale decoder context to retain reliable image edges."""
        gate_input = torch.cat([edge_attention, decoder_context], dim=1)
        gate_feature = F.gelu(self.edge_gate_norm(self.edge_gate_project(gate_input)))
        branch_features = [
            F.gelu(branch(feature))
            for branch, feature in zip(
                self.edge_gate_branches, gate_feature.chunk(4, dim=1)
            )
        ]
        gate = torch.sigmoid(self.edge_gate_fuse(torch.cat(branch_features, dim=1)))
        edge_min = torch.sigmoid(self.edge_gate_min_logit)
        edge_max = edge_min + (1.0 - edge_min) * torch.sigmoid(
            self.edge_gate_range_logit
        )
        retention = edge_min + (edge_max - edge_min) * gate
        return edge_attention * retention

    @staticmethod
    def _region_support(pred_prob):
        """Return softly expanded decoder foreground support."""
        region_core = F.avg_pool2d(
            pred_prob,
            kernel_size=5,
            stride=1,
            padding=2,
            # Do not treat pixels outside the image as background; a lesion
            # touching a crop boundary can still form a valid core.
            count_include_pad=False,
        )
        return F.max_pool2d(region_core, kernel_size=9, stride=1, padding=4)

    def forward(self, x, edge_feature, pred, decoder_feature):
        tensors = {
            "x": x,
            "edge_feature": edge_feature,
            "pred": pred,
            "decoder_feature": decoder_feature,
        }
        for name, tensor in tensors.items():
            if tensor.ndim != 4:
                raise ValueError(
                    f"EGAAgreement expects {name} to be 4D, got {tensor.ndim}D"
                )
        if edge_feature.shape[0] != x.shape[0] or pred.shape[0] != x.shape[0]:
            raise ValueError("EGAAgreement inputs must have the same batch size")
        if edge_feature.shape[1] != 1 or pred.shape[1] != 1:
            raise ValueError(
                "EGAAgreement expects one-channel edge_feature and prediction"
            )
        if decoder_feature.shape != x.shape:
            raise ValueError(
                "EGAAgreement decoder_feature must match encoder feature shape"
            )
        if pred.shape[2:] != x.shape[2:]:
            raise ValueError("EGAAgreement prediction must match encoder feature size")
        if any(tensor.device != x.device for tensor in tensors.values()):
            raise ValueError("EGAAgreement inputs must be on the same device")
        if any(tensor.dtype != x.dtype for tensor in tensors.values()):
            raise ValueError("EGAAgreement inputs must have the same dtype")

        edge_map = F.interpolate(
            edge_feature, size=x.shape[2:], mode="bilinear", align_corners=False
        )
        pred_prob = torch.sigmoid(pred.detach())
        boundary_map = make_laplace(pred_prob, 1)
        edge_attention = self._normalize_spatial(torch.abs(edge_map))
        boundary_attention = self._normalize_spatial(torch.abs(boundary_map))

        decoder_context = self.decoder_project(decoder_feature)
        # The contextual dilated module is an edge-prior conditioner only.
        # Boundary attention, decoder context, and the EGA v4 mask fusion
        # below remain unchanged so this is a clean ablation of raw-edge noise.
        fused_edge_attention = edge_attention
        if self.context_dilated_edge_gate:
            fused_edge_attention = self._context_gate_edge(
                edge_attention, decoder_context
            )
        region_support = None
        if self.region_validated or self.channelwise_region:
            # A soft foreground core must have local decoder support, unlike a
            # thin false-positive line. Expanding it provides support at the
            # nearby lesion boundary without turning it into a region branch.
            region_support = self._region_support(pred_prob)
        if self.region_validated:
            decoder_context = self.context_norm(decoder_context)
        elif self.decoder_context_group_norm:
            decoder_context = self.decoder_context_norm(decoder_context)
        # Preserve EGA v4's fusion: conditioned image edge + prediction
        # boundary + decoder context are jointly mapped to one agreement mask.
        attention_features = [fused_edge_attention, boundary_attention]
        if self.region_validated:
            attention_features.append(
                fused_edge_attention * boundary_attention * region_support
            )
        if self.channelwise_region:
            attention_features.append(region_support)
        if self.explicit_relations:
            attention_features.extend(
                [
                    fused_edge_attention * boundary_attention,
                    torch.abs(fused_edge_attention - boundary_attention),
                ]
            )
        mask_input = torch.cat([*attention_features, decoder_context], dim=1)
        if self.channelwise_lite:
            channelwise_mask = torch.sigmoid(self.channelwise_mask(mask_input))
            return x + self.alpha * channelwise_mask * x

        agreement_mask = torch.sigmoid(
            self.mask_refine(F.gelu(self.mask_fusion(mask_input)))
        )
        residual_value = self.value_project(x)
        return x + self.alpha * agreement_mask * residual_value


class GroupedDilatedFusion(nn.Module):
    """Mix a fusion residual over GAB's four dilation scales."""

    def __init__(self, channels, d_list=(1, 2, 5, 7)):
        super().__init__()
        if channels <= 0 or channels % 4 != 0:
            raise ValueError("GroupedDilatedFusion channels must be positive and divisible by 4")
        if len(d_list) != 4 or any(dilation <= 0 for dilation in d_list):
            raise ValueError("GroupedDilatedFusion requires four positive dilation rates")
        group_channels = channels // 4
        self.d_list = tuple(d_list)
        # Bias-free depth-wise convolutions preserve an exact zero residual at
        # initialization, while the nonzero projection keeps gradients flowing
        # back to EdgeRegionBridge.fusion.
        self.branches = nn.ModuleList(
            nn.Conv2d(
                group_channels,
                group_channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                groups=group_channels,
                bias=False,
            )
            for dilation in self.d_list
        )
        self.project = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

    def forward(self, x):
        groups = torch.chunk(x, 4, dim=1)
        x = torch.cat(
            [branch(group) for branch, group in zip(self.branches, groups)], dim=1
        )
        return self.project(x)


class EdgeRegionBridge(nn.Module):
    """Fuse encoder edge detail with decoder region context without GAB."""

    def __init__(
        self,
        channels,
        use_grouped_dilated_fusion=False,
        dilated_fusion_rates=(1, 2, 5, 7),
        fusion_mode="residual",
    ):
        super().__init__()
        if channels <= 0:
            raise ValueError("EdgeRegionBridge channels must be positive")
        supported_fusion_modes = {
            "residual",
            "encoder_residual",
            "weighted_residual",
            "weighted_sum",
            "projected",
        }
        if fusion_mode not in supported_fusion_modes:
            choices = ", ".join(sorted(supported_fusion_modes))
            raise ValueError(
                f"Unsupported EdgeRegionBridge fusion_mode '{fusion_mode}'. "
                f"Choose one of: {choices}"
            )
        if use_grouped_dilated_fusion and fusion_mode != "residual":
            raise ValueError(
                "Grouped dilated fusion is only supported by residual fusion mode"
            )
        self.fusion_mode = fusion_mode
        self.reverse_fusion = nn.Conv2d(channels, channels, kernel_size=1)
        self.reverse_mask = nn.Conv2d(
            channels, 1, kernel_size=3, padding=1, bias=True
        )
        if fusion_mode in {"residual", "encoder_residual", "weighted_residual"}:
            self.fusion = nn.Conv2d(2 * channels, channels, kernel_size=1)
            self.fusion_mask = nn.Conv2d(
                channels, 1, kernel_size=3, padding=1, bias=True
            )
        else:
            self.fusion = None
            self.fusion_mask = None
        if fusion_mode == "weighted_residual":
            self.encoder_scale = nn.Parameter(torch.tensor(1.0))
            self.decoder_scale = nn.Parameter(torch.tensor(1.0))
            self.fusion_scale = nn.Parameter(torch.tensor(1.0))
        elif fusion_mode == "weighted_sum":
            self.encoder_scale = nn.Parameter(torch.tensor(1.0))
            self.decoder_scale = nn.Parameter(torch.tensor(1.0))
        elif fusion_mode == "projected":
            self.project = nn.Conv2d(2 * channels, channels, kernel_size=1, bias=True)
            with torch.no_grad():
                self.project.weight.zero_()
                channel_indices = torch.arange(channels)
                self.project.weight[channel_indices, channel_indices, 0, 0] = 1.0
                self.project.weight[channel_indices, channels + channel_indices, 0, 0] = 1.0
                self.project.bias.zero_()
        if use_grouped_dilated_fusion:
            # Do not let this ablation alter the random initialization of
            # EGA/bridge modules constructed at later scales.
            with torch.random.fork_rng(devices=[]):
                self.grouped_dilated_fusion = GroupedDilatedFusion(
                    channels, d_list=dilated_fusion_rates
                )
        else:
            self.grouped_dilated_fusion = None
        # Both paths begin as identity mappings of the decoder feature. This
        # lets the model learn reverse and edge corrections progressively.
        nn.init.zeros_(self.reverse_fusion.weight)
        nn.init.zeros_(self.reverse_fusion.bias)
        if self.fusion is not None:
            nn.init.zeros_(self.fusion.weight)
            nn.init.zeros_(self.fusion.bias)

    def forward(self, encoder_feature, decoder_feature, higher_prediction):
        if encoder_feature.shape != decoder_feature.shape:
            raise ValueError(
                "EdgeRegionBridge encoder and decoder features must have the same shape"
            )
        if (
            higher_prediction.ndim != 4
            or higher_prediction.shape[0] != decoder_feature.shape[0]
            or higher_prediction.shape[1] != 1
            or higher_prediction.shape[2:] != decoder_feature.shape[2:]
        ):
            raise ValueError(
                "EdgeRegionBridge higher_prediction must be a single-channel "
                "map matching the decoder feature size"
            )

        reverse_att = 1.0 - torch.sigmoid(higher_prediction.detach())
        reverse_delta = self.reverse_fusion(decoder_feature * reverse_att)
        decoder_feature = decoder_feature + reverse_delta * torch.sigmoid(
            self.reverse_mask(reverse_delta)
        )
        if self.fusion_mode == "weighted_sum":
            return (
                self.encoder_scale * encoder_feature
                + self.decoder_scale * decoder_feature
            )
        if self.fusion_mode == "projected":
            return self.project(torch.cat([encoder_feature, decoder_feature], dim=1))

        fusion_delta = self.fusion(torch.cat([encoder_feature, decoder_feature], dim=1))
        if self.grouped_dilated_fusion is not None:
            fusion_delta = self.grouped_dilated_fusion(fusion_delta)
        gated_fusion = fusion_delta * torch.sigmoid(self.fusion_mask(fusion_delta))
        if self.fusion_mode == "residual":
            return decoder_feature + gated_fusion
        if self.fusion_mode == "encoder_residual":
            return encoder_feature + decoder_feature + gated_fusion
        return (
            self.encoder_scale * encoder_feature
            + self.decoder_scale * decoder_feature
            + self.fusion_scale * gated_fusion
        )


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
        ega_enhancement="none",
        artifact_hair_kernel_size=7,
        artifact_hair_threshold=0.08,
        artifact_hair_temperature=0.02,
        artifact_hair_density_kernel_size=9,
        artifact_hair_density_threshold=0.5,
        artifact_hair_density_temperature=0.15,
        artifact_hair_min_length=17,
        artifact_corner_threshold=0.12,
        artifact_corner_temperature=0.02,
        artifact_corner_margin_ratio=0.25,
        **ghpa_options,
    ):
        super().__init__()

        self.bridge = bridge
        self.gt_ds = gt_ds
        self.use_ega_lite = use_ega_lite
        # GSAB alters GHPA while EGA alters the bridge/skip pathway.  Keep the
        # original GHPA as the default so EGA-only runs are bit-for-bit the
        # same architecture as before this integration.
        encoder4_feature_kernel_sizes = ghpa_options.pop(
            "encoder4_feature_kernel_sizes", (3, 3, 3)
        )
        cross_feature_x123_spatial_only = ghpa_options.pop(
            "cross_feature_x123_spatial_only", False
        )
        cross_feature_x123_spatial_feature_only = ghpa_options.pop(
            "cross_feature_x123_spatial_feature_only", False
        )
        if (
            cross_feature_x123_spatial_only
            and cross_feature_x123_spatial_feature_only
        ):
            raise ValueError(
                "select either cross_feature_x123_spatial_only or "
                "cross_feature_x123_spatial_feature_only, not both"
            )
        self.use_gsab = bool(ghpa_options)
        self._gsab_spatial_only = cross_feature_x123_spatial_only
        self._gsab_spatial_feature_only = cross_feature_x123_spatial_feature_only
        self.use_gsab = self.use_gsab or self._gsab_spatial_only or (
            self._gsab_spatial_feature_only
        )
        if self.use_gsab:
            from models.gsab import (
                SharedPDirectionalGHPA,
                X123SpatialPoolFeatureOnlyGHPA,
                X123SpatialPoolOnlyGHPA,
            )

            self._gsab_options = dict(ghpa_options)
        else:
            self._gsab_options = {}

        def ghpa(dim_in, dim_out, feature_kernel_sizes=(3, 3, 3)):
            if not self.use_gsab:
                return Grouped_multi_axis_Hadamard_Product_Attention(
                    dim_in, dim_out
                )
            if self._gsab_spatial_only:
                return X123SpatialPoolOnlyGHPA(dim_in, dim_out)
            if self._gsab_spatial_feature_only:
                return X123SpatialPoolFeatureOnlyGHPA(dim_in, dim_out)
            return SharedPDirectionalGHPA(
                dim_in,
                dim_out,
                feature_kernel_sizes=feature_kernel_sizes,
                **self._gsab_options,
            )

        if not isinstance(ega_enhancement, str):
            raise ValueError("ega_enhancement must be a string")
        ega_enhancement = ega_enhancement.lower()
        supported_enhancements = {
            "none", "artifact", "region", "combined", "attention", "ega_v3",
            "ega_v3_1", "ega_v3_1_weighted", "ega_v3_2",
            "ega_v3_2_projected", "ega_v3_dilated_fusion", "ega_v4",
            "ega_v4_e1",
            "ega_v4_channelwise", "ega_v4_channelwise_region",
            "ega_v4_context_gn",
            "ega_v4_e3", "ega_v4_relational", "ega_v4_region_validated",
            "ega_v4_context_dilated_edge_gate",
            "mega_bridge",
        }
        if ega_enhancement not in supported_enhancements:
            choices = ", ".join(sorted(supported_enhancements))
            raise ValueError(
                f"Unsupported ega_enhancement '{ega_enhancement}'. "
                f"Choose one of: {choices}"
            )
        if ega_enhancement != "none" and not use_ega_lite:
            raise ValueError("ega_enhancement requires use_ega_lite=True")
        if ega_enhancement != "none" and ega_stage is not None:
            raise ValueError(
                "ega_enhancement selects its own EGA placement; "
                "do not combine it with ega_stage"
            )
        # ``mega_bridge`` was the working name during development. Keep it as
        # an input alias so old experiment configs remain runnable.
        if ega_enhancement == "mega_bridge":
            ega_enhancement = "ega_v3"
        self.ega_enhancement = ega_enhancement
        self.use_ega_v3 = ega_enhancement in {
            "ega_v3", "ega_v3_1", "ega_v3_dilated_fusion",
            "ega_v3_1_weighted", "ega_v3_2", "ega_v3_2_projected",
        }
        self.use_ega_v4 = ega_enhancement in {
            "ega_v4", "ega_v4_e1", "ega_v4_channelwise",
            "ega_v4_channelwise_region",
            "ega_v4_context_gn", "ega_v4_e3", "ega_v4_relational",
            "ega_v4_region_validated", "ega_v4_context_dilated_edge_gate",
        }
        self.use_ega_v4_channelwise = ega_enhancement in {
            "ega_v4_channelwise", "ega_v4_channelwise_region",
        }
        self.use_ega_v4_channelwise_region = (
            ega_enhancement == "ega_v4_channelwise_region"
        )
        self.use_ega_v4_context_gn = ega_enhancement == "ega_v4_context_gn"
        self.use_ega_v4_e1 = ega_enhancement == "ega_v4_e1"
        self.use_ega_v4_e3 = ega_enhancement == "ega_v4_e3"
        self.use_ega_v4_relational = ega_enhancement == "ega_v4_relational"
        self.use_ega_v4_region_validated = (
            ega_enhancement == "ega_v4_region_validated"
        )
        self.use_ega_v4_context_dilated_edge_gate = (
            ega_enhancement == "ega_v4_context_dilated_edge_gate"
        )
        self.use_grouped_dilated_fusion = ega_enhancement == "ega_v3_dilated_fusion"
        self.ega_v3_fusion_mode = {
            "ega_v3": "residual",
            "ega_v3_1": "encoder_residual",
            "ega_v3_1_weighted": "weighted_residual",
            "ega_v3_2": "weighted_sum",
            "ega_v3_2_projected": "projected",
            "ega_v3_dilated_fusion": "residual",
        }.get(ega_enhancement)
        self.use_artifact_mask = ega_enhancement in {"artifact", "combined"}
        self.use_region_attention = ega_enhancement in {"region", "combined"}
        self.use_attention_mask = ega_enhancement in {
            "attention", "ega_v3", "ega_v3_1", "ega_v3_1_weighted",
            "ega_v3_2", "ega_v3_2_projected", "ega_v3_dilated_fusion",
        }
        self.use_reverse_attention = False
        if artifact_hair_kernel_size < 3 or artifact_hair_kernel_size % 2 == 0:
            raise ValueError(
                "artifact_hair_kernel_size must be an odd integer at least 3"
            )
        if (
            artifact_hair_density_kernel_size < 3
            or artifact_hair_density_kernel_size % 2 == 0
        ):
            raise ValueError(
                "artifact_hair_density_kernel_size must be an odd integer at least 3"
            )
        if artifact_hair_min_length < 3 or artifact_hair_min_length % 2 == 0:
            raise ValueError(
                "artifact_hair_min_length must be an odd integer at least 3"
            )
        for name, value in (
            ("artifact_hair_threshold", artifact_hair_threshold),
            ("artifact_hair_density_threshold", artifact_hair_density_threshold),
            ("artifact_corner_threshold", artifact_corner_threshold),
        ):
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be between zero and one")
        for name, value in (
            ("artifact_hair_temperature", artifact_hair_temperature),
            ("artifact_hair_density_temperature", artifact_hair_density_temperature),
            ("artifact_corner_temperature", artifact_corner_temperature),
        ):
            if value <= 0.0:
                raise ValueError(f"{name} must be positive")
        if not 0.0 < artifact_corner_margin_ratio <= 0.5:
            raise ValueError(
                "artifact_corner_margin_ratio must be in (0, 0.5]"
            )
        self.artifact_mask_config = {
            "hair_kernel_size": artifact_hair_kernel_size,
            "hair_threshold": artifact_hair_threshold,
            "hair_temperature": artifact_hair_temperature,
            "hair_density_kernel_size": artifact_hair_density_kernel_size,
            "hair_density_threshold": artifact_hair_density_threshold,
            "hair_density_temperature": artifact_hair_density_temperature,
            "hair_min_length": artifact_hair_min_length,
            "corner_threshold": artifact_corner_threshold,
            "corner_temperature": artifact_corner_temperature,
            "corner_margin_ratio": artifact_corner_margin_ratio,
        }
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
        if use_ega_lite and self.use_ega_v3:
            self.ega_stages = ("e1", "e2", "e3", "e4")
        elif use_ega_lite and self.use_ega_v4_e1:
            # Stage ablation: use the decoder-conditioned EGA v4 gate only
            # at the highest-resolution encoder skip (E1).
            self.ega_stages = ("e1",)
        elif use_ega_lite and self.use_ega_v4_e3:
            # Preserve EGA v4's shallow gates and add one semantic-scale gate
            # for the E1+E2+E3 ablation.
            self.ega_stages = ("e1", "e2", "e3")
        elif use_ega_lite and ega_stage is None:
            self.ega_stages = ("e1", "e2")
        else:
            self.ega_stages = (ega_stage,) if use_ega_lite else ()
        if use_ega_lite:
            if not bridge and not self.use_ega_v3:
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
            ghpa(c_list[2], c_list[3], encoder4_feature_kernel_sizes),
        )
        self.encoder5 = nn.Sequential(
            ghpa(c_list[3], c_list[4]),
        )
        self.encoder6 = nn.Sequential(
            ghpa(c_list[4], c_list[5]),
        )

        if bridge and not self.use_ega_v3:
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
            ghpa(c_list[5], c_list[4]),
        )
        self.decoder2 = nn.Sequential(
            ghpa(c_list[4], c_list[3]),
        )
        self.decoder3 = nn.Sequential(
            ghpa(c_list[3], c_list[2]),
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
        if self.use_gsab:
            for module in self.modules():
                if isinstance(module, SharedPDirectionalGHPA):
                    module.reset_cross_feature_postmix()

        # Build EGA-Lite only after initializing the original architecture so
        # common weights stay identical to the baseline for a fixed seed.
        # Conv2d construction consumes random numbers before its weights are
        # zeroed, so fork/restore RNG as well; otherwise architecture choice
        # would change the subsequent DataLoader shuffle for the same seed.
        with torch.random.fork_rng(devices=[]):
            for stage in self.ega_stages:
                module_name, channel_index, _ = self._EGA_STAGE_SPECS[stage]
                region_kernel_size = 5 if stage == "e1" else 3
                ega_module = (
                    EGAAgreement(
                        c_list[channel_index],
                        channelwise_lite=self.use_ega_v4_channelwise,
                        channelwise_region=self.use_ega_v4_channelwise_region,
                        decoder_context_group_norm=self.use_ega_v4_context_gn,
                        explicit_relations=self.use_ega_v4_relational,
                        region_validated=self.use_ega_v4_region_validated,
                        context_dilated_edge_gate=(
                            self.use_ega_v4_context_dilated_edge_gate
                        ),
                    )
                    if self.use_ega_v4
                    else EGALite(
                        c_list[channel_index],
                        use_artifact_mask=self.use_artifact_mask,
                        use_region_attention=self.use_region_attention,
                        use_attention_mask=self.use_attention_mask,
                        use_reverse_attention=self.use_reverse_attention,
                        region_kernel_size=region_kernel_size,
                    )
                )
                setattr(
                    self,
                    module_name,
                    ega_module,
                )
                if self.use_ega_v3:
                    setattr(
                        self,
                        f"edge_region_bridge{stage[-1]}",
                        EdgeRegionBridge(
                            c_list[channel_index],
                            use_grouped_dilated_fusion=self.use_grouped_dilated_fusion,
                            fusion_mode=self.ega_v3_fusion_mode,
                        ),
                    )
            if self.use_ega_v3:
                self.edge_region_bridge5 = EdgeRegionBridge(
                    c_list[4],
                    use_grouped_dilated_fusion=self.use_grouped_dilated_fusion,
                    fusion_mode=self.ega_v3_fusion_mode,
                )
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
            if self.use_ega_v4:
                # EGA v4 propagates one finest-scale image-edge prior to every
                # enabled EGA v4 stage.
                edge_pyramid = make_base_laplace_pyramid(
                    grayscale_img, self.ega_pyramid_level, 1
                )
            else:
                # Build only as deep as the selected stage requires. The extra
                # level ensures the selected index is a Laplacian band rather
                # than the final low-pass image returned by make_laplace_pyramid.
                edge_pyramid = make_laplace_pyramid(
                    grayscale_img, self.ega_pyramid_level, 1
                )

        out = F.gelu(F.max_pool2d(self.ebn1(self.encoder1(x)), 2, 2))
        t1 = out  # b, c0, H/2, W/2

        artifact_mask = None
        if self.use_artifact_mask:
            with torch.no_grad():
                artifact_mask = make_artifact_mask(
                    x,
                    output_size=t1.shape[2:],
                    **self.artifact_mask_config,
                )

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

        if self.use_ega_v3:
            # Decoder region features are refined by reverse attention, then
            # fused with EGA-enhanced encoder detail. GAB is absent.
            out5 = F.gelu(self.dbn1(self.decoder1(t6)))
            gt_pre5 = self.gt_conv1(out5)
            # E5 has no deeper decoder prediction for EGA. It uses its own
            # coarse prediction only for reverse refinement, then fuses the
            # unmodified encoder skip with the refined decoder feature.
            out5 = self.edge_region_bridge5(t5, out5, gt_pre5)
            gt_pre5 = self.gt_conv1(out5)

            pred4 = F.interpolate(
                gt_pre5, size=t4.shape[2:], mode="bilinear", align_corners=True
            )
            decoder4 = F.gelu(
                F.interpolate(
                    self.dbn2(self.decoder2(out5)), scale_factor=(2, 2),
                    mode="bilinear", align_corners=True,
                )
            )
            encoder4 = self.ega_lite4(t4, edge_pyramid[4], pred4)
            out4 = self.edge_region_bridge4(encoder4, decoder4, pred4)
            gt_pre4 = self.gt_conv2(out4)

            pred3 = F.interpolate(
                gt_pre4, size=t3.shape[2:], mode="bilinear", align_corners=True
            )
            decoder3 = F.gelu(
                F.interpolate(
                    self.dbn3(self.decoder3(out4)), scale_factor=(2, 2),
                    mode="bilinear", align_corners=True,
                )
            )
            encoder3 = self.ega_lite3(t3, edge_pyramid[3], pred3)
            out3 = self.edge_region_bridge3(encoder3, decoder3, pred3)
            gt_pre3 = self.gt_conv3(out3)

            pred2 = F.interpolate(
                gt_pre3, size=t2.shape[2:], mode="bilinear", align_corners=True
            )
            decoder2 = F.gelu(
                F.interpolate(
                    self.dbn4(self.decoder4(out3)), scale_factor=(2, 2),
                    mode="bilinear", align_corners=True,
                )
            )
            encoder2 = self.ega_lite2(t2, edge_pyramid[2], pred2)
            out2 = self.edge_region_bridge2(encoder2, decoder2, pred2)
            gt_pre2 = self.gt_conv4(out2)

            pred1 = F.interpolate(
                gt_pre2, size=t1.shape[2:], mode="bilinear", align_corners=True
            )
            decoder1 = F.gelu(
                F.interpolate(
                    self.dbn5(self.decoder5(out2)), scale_factor=(2, 2),
                    mode="bilinear", align_corners=True,
                )
            )
            encoder1 = self.ega_lite1(t1, edge_pyramid[1], pred1)
            out1 = self.edge_region_bridge1(encoder1, decoder1, pred1)
            gt_pre1 = self.gt_conv5(out1)
            out0 = F.interpolate(
                self.final(out1), scale_factor=(2, 2),
                mode="bilinear", align_corners=True,
            )
            return (
                torch.sigmoid(
                    F.interpolate(gt_pre5, scale_factor=32, mode="bilinear", align_corners=True)
                ),
                torch.sigmoid(
                    F.interpolate(gt_pre4, scale_factor=16, mode="bilinear", align_corners=True)
                ),
                torch.sigmoid(
                    F.interpolate(gt_pre3, scale_factor=8, mode="bilinear", align_corners=True)
                ),
                torch.sigmoid(
                    F.interpolate(gt_pre2, scale_factor=4, mode="bilinear", align_corners=True)
                ),
                torch.sigmoid(
                    F.interpolate(gt_pre1, scale_factor=2, mode="bilinear", align_corners=True)
                ),
            ), torch.sigmoid(out0)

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
                if self.use_ega_v4:
                    t3 = self.ega_lite3(t3, edge_pyramid[3], gt_pre3, out3)
                else:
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
                if self.use_ega_v4:
                    t2 = self.ega_lite2(t2, edge_pyramid[2], gt_pre2, out2)
                else:
                    t2 = self.ega_lite2(
                        t2, edge_pyramid[2], gt_pre2, artifact_mask=artifact_mask
                    )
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
                if self.use_ega_v4:
                    t1 = self.ega_lite1(t1, edge_pyramid[1], gt_pre1, out1)
                else:
                    t1 = self.ega_lite1(
                        t1, edge_pyramid[1], gt_pre1, artifact_mask=artifact_mask
                    )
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
