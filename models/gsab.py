"""GSAB GHPA ablation building block."""
import torch
from torch import nn
import torch.nn.functional as F

from models.egeunet import LayerNorm


class DeterministicGridAvgPool2d(nn.Module):
    """Pool to a fixed grid without CUDA's non-deterministic adaptive backward.

    EGE-UNet trains on 256x256 inputs, so each GHPA spatial branch has a
    feature-map size of 32, 16, or 8.  Those sizes divide the 8x8 target grid
    exactly.  A regular non-overlapping average pool is mathematically the
    same operation as adaptive average pooling in that case, but it has a
    deterministic CUDA backward implementation.

    The adaptive fallback preserves forward compatibility for atypical sizes;
    strict deterministic training should use the configured 256x256 input.
    """

    def __init__(self, output_size=(8, 8)):
        super().__init__()
        self.output_size = tuple(output_size)

    def forward(self, x):
        output_height, output_width = self.output_size
        input_height, input_width = x.shape[-2:]
        if (
            input_height >= output_height
            and input_width >= output_width
            and input_height % output_height == 0
            and input_width % output_width == 0
        ):
            kernel_size = (
                input_height // output_height,
                input_width // output_width,
            )
            return F.avg_pool2d(x, kernel_size=kernel_size, stride=kernel_size)
        return F.adaptive_avg_pool2d(x, self.output_size)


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
                 feature_channel_mixing=False, prior_channel_mixing=False,
                 gated_spatial_modulation=False,
                 share_feature_projectors=False,
                 use_spatial_prior=True,
                 cross_axis_modulation=True,
                 cross_feature_gate=False,
                 share_cross_feature_projector=True,
                 cross_feature_residual_scaling=False,
                 cross_feature_residual_fusion=False,
                 cross_feature_gate_all_groups=False,
                 cross_feature_postmix=False,
                 cross_feature_local_postmix=False,
                 cross_feature_qkv_attention=False,
                 cross_feature_x1_spatial_pool=False,
                 cross_feature_x123_spatial_pool=False,
                 cross_feature_x123_spatial_alpha=False,
                 cross_feature_x4_spatial_pool=False,
                 cross_feature_x1_spatial_pool_sigmoid=False,
                 cross_feature_x1_spatial_pool_alpha=False,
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
        if cross_feature_gate_all_groups and not cross_feature_gate:
            raise ValueError(
                "cross_feature_gate_all_groups requires cross_feature_gate=True"
            )
        if cross_feature_x1_spatial_pool and not cross_feature_gate:
            raise ValueError(
                "cross_feature_x1_spatial_pool requires cross_feature_gate=True"
            )
        if cross_feature_x123_spatial_pool and not cross_feature_gate:
            raise ValueError(
                "cross_feature_x123_spatial_pool requires cross_feature_gate=True"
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
                cross_feature_x123_spatial_pool,
                cross_feature_x4_spatial_pool,
        )) > 1:
            raise ValueError(
                "select at most one of x1, x123, or x4 spatial pooling"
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
        if (cross_feature_x1_spatial_pool or cross_feature_x123_spatial_pool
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
        self.cross_feature_postmix = cross_feature_postmix
        self.cross_feature_local_postmix = cross_feature_local_postmix
        self.cross_feature_qkv_attention = cross_feature_qkv_attention
        self.cross_feature_x1_spatial_pool = cross_feature_x1_spatial_pool
        self.cross_feature_x123_spatial_pool = cross_feature_x123_spatial_pool
        self.cross_feature_x123_spatial_alpha = cross_feature_x123_spatial_alpha
        self.cross_feature_x4_spatial_pool = cross_feature_x4_spatial_pool
        self.cross_feature_x1_spatial_pool_sigmoid = (
            cross_feature_x1_spatial_pool_sigmoid
        )
        self.cross_feature_x1_spatial_pool_alpha = (
            cross_feature_x1_spatial_pool_alpha
        )
        self.cross_feature_gate_sigmoid = cross_feature_gate_sigmoid
        self.cross_feature_gate_kernel = cross_feature_gate_kernel
        self.cross_feature_group_count = (
            4 if self.cross_feature_gate_all_groups else 3
        )

        def directional_convs(kernel_size, orientation, channel_mixing):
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
            return nn.Sequential(
                depthwise,
                nn.GELU(),
                nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
            )

        # A shared projector reuses its directional weights for x1, x2, and
        # x3. Prior projectors remain group-specific in either configuration.
        feature_projector_count = (
            1 if self.share_feature_projectors else self.cross_feature_group_count
        )
        feature_projector_kernel_sizes = self.feature_kernel_sizes
        if self.cross_feature_gate_all_groups:
            # x4 receives the same directional processing as x1/x2/x3.  The
            # fourth feature projector uses the final configured kernel size.
            feature_projector_kernel_sizes += (self.feature_kernel_sizes[-1],)
        self.feature_conv_1x3 = nn.ModuleList([
            directional_convs(kernel_size, 'horizontal', feature_channel_mixing)
            for kernel_size in feature_projector_kernel_sizes[:feature_projector_count]
        ])
        self.feature_conv_3x1 = nn.ModuleList([
            directional_convs(kernel_size, 'vertical', feature_channel_mixing)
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
                1 if self.share_cross_feature_projector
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
                self.x1_spatial_pool = DeterministicGridAvgPool2d((8, 8))
                self.x1_spatial_projection = nn.Sequential(
                    nn.Conv2d(
                        c_dim_in, c_dim_in, kernel_size=3, padding=1,
                        groups=c_dim_in, bias=True,
                    ),
                    nn.GELU(),
                    nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
                )
                if self.cross_feature_x1_spatial_pool_alpha:
                    # Keep the sigmoid variant functionally identical to
                    # cross-share at initialization.  Alpha learns how much
                    # of its bounded XY branch should be injected.
                    self.x1_spatial_scale = nn.Parameter(torch.zeros(1))
            if self.cross_feature_x123_spatial_pool:
                # x1/x2/x3 each receive their own coarse XY branch.  The
                # projectors deliberately remain group-specific, like the
                # directional feature projectors in the cross-share block.
                self.x123_spatial_pool = DeterministicGridAvgPool2d((8, 8))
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
                self.x4_spatial_pool = DeterministicGridAvgPool2d((8, 8))
                self.x4_spatial_projection = nn.Sequential(
                    nn.Conv2d(
                        c_dim_in, c_dim_in, kernel_size=3, padding=1,
                        groups=c_dim_in, bias=True,
                    ),
                    nn.GELU(),
                    nn.Conv2d(c_dim_in, c_dim_in, kernel_size=1, bias=True),
                )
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
        if not self.cross_feature_gate_all_groups:
            self.dw = nn.Sequential(
                nn.Conv2d(c_dim_in, c_dim_in, 1),
                nn.GELU(),
                nn.Conv2d(c_dim_in, c_dim_in, kernel_size=3, padding=1,
                          groups=c_dim_in)
            )
        self.norm1 = LayerNorm(dim_in, eps=1e-6, data_format='channels_first')
        self.norm2 = LayerNorm(dim_in, eps=1e-6, data_format='channels_first')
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

    def forward(self, x):
        x1, x2, x3, x4 = torch.chunk(self.norm1(x), 4, dim=1)
        groups = (x1, x2, x3, x4) if self.cross_feature_gate_all_groups else (
            x1, x2, x3
        )
        outputs = []
        x1_spatial = None
        if self.cross_feature_x1_spatial_pool:
            spatial_map = self.x1_spatial_projection(self.x1_spatial_pool(x1))
            spatial_map = F.interpolate(
                spatial_map, size=x1.shape[2:], mode='bilinear',
                align_corners=True,
            )
            if self.cross_feature_x1_spatial_pool_sigmoid:
                spatial_map = torch.sigmoid(spatial_map)
            x1_spatial = x1 * spatial_map
            if self.cross_feature_x1_spatial_pool_alpha:
                x1_spatial = self.x1_spatial_scale * x1_spatial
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
                    if i == 0 and x1_spatial is not None:
                        fused = fused + x1_spatial
                    elif x123_spatial is not None:
                        fused = fused + x123_spatial[i]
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

        if not self.cross_feature_gate_all_groups:
            x4_output = self.dw(x4)
            if x4_spatial is not None:
                x4_output = x4_output + x4_spatial
            outputs.append(x4_output)
        return self.ldw(self.norm2(torch.cat(outputs, dim=1)))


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
        self.spatial_pool = DeterministicGridAvgPool2d((8, 8))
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
        self.spatial_pool = DeterministicGridAvgPool2d((8, 8))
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

