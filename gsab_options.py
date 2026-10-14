ABLATION_OPTIONS = {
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
    # Cross share plus an XY branch for x1 only: adaptive pool to 8x8,
    # DWConv3x3 -> GELU -> Conv1x1, bilinear upsample, and multiplication
    # with x1.  Its result is added to x1's regular cross-share fusion.
    'gsab-cross-share-x1-spatial-pool': {
        'encoder4_feature_kernel_sizes': (3, 3, 3),
        'feature_channel_mixing': True,
        'use_spatial_prior': False,
        'cross_feature_gate': True,
        'share_cross_feature_projector': True,
        'cross_feature_x1_spatial_pool': True,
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

# Backward-compatible aliases for commands created before the experiments were
# renamed. New runs should use the two attention names above.
ABLATION_OPTIONS['gsab-cross-directional-local-shared'] = (
    ABLATION_OPTIONS['gsab-cross-axel-attention']
)
ABLATION_OPTIONS['gsab-cross-3x3-local-shared'] = (
    ABLATION_OPTIONS['gsab-cross-spatial-attention']
)

