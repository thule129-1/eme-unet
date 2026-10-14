import contextlib
import io

import pytest
import torch
import torch.nn.functional as F

import models.egeunet as egeunet
from utils import GT_BceDiceLoss


def _build_model(**kwargs):
    options = {
        'num_classes': 1,
        'input_channels': 3,
        'c_list': [8, 16, 24, 32, 48, 64],
        'bridge': True,
        'gt_ds': True,
        'use_ega_lite': True,
    }
    options.update(kwargs)
    with contextlib.redirect_stdout(io.StringIO()):
        return egeunet.EGEUNet(**options)


def _reference_gauss_kernel(channels=1):
    kernel = torch.tensor(
        [[1., 4., 6., 4., 1.],
         [4., 16., 24., 16., 4.],
         [6., 24., 36., 24., 6.],
         [4., 16., 24., 16., 4.],
         [1., 4., 6., 4., 1.]],
    )
    kernel /= 256.
    return kernel.repeat(channels, 1, 1, 1)


def _reference_conv_gauss(img, kernel):
    img = F.pad(img, (2, 2, 2, 2), mode='reflect')
    return F.conv2d(img, kernel, groups=img.shape[1])


def _reference_downsample(x):
    return x[:, :, ::2, ::2]


def _reference_upsample(x, channels):
    cc = torch.cat([x, torch.zeros_like(x)], dim=3)
    cc = cc.view(x.shape[0], x.shape[1], x.shape[2] * 2, x.shape[3])
    cc = cc.permute(0, 1, 3, 2)
    cc = torch.cat([cc, torch.zeros_like(cc)], dim=3)
    cc = cc.view(x.shape[0], x.shape[1], x.shape[3] * 2, x.shape[2] * 2)
    x_up = cc.permute(0, 1, 3, 2)
    return _reference_conv_gauss(x_up, 4 * _reference_gauss_kernel(channels))


def _reference_make_laplace(img, channels):
    filtered = _reference_conv_gauss(img, _reference_gauss_kernel(channels))
    down = _reference_downsample(filtered)
    up = _reference_upsample(down, channels)
    if up.shape[2:] != img.shape[2:]:
        up = F.interpolate(up, size=img.shape[2:])
    return img - up


def _reference_make_laplace_pyramid(img, level, channels):
    current = img
    pyramid = []
    for _ in range(level):
        filtered = _reference_conv_gauss(current, _reference_gauss_kernel(channels))
        down = _reference_downsample(filtered)
        up = _reference_upsample(down, channels)
        if up.shape[2:] != current.shape[2:]:
            up = F.interpolate(up, size=current.shape[2:])
        pyramid.append(current - up)
        current = down
    pyramid.append(current)
    return pyramid


@pytest.fixture(scope='module')
def ega_model():
    return _build_model().eval()


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_gaussian_kernel_and_laplace_preserve_dtype_device_and_shape(dtype):
    image = torch.randn(2, 1, 17, 19, dtype=dtype)
    kernel = egeunet.gauss_kernel(1, device=image.device, dtype=image.dtype)
    laplace = egeunet.make_laplace(image, 1)

    assert kernel.shape == (1, 1, 5, 5)
    assert kernel.device == image.device
    assert kernel.dtype == image.dtype
    torch.testing.assert_close(kernel.sum(), torch.ones((), dtype=dtype))
    assert laplace.shape == image.shape
    assert laplace.device == image.device
    assert laplace.dtype == image.dtype


def test_laplace_and_pyramid_match_meganet_reference_exactly():
    torch.manual_seed(7)
    image = torch.randn(2, 1, 65, 67)

    actual_laplace = egeunet.make_laplace(image, 1)
    expected_laplace = _reference_make_laplace(image, 1)
    actual_pyramid = egeunet.make_laplace_pyramid(image, 5, 1)
    expected_pyramid = _reference_make_laplace_pyramid(image, 5, 1)

    assert torch.equal(actual_laplace, expected_laplace)
    assert len(actual_pyramid) == len(expected_pyramid) == 6
    for actual, expected in zip(actual_pyramid, expected_pyramid):
        assert torch.equal(actual, expected)


def test_base_laplace_pyramid_propagates_one_high_frequency_prior():
    torch.manual_seed(17)
    image = torch.randn(2, 1, 64, 96)

    pyramid = egeunet.make_base_laplace_pyramid(image, 2, 1)

    assert [item.shape[2:] for item in pyramid] == [(64, 96), (32, 48), (16, 24)]
    torch.testing.assert_close(pyramid[0], egeunet.make_laplace(image, 1))
    torch.testing.assert_close(
        pyramid[1], F.avg_pool2d(pyramid[0], kernel_size=2, stride=2)
    )
    torch.testing.assert_close(
        pyramid[2], F.avg_pool2d(pyramid[1], kernel_size=2, stride=2)
    )


def test_ega_agreement_is_identity_at_initialization_and_detaches_prediction():
    torch.manual_seed(23)
    module = egeunet.EGAAgreement(8).train()
    x = torch.randn(2, 8, 16, 16, requires_grad=True)
    edge_feature = torch.randn(2, 1, 32, 32)
    pred = torch.randn(2, 1, 16, 16, requires_grad=True)
    decoder_feature = torch.randn(2, 8, 16, 16, requires_grad=True)

    output = module(x, edge_feature, pred, decoder_feature)

    assert output.shape == x.shape
    torch.testing.assert_close(module.alpha.detach(), torch.tensor(0.))
    assert torch.equal(output, x)

    output.sum().backward()
    assert x.grad is not None
    assert decoder_feature.grad is not None
    assert pred.grad is None
    assert module.alpha.grad is not None
    assert torch.isfinite(module.alpha.grad)


def test_ega_agreement_relational_mode_adds_explicit_relation_channels():
    module = egeunet.EGAAgreement(8, explicit_relations=True)

    assert module.explicit_relations
    # decoder context has four channels; edge, boundary, agreement, and
    # conflict contribute four more channels to the mask fusion input.
    assert module.mask_fusion.in_channels == 8

    x = torch.randn(1, 8, 16, 16)
    edge_feature = torch.randn(1, 1, 16, 16)
    pred = torch.randn(1, 1, 16, 16)
    decoder_feature = torch.randn(1, 8, 16, 16)
    torch.testing.assert_close(module(x, edge_feature, pred, decoder_feature), x)


def test_ega_agreement_channelwise_lite_uses_direct_channel_gates():
    module = egeunet.EGAAgreement(8, channelwise_lite=True).train()

    assert module.channelwise_lite
    assert module.channelwise_mask.in_channels == 6
    assert module.channelwise_mask.out_channels == 8
    assert not hasattr(module, 'mask_fusion')
    assert not hasattr(module, 'mask_refine')
    assert not hasattr(module, 'value_project')

    x = torch.randn(2, 8, 16, 16, requires_grad=True)
    edge_feature = torch.randn(2, 1, 32, 32)
    pred = torch.randn(2, 1, 16, 16, requires_grad=True)
    decoder_feature = torch.randn(2, 8, 16, 16, requires_grad=True)
    output = module(x, edge_feature, pred, decoder_feature)

    assert output.shape == x.shape
    torch.testing.assert_close(output, x)
    output.sum().backward()
    assert decoder_feature.grad is not None
    assert pred.grad is None
    assert module.alpha.grad is not None


def test_ega_agreement_channelwise_region_adds_soft_foreground_support():
    module = egeunet.EGAAgreement(
        8, channelwise_lite=True, channelwise_region=True
    ).train()

    assert module.channelwise_lite
    assert module.channelwise_region
    # Four decoder-context channels plus edge, boundary, and region support.
    assert module.channelwise_mask.in_channels == 7
    assert module.channelwise_mask.out_channels == 8

    pred_prob = torch.zeros(1, 1, 17, 17)
    pred_prob[:, :, 6:11, 6:11] = 1.
    support = module._region_support(pred_prob)
    assert support.shape == pred_prob.shape
    assert support[:, :, 8, 8].item() == 1.
    assert support[:, :, 4, 4].item() > 0.

    x = torch.randn(1, 8, 16, 16)
    edge_feature = torch.randn(1, 1, 32, 32)
    pred = torch.randn(1, 1, 16, 16)
    decoder_feature = torch.randn(1, 8, 16, 16)
    torch.testing.assert_close(module(x, edge_feature, pred, decoder_feature), x)


def test_ega_agreement_context_gn_normalizes_only_decoder_context():
    module = egeunet.EGAAgreement(8, decoder_context_group_norm=True).train()

    assert module.decoder_context_group_norm
    assert module.decoder_context_norm.num_groups == 2
    assert module.decoder_context_norm.num_channels == 4
    # The original EGA v4 still receives edge, boundary, and four context
    # channels; only the context tensor is normalized before concatenation.
    assert module.mask_fusion.in_channels == 6

    x = torch.randn(1, 8, 16, 16)
    edge_feature = torch.randn(1, 1, 32, 32)
    pred = torch.randn(1, 1, 16, 16)
    decoder_feature = torch.randn(1, 8, 16, 16)
    torch.testing.assert_close(module(x, edge_feature, pred, decoder_feature), x)

    with pytest.raises(ValueError, match='cannot be combined'):
        egeunet.EGAAgreement(
            8, region_validated=True, decoder_context_group_norm=True
        )


def test_ega_agreement_context_dilated_edge_gate_is_lightweight_and_identity():
    module = egeunet.EGAAgreement(8, context_dilated_edge_gate=True).train()

    assert module.context_dilated_edge_gate
    assert module.edge_gate_project.in_channels == 5
    assert module.edge_gate_project.out_channels == 8
    assert module.edge_gate_norm.num_groups == 4
    assert module.edge_gate_norm.num_channels == 8
    assert [branch.dilation for branch in module.edge_gate_branches] == [
        (1, 1), (2, 2), (3, 3), (5, 5)
    ]
    assert all(branch.groups == 2 for branch in module.edge_gate_branches)
    assert sum(parameter.numel() for parameter in module.parameters()) == 174 + 155
    assert torch.count_nonzero(module.edge_gate_fuse.weight) == 0

    x = torch.randn(1, 8, 16, 16)
    edge_feature = torch.randn(1, 1, 16, 16)
    pred = torch.randn(1, 1, 16, 16)
    decoder_feature = torch.randn(1, 8, 16, 16)
    output = module(x, edge_feature, pred, decoder_feature)

    torch.testing.assert_close(output, x)
    edge_min = torch.sigmoid(module.edge_gate_min_logit)
    edge_max = edge_min + (1.0 - edge_min) * torch.sigmoid(
        module.edge_gate_range_logit
    )
    assert 0 < edge_min < edge_max < 1


def test_ega_v4_keeps_gab_and_starts_equivalent_to_ega_v2():
    input_tensor = torch.randn(1, 3, 64, 64)
    torch.manual_seed(31)
    v2 = _build_model(ega_enhancement='none').eval()
    torch.manual_seed(31)
    v4 = _build_model(ega_enhancement='ega_v4').eval()

    assert isinstance(v4.ega_lite1, egeunet.EGAAgreement)
    assert isinstance(v4.ega_lite2, egeunet.EGAAgreement)
    assert hasattr(v4, 'GAB1') and hasattr(v4, 'GAB2')
    assert not hasattr(v4, 'edge_region_bridge1')

    with torch.no_grad():
        _, v2_output = v2(input_tensor)
        _, v4_output = v4(input_tensor)
    torch.testing.assert_close(v4_output, v2_output, atol=0., rtol=0.)

    torch.manual_seed(31)
    v4_relational = _build_model(ega_enhancement='ega_v4_relational').eval()
    assert v4_relational.ega_lite1.explicit_relations
    assert v4_relational.ega_lite2.explicit_relations
    with torch.no_grad():
        _, relational_output = v4_relational(input_tensor)
    torch.testing.assert_close(relational_output, v2_output, atol=0., rtol=0.)

    torch.manual_seed(31)
    v4_channelwise = _build_model(ega_enhancement='ega_v4_channelwise').eval()
    assert v4_channelwise.ega_lite1.channelwise_lite
    assert v4_channelwise.ega_lite2.channelwise_lite
    assert v4_channelwise.ega_lite1.channelwise_mask.in_channels == 6
    assert v4_channelwise.ega_lite1.channelwise_mask.out_channels == 8
    assert v4_channelwise.ega_lite2.channelwise_mask.in_channels == 10
    assert v4_channelwise.ega_lite2.channelwise_mask.out_channels == 16
    with torch.no_grad():
        _, channelwise_output = v4_channelwise(input_tensor)
    torch.testing.assert_close(channelwise_output, v2_output, atol=0., rtol=0.)

    torch.manual_seed(31)
    v4_channelwise_region = _build_model(
        ega_enhancement='ega_v4_channelwise_region'
    ).eval()
    assert v4_channelwise_region.ega_lite1.channelwise_region
    assert v4_channelwise_region.ega_lite2.channelwise_region
    assert v4_channelwise_region.ega_lite1.channelwise_mask.in_channels == 7
    assert v4_channelwise_region.ega_lite1.channelwise_mask.out_channels == 8
    assert v4_channelwise_region.ega_lite2.channelwise_mask.in_channels == 11
    assert v4_channelwise_region.ega_lite2.channelwise_mask.out_channels == 16
    with torch.no_grad():
        _, channelwise_region_output = v4_channelwise_region(input_tensor)
    torch.testing.assert_close(channelwise_region_output, v2_output, atol=0., rtol=0.)

    torch.manual_seed(31)
    v4_context_gn = _build_model(ega_enhancement='ega_v4_context_gn').eval()
    assert v4_context_gn.ega_lite1.decoder_context_group_norm
    assert v4_context_gn.ega_lite2.decoder_context_group_norm
    assert v4_context_gn.ega_lite1.decoder_context_norm.num_channels == 4
    assert v4_context_gn.ega_lite2.decoder_context_norm.num_channels == 8
    with torch.no_grad():
        _, context_gn_output = v4_context_gn(input_tensor)
    torch.testing.assert_close(context_gn_output, v2_output, atol=0., rtol=0.)

    torch.manual_seed(31)
    v4_context_gate = _build_model(
        ega_enhancement='ega_v4_context_dilated_edge_gate'
    ).eval()
    assert v4_context_gate.ega_lite1.context_dilated_edge_gate
    assert v4_context_gate.ega_lite2.context_dilated_edge_gate
    with torch.no_grad():
        _, context_gate_output = v4_context_gate(input_tensor)
    torch.testing.assert_close(context_gate_output, v2_output, atol=0., rtol=0.)


def test_ega_v4_e3_adds_decoder_conditioned_e3_gate_and_starts_as_baseline():
    input_tensor = torch.randn(1, 3, 64, 64)
    torch.manual_seed(31)
    baseline = _build_model(use_ega_lite=False).eval()
    torch.manual_seed(31)
    v4_e3 = _build_model(ega_enhancement='ega_v4_e3').eval()

    assert v4_e3.ega_stages == ('e1', 'e2', 'e3')
    assert isinstance(v4_e3.ega_lite3, egeunet.EGAAgreement)
    assert hasattr(v4_e3, 'GAB3')

    recorded_shapes = []

    def record_e3(module, inputs, output):
        recorded_shapes.append(tuple(tensor.shape for tensor in inputs))

    handle = v4_e3.ega_lite3.register_forward_hook(record_e3)
    try:
        with torch.no_grad():
            _, baseline_output = baseline(input_tensor)
            _, v4_e3_output = v4_e3(input_tensor)
    finally:
        handle.remove()

    assert recorded_shapes == [
        ((1, 24, 8, 8), (1, 1, 8, 8), (1, 1, 8, 8), (1, 24, 8, 8))
    ]
    torch.testing.assert_close(v4_e3_output, baseline_output, atol=0., rtol=0.)


def test_ega_v4_e1_uses_only_the_highest_resolution_encoder_gate():
    input_tensor = torch.randn(1, 3, 64, 64)
    torch.manual_seed(31)
    baseline = _build_model(use_ega_lite=False).eval()
    torch.manual_seed(31)
    v4_e1 = _build_model(ega_enhancement='ega_v4_e1').eval()

    assert v4_e1.ega_stages == ('e1',)
    assert isinstance(v4_e1.ega_lite1, egeunet.EGAAgreement)
    assert not hasattr(v4_e1, 'ega_lite2')

    recorded_shapes = []

    def record_e1(module, inputs, output):
        recorded_shapes.append(tuple(tensor.shape for tensor in inputs))

    handle = v4_e1.ega_lite1.register_forward_hook(record_e1)
    try:
        with torch.no_grad():
            _, baseline_output = baseline(input_tensor)
            _, v4_e1_output = v4_e1(input_tensor)
    finally:
        handle.remove()

    assert recorded_shapes == [
        ((1, 8, 32, 32), (1, 1, 32, 32), (1, 1, 32, 32), (1, 8, 32, 32))
    ]
    torch.testing.assert_close(v4_e1_output, baseline_output, atol=0., rtol=0.)


def test_ega_lite_normalization_shape_and_parameter_count():
    module = egeunet.EGALite(24)
    spatial_map = torch.tensor(
        [[[[2., 4.], [6., 8.]]], [[[3., 3.], [3., 3.]]]]
    )
    normalized = module._normalize_spatial(spatial_map)

    torch.testing.assert_close(normalized[0].amin(), torch.tensor(0.))
    torch.testing.assert_close(normalized[0].amax(), torch.tensor(1.), atol=1e-6, rtol=0.)
    assert torch.equal(normalized[1], torch.zeros_like(normalized[1]))

    x = torch.randn(2, 24, 32, 40)
    edge_feature = torch.randn(2, 1, 64, 80)
    pred = torch.randn(2, 1, 32, 40)
    output = module(x, edge_feature, pred)

    assert output.shape == x.shape
    assert module.fusion.kernel_size == (1, 1)
    assert module.fusion.in_channels == 48
    assert module.fusion.out_channels == 24
    assert module.fusion.groups == 1
    assert module.fusion.bias is not None
    assert sum(parameter.numel() for parameter in module.parameters()) == 2 * 24 * 24 + 24 + 1
    assert module.alpha.ndim == 0
    torch.testing.assert_close(module.alpha.detach(), torch.tensor(1.))
    assert torch.equal(output, x)
    assert torch.count_nonzero(module.fusion.weight) == 0
    assert torch.count_nonzero(module.fusion.bias) == 0
    assert torch.isfinite(output).all()


def test_ega_lite_uses_edge_boundary_residual_without_channel_split():
    module = egeunet.EGALite(8)
    assert not hasattr(egeunet, 'channel_shuffle')
    assert isinstance(module.fusion, torch.nn.Conv2d)
    assert module.fusion.in_channels == 16
    assert module.fusion.out_channels == 8
    assert module.fusion.groups == 1

    assert egeunet.EGALite(10).fusion.in_channels == 20
    with pytest.raises(ValueError, match='channels must be positive'):
        egeunet.EGALite(0)
    with pytest.raises(ValueError, match='eps must be positive'):
        egeunet.EGALite(8, eps=0)


def test_ega_lite_alpha_scales_the_complete_residual():
    module = egeunet.EGALite(1)
    with torch.no_grad():
        module.fusion.weight.fill_(1.)
        module.fusion.bias.zero_()

    x = torch.ones(1, 1, 4, 4)
    edge_feature = torch.tensor(
        [[[[0., 1., 2., 3.],
           [0., 1., 2., 3.],
           [0., 1., 2., 3.],
           [0., 1., 2., 3.]]]]
    )
    pred = torch.zeros(1, 1, 4, 4)

    with torch.no_grad():
        module.alpha.fill_(0.)
        identity_output = module(x, edge_feature, pred)
        module.alpha.fill_(0.5)
        half_output = module(x, edge_feature, pred)
        module.alpha.fill_(1.)
        full_output = module(x, edge_feature, pred)

    torch.testing.assert_close(identity_output, x)
    torch.testing.assert_close(half_output - x, 0.5 * (full_output - x))


def test_ega_lite_attention_mask_gates_the_fused_correction():
    module = egeunet.EGALite(1, use_attention_mask=True)
    assert not hasattr(module, 'alpha')
    with torch.no_grad():
        module.fusion.weight.fill_(1.)
        module.fusion.bias.zero_()
        module.attention_mask.weight.zero_()
        module.attention_mask.bias.zero_()  # sigmoid(0) = 0.5 everywhere

    x = torch.ones(1, 1, 4, 4)
    edge_feature = torch.tensor(
        [[[[0., 1., 2., 3.],
           [0., 1., 2., 3.],
           [0., 1., 2., 3.],
           [0., 1., 2., 3.]]]]
    )
    pred = torch.zeros(1, 1, 4, 4)

    without_mask = egeunet.EGALite(1)
    with torch.no_grad():
        without_mask.fusion.weight.fill_(1.)
        without_mask.fusion.bias.zero_()

    masked_correction = module(x, edge_feature, pred) - x
    unmasked_correction = without_mask(x, edge_feature, pred) - x
    torch.testing.assert_close(masked_correction, 0.5 * unmasked_correction)


def test_ega_lite_attention_mask_receives_gradients_after_fusion_updates():
    torch.manual_seed(3)
    module = egeunet.EGALite(2, use_attention_mask=True).train()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    x = torch.randn(1, 2, 8, 8)
    edge_feature = torch.randn(1, 1, 8, 8)
    pred = torch.randn(1, 1, 8, 8)

    # Fusion starts at zero, so the first update teaches the correction branch.
    module(x, edge_feature, pred).sum().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    module(x, edge_feature, pred).sum().backward()
    attention_gradient = module.attention_mask.weight.grad
    assert attention_gradient is not None
    assert torch.isfinite(attention_gradient).all()
    assert torch.count_nonzero(attention_gradient) > 0


def test_ega_lite_detaches_prediction_guidance():
    module = egeunet.EGALite(8)
    with torch.no_grad():
        module.fusion.weight.fill_(1.)

    x = torch.randn(2, 8, 8, 8, requires_grad=True)
    edge_feature = torch.randn(2, 1, 8, 8)
    pred = torch.randn(2, 1, 8, 8, requires_grad=True)

    module(x, edge_feature, pred).sum().backward()

    assert x.grad is not None
    assert pred.grad is None


def test_artifact_masks_detect_dark_lines_and_corners_without_masking_center():
    hair_image = torch.ones(1, 3, 64, 64)
    hair_image[:, :, :, 31:33] = 0.
    hair_mask = egeunet.make_directional_dark_hair_mask(hair_image)

    assert hair_mask.shape == (1, 1, 64, 64)
    assert hair_mask[:, :, :, 30:34].mean() > 0.9
    assert torch.equal(hair_mask[:, :, :, :10], torch.zeros_like(hair_mask[:, :, :, :10]))

    compact_image = torch.ones(1, 3, 64, 64)
    compact_image[:, :, 28:36, 28:36] = 0.
    compact_mask = egeunet.make_directional_dark_hair_mask(compact_image)
    assert compact_mask.max() < 0.05

    corner_image = torch.ones(1, 3, 64, 64)
    corner_image[:, :, :8, :8] = 0.
    corner_image[:, :, 28:36, 28:36] = 0.
    corner_mask = egeunet.make_dark_corner_mask(corner_image)

    assert corner_mask.shape == (1, 1, 64, 64)
    assert corner_mask[:, :, :8, :8].mean() > 0.5
    assert torch.equal(
        corner_mask[:, :, 28:36, 28:36],
        torch.zeros_like(corner_mask[:, :, 28:36, 28:36]),
    )
    assert torch.isfinite(hair_mask).all()
    assert torch.isfinite(compact_mask).all()
    assert torch.isfinite(corner_mask).all()


def test_artifact_mask_suppresses_only_the_edge_branch():
    module = egeunet.EGALite(1, use_artifact_mask=True)
    with torch.no_grad():
        module.fusion.weight.zero_()
        module.fusion.weight[:, 0].fill_(1.)
        module.fusion.bias.zero_()

    x = torch.ones(1, 1, 8, 8)
    edge_feature = torch.arange(64, dtype=torch.float32).reshape(1, 1, 8, 8)
    pred = torch.zeros(1, 1, 8, 8)
    clear_mask = torch.zeros(1, 1, 8, 8)
    full_mask = torch.ones(1, 1, 8, 8)

    clear_output = module(x, edge_feature, pred, clear_mask)
    masked_output = module(x, edge_feature, pred, full_mask)

    assert torch.count_nonzero(clear_output - x) > 0
    torch.testing.assert_close(masked_output, x)
    with pytest.raises(ValueError, match='requires artifact_mask'):
        module(x, edge_feature, pred)


def test_region_attention_is_soft_dilated_and_prediction_is_detached():
    module = egeunet.EGALite(
        1,
        use_region_attention=True,
        region_kernel_size=3,
    )
    with torch.no_grad():
        module.fusion.weight.zero_()
        module.fusion.weight[:, 2].fill_(1.)
        module.fusion.bias.zero_()

    x = torch.ones(1, 1, 5, 5, requires_grad=True)
    edge_feature = torch.zeros(1, 1, 5, 5)
    pred = torch.full((1, 1, 5, 5), -4., requires_grad=True)
    with torch.no_grad():
        pred[:, :, 2, 2] = 4.

    output = module(x, edge_feature, pred)
    expected_attention = F.max_pool2d(torch.sigmoid(pred.detach()), 3, 1, 1)

    torch.testing.assert_close(output - x, expected_attention)
    output.sum().backward()
    assert x.grad is not None
    assert pred.grad is None
    assert module.branch_names == ['edge', 'boundary', 'region']
    assert module.fusion.in_channels == 3


def test_ega_lite_validates_tensor_contract():
    module = egeunet.EGALite(8)
    x = torch.randn(2, 8, 8, 8)
    edge_feature = torch.randn(2, 1, 16, 16)
    pred = torch.randn(2, 1, 8, 8)

    with pytest.raises(ValueError, match='4D'):
        module(x[0], edge_feature, pred)
    with pytest.raises(ValueError, match='batch size'):
        module(x, edge_feature[:1], pred)
    with pytest.raises(ValueError, match='configured for 8 x channels'):
        module(torch.randn(2, 12, 8, 8), edge_feature, pred)
    with pytest.raises(ValueError, match='at least 3'):
        module(torch.randn(2, 8, 2, 8), edge_feature, pred[:, :, :2, :])
    with pytest.raises(ValueError, match='non-empty'):
        module(x, torch.randn(2, 1, 0, 16), pred)
    with pytest.raises(ValueError, match='image edge'):
        module(x, edge_feature.repeat(1, 2, 1, 1), pred)
    with pytest.raises(ValueError, match='Prediction and encoder'):
        module(x, edge_feature, pred[:, :, :4, :4])
    with pytest.raises(ValueError, match='same dtype'):
        module(x, edge_feature.double(), pred)


@pytest.mark.parametrize('size', [64, 96, 128, 256])
def test_model_forward_supported_sizes(ega_model, size):
    sample = torch.randn(1, 3, size, size)
    with torch.inference_mode():
        deep_outputs, final_output = ega_model(sample)

    assert len(deep_outputs) == 5
    assert all(output.shape == (1, 1, size, size) for output in deep_outputs)
    assert final_output.shape == (1, 1, size, size)
    assert all(torch.isfinite(output).all() for output in (*deep_outputs, final_output))


def test_model_forward_supports_single_channel_rectangular_input():
    model = _build_model(input_channels=1).eval()
    sample = torch.randn(1, 1, 64, 96)
    with torch.inference_mode():
        deep_outputs, final_output = model(sample)

    assert all(output.shape == (1, 1, 64, 96) for output in deep_outputs)
    assert final_output.shape == (1, 1, 64, 96)


def test_model_uses_scale_matched_pyramid_and_ega_lite_only_before_gab2_and_gab1(
    monkeypatch, ega_model
):
    calls = {'pyramid': 0, 'laplace': 0}
    pyramid_levels = []
    stage_records = []
    original_pyramid = egeunet.make_laplace_pyramid
    original_laplace = egeunet.make_laplace

    def counted_pyramid(*args, **kwargs):
        calls['pyramid'] += 1
        pyramid_levels.append(args[1])
        return original_pyramid(*args, **kwargs)

    def counted_laplace(*args, **kwargs):
        calls['laplace'] += 1
        return original_laplace(*args, **kwargs)

    monkeypatch.setattr(egeunet, 'make_laplace_pyramid', counted_pyramid)
    monkeypatch.setattr(egeunet, 'make_laplace', counted_laplace)
    handles = []
    for stage in (2, 1):
        ega_module = getattr(ega_model, f'ega_lite{stage}')
        gab_module = getattr(ega_model, f'GAB{stage}')
        record = {'stage': stage}
        stage_records.append(record)

        def record_ega(module, inputs, output, record=record):
            record['ega_input'] = tuple(inputs[0].shape)
            record['edge_input'] = tuple(inputs[1].shape)
            record['ega_output'] = tuple(output.shape)

        def record_fusion(module, inputs, output, record=record):
            record['concat'] = tuple(inputs[0].shape)
            record['fusion'] = tuple(output.shape)

        def record_gab(module, inputs, record=record):
            record['gab_low'] = tuple(inputs[1].shape)

        handles.extend([
            ega_module.register_forward_hook(record_ega),
            ega_module.fusion.register_forward_hook(record_fusion),
            gab_module.register_forward_pre_hook(record_gab),
        ])
    try:
        with torch.inference_mode():
            ega_model(torch.randn(1, 3, 64, 64))
    finally:
        for handle in handles:
            handle.remove()

    assert calls == {'pyramid': 1, 'laplace': 2}
    assert pyramid_levels == [3]
    assert [record['ega_input'] for record in stage_records] == [
        (1, 16, 16, 16),
        (1, 8, 32, 32),
    ]
    assert [record['edge_input'] for record in stage_records] == [
        (1, 1, 16, 16),
        (1, 1, 32, 32),
    ]
    for record in stage_records:
        batch, channels, height, width = record['ega_input']
        assert record['concat'] == (batch, 2 * channels, height, width)
        assert record['fusion'] == record['ega_input']
        assert record['ega_output'] == record['ega_input']
        assert record['gab_low'] == record['ega_input']
    assert not hasattr(ega_model, 'ega_lite3')
    assert not hasattr(ega_model, 'ega_lite4')
    assert not hasattr(ega_model, 'ega_lite5')


def test_model_rejects_invalid_ega_lite_configuration_and_input(ega_model):
    with pytest.raises(ValueError, match='bridge=True'):
        _build_model(bridge=False)
    with pytest.raises(ValueError, match='gt_ds=True'):
        _build_model(gt_ds=False)
    with pytest.raises(ValueError, match='input_channels'):
        _build_model(input_channels=4)
    with pytest.raises(ValueError, match='at least 64'):
        ega_model(torch.randn(1, 3, 32, 32))
    with pytest.raises(ValueError, match='multiples of 32'):
        ega_model(torch.randn(1, 3, 100, 100))
    with pytest.raises(ValueError, match='configured for 3 input channels'):
        ega_model(torch.randn(1, 4, 64, 64))


def test_baseline_skips_laplacian_and_learnable_fusion_adds_expected_parameters(
    monkeypatch,
):
    torch.manual_seed(42)
    baseline = _build_model(use_ega_lite=False).eval()
    torch.manual_seed(42)
    enhanced = _build_model(use_ega_lite=True).eval()

    def unexpected_edge_call(*args, **kwargs):
        raise AssertionError('baseline must not create grayscale or Laplacian features')

    monkeypatch.setattr(egeunet, 'rgb_to_grayscale', unexpected_edge_call)
    monkeypatch.setattr(egeunet, 'make_laplace_pyramid', unexpected_edge_call)
    with torch.inference_mode():
        baseline(torch.randn(1, 3, 64, 64))

    baseline_parameters = sum(parameter.numel() for parameter in baseline.parameters())
    enhanced_parameters = sum(parameter.numel() for parameter in enhanced.parameters())
    assert enhanced_parameters - baseline_parameters == 666

    extra_state_keys = set(enhanced.state_dict()) - set(baseline.state_dict())
    expected_fusion_keys = {
        f'ega_lite{stage}.fusion.{name}'
        for stage in range(1, 3)
        for name in ('weight', 'bias')
    }
    expected_alpha_keys = {f'ega_lite{stage}.alpha' for stage in range(1, 3)}
    assert extra_state_keys == expected_fusion_keys | expected_alpha_keys
    assert not any(key.startswith('ega_lite3.') for key in enhanced.state_dict())
    assert not any(key.startswith('ega_lite4.') for key in enhanced.state_dict())
    assert not any(key.startswith('ega_lite5.') for key in enhanced.state_dict())
    for stage in range(1, 3):
        ega_lite = getattr(enhanced, f'ega_lite{stage}')
        fusion = ega_lite.fusion
        torch.testing.assert_close(ega_lite.alpha.detach(), torch.tensor(1.))
        assert torch.count_nonzero(fusion.weight) == 0
        assert torch.count_nonzero(fusion.bias) == 0
    for key, baseline_value in baseline.state_dict().items():
        assert torch.equal(baseline_value, enhanced.state_dict()[key])


@pytest.mark.parametrize(
    'enhancement', ['none', 'artifact', 'region', 'combined', 'attention']
)
def test_all_ega_enhancements_start_as_the_exact_baseline(enhancement):
    torch.manual_seed(42)
    baseline = _build_model(use_ega_lite=False).eval()
    torch.manual_seed(42)
    enhanced = _build_model(
        use_ega_lite=True,
        ega_enhancement=enhancement,
    ).eval()
    sample = torch.rand(1, 3, 64, 64) * 255.

    with torch.inference_mode():
        baseline_deep, baseline_output = baseline(sample)
        enhanced_deep, enhanced_output = enhanced(sample)

    assert torch.equal(baseline_output, enhanced_output)
    assert all(
        torch.equal(baseline_item, enhanced_item)
        for baseline_item, enhanced_item in zip(baseline_deep, enhanced_deep)
    )


@pytest.mark.parametrize(
    'enhancement', ['none', 'artifact', 'region', 'combined', 'attention']
)
def test_ega_construction_preserves_baseline_rng_state(enhancement):
    torch.manual_seed(42)
    _build_model(use_ega_lite=False)
    expected_next_random_value = torch.rand(16)

    torch.manual_seed(42)
    _build_model(use_ega_lite=True, ega_enhancement=enhancement)
    actual_next_random_value = torch.rand(16)

    assert torch.equal(actual_next_random_value, expected_next_random_value)


@pytest.mark.parametrize(
    ('stage', 'module_name', 'channels', 'spatial_size', 'pyramid_level'),
    [
        ('e3', 'ega_lite3', 24, 8, 4),
        ('e4', 'ega_lite4', 32, 4, 5),
        ('d3', 'ega_lite_d3', 24, 8, 4),
    ],
)
def test_model_enables_exactly_one_scale_matched_ablation_stage(
    monkeypatch, stage, module_name, channels, spatial_size, pyramid_level
):
    model = _build_model(ega_stage=stage).eval()
    ega_modules = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, egeunet.EGALite)
    }
    assert set(ega_modules) == {module_name}
    assert model.ega_stages == (stage,)

    recorded_levels = []
    recorded_inputs = []
    original_pyramid = egeunet.make_laplace_pyramid

    def record_pyramid(*args, **kwargs):
        recorded_levels.append(args[1])
        return original_pyramid(*args, **kwargs)

    def record_ega(module, inputs, output):
        recorded_inputs.append((tuple(inputs[0].shape), tuple(inputs[1].shape)))

    monkeypatch.setattr(egeunet, 'make_laplace_pyramid', record_pyramid)
    handle = ega_modules[module_name].register_forward_hook(record_ega)
    try:
        with torch.inference_mode():
            model(torch.randn(1, 3, 64, 64))
    finally:
        handle.remove()

    assert recorded_levels == [pyramid_level]
    expected_shape = (1, channels, spatial_size, spatial_size)
    expected_edge_shape = (1, 1, spatial_size, spatial_size)
    assert recorded_inputs == [(expected_shape, expected_edge_shape)]


def test_model_rejects_invalid_or_disabled_ega_ablation_stage():
    with pytest.raises(ValueError, match='Unsupported ega_stage'):
        _build_model(ega_stage='e5')
    with pytest.raises(ValueError, match='string or None'):
        _build_model(ega_stage=3)
    with pytest.raises(ValueError, match='requires use_ega_lite=True'):
        _build_model(use_ega_lite=False, ega_stage='e3')


@pytest.mark.parametrize(
    ('enhancement', 'expected_in_channels'),
    [
        ('artifact', (16, 32)),
        ('region', (24, 48)),
        ('combined', (24, 48)),
        ('attention', (16, 32)),
    ],
)
def test_model_supports_e1_e2_enhancement_modes(
    enhancement, expected_in_channels
):
    model = _build_model(ega_enhancement=enhancement).eval()
    sample = torch.rand(1, 3, 64, 64) * 255.

    with torch.inference_mode():
        deep_outputs, final_output = model(sample)

    assert model.ega_stages == ('e1', 'e2')
    assert model.ega_lite1.fusion.in_channels == expected_in_channels[0]
    assert model.ega_lite2.fusion.in_channels == expected_in_channels[1]
    if enhancement == 'attention':
        assert model.ega_lite1.attention_mask.in_channels == 8
        assert model.ega_lite2.attention_mask.in_channels == 16
    assert all(output.shape == (1, 1, 64, 64) for output in deep_outputs)
    assert final_output.shape == (1, 1, 64, 64)
    assert torch.isfinite(final_output).all()


def test_ega_v3_replaces_gab_with_all_scale_reverse_attention_ega():
    model = _build_model(ega_enhancement='ega_v3').eval()
    sample = torch.rand(1, 3, 64, 64) * 255.

    assert model.ega_stages == ('e1', 'e2', 'e3', 'e4')
    assert not hasattr(model, 'GAB1')
    assert not hasattr(model, 'GAB2')
    assert not hasattr(model, 'GAB3')
    assert not hasattr(model, 'GAB4')
    assert not hasattr(model, 'GAB5')
    assert isinstance(model.edge_region_bridge5, egeunet.EdgeRegionBridge)
    assert model.edge_region_bridge5.reverse_fusion.in_channels == 48
    assert model.edge_region_bridge5.fusion.in_channels == 96
    for stage, channels in ((1, 8), (2, 16), (3, 24), (4, 32)):
        module = getattr(model, f'ega_lite{stage}')
        assert module.use_attention_mask
        assert not hasattr(module, 'alpha')
        assert module.fusion.in_channels == 2 * channels
        bridge = getattr(model, f'edge_region_bridge{stage}')
        assert isinstance(bridge, egeunet.EdgeRegionBridge)
        assert bridge.reverse_fusion.in_channels == channels
        assert bridge.fusion.in_channels == 2 * channels

    with torch.inference_mode():
        deep_outputs, final_output = model(sample)

    assert all(output.shape == (1, 1, 64, 64) for output in deep_outputs)
    assert final_output.shape == (1, 1, 64, 64)
    assert torch.isfinite(final_output).all()


def test_ega_v3_1_adds_encoder_refined_residual_at_every_bridge():
    model = _build_model(ega_enhancement='ega_v3_1').eval()
    sample = torch.rand(1, 3, 64, 64) * 255.

    assert model.ega_stages == ('e1', 'e2', 'e3', 'e4')
    assert not hasattr(model, 'GAB1')
    for stage in range(1, 6):
        bridge = getattr(model, f'edge_region_bridge{stage}')
        assert bridge.fusion_mode == 'encoder_residual'
        assert bridge.grouped_dilated_fusion is None

    with torch.inference_mode():
        deep_outputs, final_output = model(sample)

    assert all(output.shape == (1, 1, 64, 64) for output in deep_outputs)
    assert final_output.shape == (1, 1, 64, 64)
    assert torch.isfinite(final_output).all()


@pytest.mark.parametrize(
    ('enhancement', 'fusion_mode'),
    [
        ('ega_v3_1_weighted', 'weighted_residual'),
        ('ega_v3_2', 'weighted_sum'),
        ('ega_v3_2_projected', 'projected'),
    ],
)
def test_ega_v3_fusion_ablations_have_the_expected_bridge_modes(
    enhancement, fusion_mode
):
    model = _build_model(ega_enhancement=enhancement).eval()
    sample = torch.rand(1, 3, 64, 64) * 255.

    assert model.ega_stages == ('e1', 'e2', 'e3', 'e4')
    assert not hasattr(model, 'GAB1')
    for stage in range(1, 6):
        bridge = getattr(model, f'edge_region_bridge{stage}')
        assert bridge.fusion_mode == fusion_mode
        assert bridge.grouped_dilated_fusion is None
        if fusion_mode == 'weighted_residual':
            assert bridge.encoder_scale.item() == 1.0
            assert bridge.decoder_scale.item() == 1.0
            assert bridge.fusion_scale.item() == 1.0
        elif fusion_mode == 'weighted_sum':
            assert bridge.fusion is None
            assert bridge.fusion_mask is None
            assert bridge.encoder_scale.item() == 1.0
            assert bridge.decoder_scale.item() == 1.0
        else:
            assert bridge.fusion is None
            assert bridge.fusion_mask is None

    with torch.inference_mode():
        deep_outputs, final_output = model(sample)

    assert all(output.shape == (1, 1, 64, 64) for output in deep_outputs)
    assert final_output.shape == (1, 1, 64, 64)
    assert torch.isfinite(final_output).all()


@pytest.mark.parametrize(
    ('fusion_mode', 'expects_encoder_residual'),
    [
        ('residual', False),
        ('encoder_residual', True),
        ('weighted_residual', True),
        ('weighted_sum', True),
        ('projected', True),
    ],
)
def test_edge_region_bridge_fusion_modes_have_expected_initial_outputs(
    fusion_mode, expects_encoder_residual
):
    bridge = egeunet.EdgeRegionBridge(8, fusion_mode=fusion_mode).eval()
    encoder = torch.randn(2, 8, 16, 16)
    decoder = torch.randn(2, 8, 16, 16)
    prediction = torch.randn(2, 1, 16, 16)

    with torch.inference_mode():
        output = bridge(encoder, decoder, prediction)

    expected = decoder + encoder if expects_encoder_residual else decoder
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize(
    'enhancement', ['ega_v3_1_weighted', 'ega_v3_2', 'ega_v3_2_projected']
)
def test_ega_v3_fusion_ablations_match_ega_v3_1_at_initialization(enhancement):
    torch.manual_seed(42)
    ega_v3_1 = _build_model(ega_enhancement='ega_v3_1').eval()
    torch.manual_seed(42)
    ablation = _build_model(ega_enhancement=enhancement).eval()
    sample = torch.rand(1, 3, 64, 64) * 255.

    with torch.inference_mode():
        ega_v3_1_deep, ega_v3_1_output = ega_v3_1(sample)
        ablation_deep, ablation_output = ablation(sample)

    assert torch.equal(ablation_output, ega_v3_1_output)
    assert all(
        torch.equal(ablation_item, ega_v3_1_item)
        for ablation_item, ega_v3_1_item in zip(ablation_deep, ega_v3_1_deep)
    )


def test_ega_v3_dilated_fusion_uses_gab_dilation_rates():
    model = _build_model(ega_enhancement='ega_v3_dilated_fusion').eval()
    sample = torch.rand(1, 3, 64, 64) * 255.

    for stage, channels in ((1, 8), (2, 16), (3, 24), (4, 32), (5, 48)):
        bridge = getattr(model, f'edge_region_bridge{stage}')
        dilated_fusion = bridge.grouped_dilated_fusion
        assert isinstance(dilated_fusion, egeunet.GroupedDilatedFusion)
        assert dilated_fusion.d_list == (1, 2, 5, 7)
        assert all(branch.groups == channels // 4 for branch in dilated_fusion.branches)
        assert all(branch.bias is None for branch in dilated_fusion.branches)

    with torch.inference_mode():
        deep_outputs, final_output = model(sample)

    assert all(output.shape == (1, 1, 64, 64) for output in deep_outputs)
    assert final_output.shape == (1, 1, 64, 64)
    assert torch.isfinite(final_output).all()


def test_ega_v3_dilated_fusion_preserves_ega_v3_initialization():
    torch.manual_seed(42)
    ega_v3 = _build_model(ega_enhancement='ega_v3').eval()
    torch.manual_seed(42)
    dilated = _build_model(ega_enhancement='ega_v3_dilated_fusion').eval()

    ega_v3_state = ega_v3.state_dict()
    dilated_state = dilated.state_dict()
    for key, value in ega_v3_state.items():
        assert torch.equal(value, dilated_state[key])

    sample = torch.rand(1, 3, 64, 64) * 255.
    with torch.inference_mode():
        _, ega_v3_output = ega_v3(sample)
        _, dilated_output = dilated(sample)
    assert torch.equal(ega_v3_output, dilated_output)


def test_model_rejects_invalid_enhancement_configuration():
    with pytest.raises(ValueError, match='Unsupported ega_enhancement'):
        _build_model(ega_enhancement='unknown')
    with pytest.raises(ValueError, match='requires use_ega_lite=True'):
        _build_model(use_ega_lite=False, ega_enhancement='region')
    with pytest.raises(ValueError, match='do not combine'):
        _build_model(ega_stage='e3', ega_enhancement='artifact')
    with pytest.raises(ValueError, match='odd integer'):
        _build_model(
            ega_enhancement='artifact',
            artifact_hair_kernel_size=4,
        )


def test_configured_loss_backward_is_finite():
    model = _build_model().train()
    images = torch.randn(1, 3, 64, 64, requires_grad=True)
    targets = (torch.rand(1, 1, 64, 64) > 0.5).float()

    deep_outputs, final_output = model(images)
    loss = GT_BceDiceLoss(wb=1, wd=1)(deep_outputs, final_output, targets)
    loss.backward()

    gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
    assert torch.isfinite(loss)
    assert images.grad is not None and torch.isfinite(images.grad).all()
    assert all(gradient is not None for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is not available')
def test_laplace_kernel_follows_cuda_input():
    image = torch.randn(1, 1, 17, 19, device='cuda')
    kernel = egeunet.gauss_kernel(1, device=image.device, dtype=image.dtype)
    laplace = egeunet.make_laplace(image, 1)
    assert kernel.device == image.device
    assert kernel.dtype == image.dtype
    assert laplace.device == image.device
