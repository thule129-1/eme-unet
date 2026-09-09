import pytest
import torch

from models.egeunet import GABRBAttention, EGEUNet, group_aggregation_bridge


@pytest.mark.parametrize(
    ('channels', 'raw_channels', 'attention_channels'),
    [(8, 4, 2), (16, 6, 5), (24, 8, 8), (32, 12, 10), (48, 16, 16)],
)
def test_channel_split_and_attention_shapes(channels, raw_channels, attention_channels):
    module = GABRBAttention()
    xl = torch.randn(2, channels, 7, 9)
    logits = torch.randn(2, 1, 5, 6)

    reverse = module.build_reverse_attention(logits, xl.shape[-2:], xl.size(0))
    boundary = module.build_boundary_attention(1.0 - reverse)
    enhanced = module(xl, logits)

    assert raw_channels + attention_channels + attention_channels == channels
    assert reverse.shape == boundary.shape == (2, 1, 7, 9)
    assert torch.all((reverse >= 0) & (reverse <= 1))
    assert torch.all((boundary >= 0) & (boundary <= 1))
    assert torch.isfinite(reverse).all()
    assert torch.isfinite(boundary).all()
    assert enhanced.shape == xl.shape


def test_generalized_interleave_preserves_raw_remainder():
    raw = torch.tensor([[[[0.]], [[1.]], [[2.]], [[3.]]]])
    ra = torch.tensor([[[[10.]], [[11.]]]])
    ba = torch.tensor([[[[20.]], [[21.]]]])

    output = GABRBAttention.interleave_three_branches(raw, ra, ba)

    assert output.flatten().tolist() == [0., 10., 20., 1., 11., 21., 2., 3.]


@pytest.mark.parametrize('logit', [-20.0, 20.0])
def test_all_background_and_all_foreground_boundary_masks_are_finite(logit):
    module = GABRBAttention()
    logits = torch.full((2, 1, 8, 8), logit)
    reverse = module.build_reverse_attention(logits, (8, 8), 2)
    boundary = module.build_boundary_attention(1.0 - reverse)

    assert torch.isfinite(boundary).all()
    assert torch.all((boundary >= 0) & (boundary <= 1))
    assert torch.equal(boundary, torch.ones_like(boundary))


def test_empty_batch_is_supported():
    output = GABRBAttention()(torch.empty(0, 8, 7, 9), torch.empty(0, 1, 5, 6))

    assert output.shape == (0, 8, 7, 9)


def test_rb_output_uses_xl_dtype_when_mask_dtype_differs():
    module = GABRBAttention()
    xl = torch.randn(2, 8, 7, 9, dtype=torch.float32)
    logits = torch.randn(2, 1, 5, 6, dtype=torch.float64, requires_grad=True)

    output = module(xl, logits)
    output.mean().backward()

    assert output.dtype == xl.dtype
    assert output.device == xl.device
    assert logits.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is not available')
def test_rb_output_returns_to_xl_cuda_device():
    module = GABRBAttention()
    xl = torch.randn(2, 8, 7, 9, device='cuda', requires_grad=True)
    logits = torch.randn(2, 1, 5, 6, requires_grad=True)

    output = module(xl, logits)
    output.mean().backward()

    assert output.device == xl.device
    assert output.dtype == xl.dtype
    assert xl.grad is not None
    assert logits.grad is not None


def test_reverse_attention_path_propagates_gradient_but_boundary_path_is_detached():
    module = GABRBAttention()
    xl = torch.randn(2, 8, 6, 6, requires_grad=True)
    logits = torch.randn(2, 1, 4, 4, requires_grad=True)

    module(xl, logits).square().mean().backward()

    assert xl.grad is not None
    assert logits.grad is not None
    assert torch.count_nonzero(logits.grad) > 0


def test_original_gab_baseline_mode_still_runs():
    gab = group_aggregation_bridge(16, 8, rb_attention=False)
    output = gab(torch.randn(2, 16, 6, 6), torch.randn(2, 8, 9, 9), torch.randn(2, 1, 9, 9))

    assert gab.rb_module is None
    assert output.shape == (2, 8, 9, 9)


def test_rb_gab_resizes_logits_for_attention_and_original_mask_path():
    gab = group_aggregation_bridge(16, 8, rb_attention=True)
    logits = torch.randn(2, 1, 5, 7, dtype=torch.float64, requires_grad=True)
    captured_group = []

    def capture_group(_, inputs):
        captured_group.append(inputs[0].detach())

    handle = gab.g0.register_forward_pre_hook(capture_group)
    output = gab(torch.randn(2, 16, 6, 6), torch.randn(2, 8, 9, 9), logits)
    handle.remove()
    output.mean().backward()

    expected_logits = torch.nn.functional.interpolate(
        logits.detach().float(), size=(9, 9), mode='bilinear', align_corners=False
    )
    assert output.shape == (2, 8, 9, 9)
    assert output.dtype == torch.float32
    assert torch.allclose(captured_group[0][:, -1:], expected_logits)
    assert logits.grad is not None


@pytest.mark.parametrize(
    ('bridge', 'gt_ds'),
    [(False, True), (True, False), (False, False)],
)
def test_rb_rejects_configs_without_gab_decoder_logits(bridge, gt_ds):
    with pytest.raises(ValueError, match='requires bridge=True and gt_ds=True'):
        EGEUNet(bridge=bridge, gt_ds=gt_ds, rb_attention=True)


def test_full_egeunet_forward_and_backward_with_rb_attention():
    model = EGEUNet(rb_attention=True)
    predictions, output = model(torch.randn(2, 3, 64, 64))
    loss = output.mean() + sum(prediction.mean() for prediction in predictions)
    loss.backward()

    assert output.shape == (2, 1, 64, 64)
    assert all(prediction.grad_fn is not None for prediction in predictions)
