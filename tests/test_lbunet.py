import torch

from models.egeunet import EGEUNet
from models.lbunet import SoftDecoupleLBUNet, SoftDecoupledPredictionHead
from utils import SoftDecoupledDeepSupervisionLoss


def test_prediction_head_fuses_predicted_probabilities_and_backpropagates():
    torch.manual_seed(1)
    head = SoftDecoupledPredictionHead(4)
    feature = torch.randn(2, 4, 8, 8, requires_grad=True)

    _, region, boundary, segmentation = head(feature)
    expected = torch.sigmoid(
        head.segmentation_conv(torch.cat((region, boundary), dim=1))
    )
    torch.testing.assert_close(segmentation, expected)

    segmentation.mean().backward()
    assert head.region_conv.weight.grad is not None
    assert head.boundary_conv.weight.grad is not None
    assert head.segmentation_conv.weight.grad is not None


def test_soft_decouple_lbunet_forward_contract():
    model = SoftDecoupleLBUNet().eval()
    with torch.no_grad():
        stages, final_segmentation = model(torch.randn(1, 3, 256, 256))

    assert len(stages) == 5
    for stage in stages:
        assert len(stage) == 3
        for prediction in stage:
            assert tuple(prediction.shape) == (1, 1, 256, 256)
            assert torch.all((prediction >= 0) & (prediction <= 1))
    assert tuple(final_segmentation.shape) == (1, 1, 256, 256)
    assert torch.all((final_segmentation >= 0) & (final_segmentation <= 1))


def test_one_end_to_end_optimizer_step_updates_all_prediction_heads():
    torch.manual_seed(2)
    model = SoftDecoupleLBUNet().train()
    criterion = SoftDecoupledDeepSupervisionLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    images = torch.randn(2, 3, 64, 64)
    mask = torch.zeros(2, 1, 64, 64)
    mask[:, :, 12:52, 14:50] = 1
    region = torch.zeros_like(mask)
    region[:, :, 18:46, 20:44] = 0.5
    boundary = mask - region

    stages, final_segmentation = model(images)
    loss = criterion(stages, final_segmentation, mask, region, boundary)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    assert torch.isfinite(loss)
    for head in model.prediction_heads:
        assert head.region_conv.weight.grad is not None
        assert head.boundary_conv.weight.grad is not None
        assert head.segmentation_conv.weight.grad is not None


def test_original_egeunet_forward_contract_is_unchanged():
    model = EGEUNet().eval()
    with torch.no_grad():
        auxiliary, output = model(torch.randn(1, 3, 64, 64))
    assert len(auxiliary) == 5
    assert tuple(output.shape) == (1, 1, 64, 64)

