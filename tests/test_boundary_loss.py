import torch

from utils import BoundaryLoss, GT_BceDiceBoundaryLoss, GT_BceDiceLoss


def test_boundary_loss_uses_signed_distance_and_backpropagates():
    target = torch.zeros(1, 1, 7, 7)
    target[:, :, 2:5, 2:5] = 1
    prediction = torch.full_like(target, 0.5, requires_grad=True)

    loss = BoundaryLoss()(prediction, target)

    assert torch.isfinite(loss)
    loss.backward()
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()
    assert prediction.grad[0, 0, 3, 3] < 0
    assert prediction.grad[0, 0, 0, 0] > 0


def test_boundary_loss_is_zero_for_an_empty_foreground():
    prediction = torch.full((1, 1, 5, 5), 0.5, requires_grad=True)
    target = torch.zeros_like(prediction)

    loss = BoundaryLoss()(prediction, target)

    torch.testing.assert_close(loss, torch.zeros((), dtype=loss.dtype))
    loss.backward()
    torch.testing.assert_close(prediction.grad, torch.zeros_like(prediction))


def test_combined_loss_keeps_the_original_regional_loss_and_adds_weighted_boundary():
    torch.manual_seed(9)
    target = torch.zeros(1, 1, 8, 8)
    target[:, :, 2:6, 2:6] = 1
    out = torch.sigmoid(torch.randn(1, 1, 8, 8, requires_grad=True))
    stages = tuple(torch.sigmoid(torch.randn(1, 1, 8, 8)) for _ in range(5))
    weight = 0.095

    regional = GT_BceDiceLoss()(stages, out, target)
    boundary = BoundaryLoss()(out, target)
    actual = GT_BceDiceBoundaryLoss(boundary_weight=weight)(stages, out, target)

    torch.testing.assert_close(actual, regional + weight * boundary)
