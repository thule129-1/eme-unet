import torch
import torch.nn.functional as F

from utils import SoftDecoupledDeepSupervisionLoss


def _dice_loss(prediction, target):
    prediction = prediction.reshape(prediction.shape[0], -1)
    target = target.reshape(target.shape[0], -1)
    intersection = (prediction * target).sum(dim=1)
    score = (2 * intersection + 1) / (
        prediction.sum(dim=1) + target.sum(dim=1) + 1
    )
    return 1 - score.mean()


def test_soft_decoupled_loss_matches_declared_formula():
    segmentation_target = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])
    region_target = torch.tensor([[[[0.2, 1.0], [0.0, 0.0]]]])
    boundary_target = segmentation_target - region_target

    region_prediction = torch.full_like(region_target, 0.4)
    boundary_prediction = torch.full_like(boundary_target, 0.3)
    stage_segmentation = torch.full_like(segmentation_target, 0.6)
    final_segmentation = torch.full_like(segmentation_target, 0.7)
    stage = (region_prediction, boundary_prediction, stage_segmentation)
    stages = (stage, stage, stage, stage, stage)
    stage_weights = (1.0, 0.0, 0.0, 0.0, 0.0)

    criterion = SoftDecoupledDeepSupervisionLoss(
        stage_weights=stage_weights
    )
    actual = criterion(
        stages,
        final_segmentation,
        segmentation_target,
        region_target,
        boundary_target,
    )

    final_loss = F.binary_cross_entropy(
        final_segmentation, segmentation_target
    ) + _dice_loss(final_segmentation, segmentation_target)
    stage_loss = (
        F.binary_cross_entropy(region_prediction, region_target)
        + F.binary_cross_entropy(boundary_prediction, boundary_target)
        + F.binary_cross_entropy(stage_segmentation, segmentation_target)
        + _dice_loss(stage_segmentation, segmentation_target)
    )
    torch.testing.assert_close(actual, final_loss + stage_loss)

