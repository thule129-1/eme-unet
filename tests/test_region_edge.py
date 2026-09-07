import torch

from datasets.dataset import make_region_edge_labels
from models.egeunet import EGEUNet, region_edge_guided_gab
from utils import RegionEdgeDeepSupervisionLoss, myResize


def test_soft_labels_are_complementary_and_background_free():
    mask = torch.zeros(1, 9, 9)
    mask[:, 2:7, 2:7] = 1
    region, edge = make_region_edge_labels(mask)

    assert torch.all(region[mask == 0] == 0)
    assert torch.all(edge[mask == 0] == 0)
    assert 0 <= region.min() <= region.max() <= 1
    assert 0 <= edge.min() <= edge.max() <= 1
    assert torch.allclose(region + edge, mask)
    assert region[0, 4, 4] > edge[0, 4, 4]
    assert edge[0, 2, 2] > region[0, 2, 2]


def test_soft_labels_match_the_binarized_augmented_segmentation_target():
    mask = torch.zeros(1, 5, 5)
    mask[:, 1:4, 1:4] = 1
    _, resized_mask = myResize(8, 8)((torch.zeros(3, 5, 5), mask))
    segmentation_target = (resized_mask > 0.5).to(resized_mask.dtype)
    region, edge = make_region_edge_labels(segmentation_target)

    assert torch.allclose(region + edge, segmentation_target)


def test_region_edge_gab_handles_non_divisible_channels_and_resizes_guidance():
    bridge = region_edge_guided_gab(dim_xh=11, dim_xl=7)
    output = bridge(
        torch.randn(2, 11, 5, 6),
        torch.randn(2, 7, 9, 10),
        torch.rand(2, 1, 3, 4),
        torch.rand(2, 1, 4, 5),
    )
    assert output.shape == (2, 7, 9, 10)


def test_baseline_forward_api_and_state_dict_are_unchanged():
    model = EGEUNet(region_edge_mode='baseline')
    clone = EGEUNet(region_edge_mode='baseline')
    clone.load_state_dict(model.state_dict(), strict=True)
    deep_predictions, output = model(torch.randn(1, 3, 64, 64))

    assert len(deep_predictions) == 5
    assert output.shape == (1, 1, 64, 64)


def test_region_edge_modes_forward_and_backward():
    target = torch.zeros(1, 1, 64, 64)
    target[:, :, 16:48, 16:48] = 1
    region_target, edge_target = make_region_edge_labels(target)

    for mode in ('aux_only', 'guided_no_consistency', 'guided_concat', 'full'):
        model = EGEUNet(region_edge_mode=mode)
        predictions = model(torch.randn(1, 3, 64, 64))
        loss = RegionEdgeDeepSupervisionLoss(include_consistency=mode == 'full')(
            predictions, target, region_target, edge_target
        )
        loss.backward()

        assert len(predictions['deep_seg']) == 5
        assert len(predictions['region']) == 5
        assert len(predictions['edge']) == 5
        assert predictions['out'].shape == target.shape
        assert torch.isfinite(loss)


def test_consistency_loss_is_zero_when_predictions_match_sum():
    criterion = RegionEdgeDeepSupervisionLoss(
        lambda_seg=0, lambda_region=0, lambda_edge=0, lambda_cons=1,
        include_consistency=True,
    )
    region = tuple(torch.full((1, 1, 2, 2), 0.2) for _ in range(5))
    edge = tuple(torch.full((1, 1, 2, 2), 0.3) for _ in range(5))
    predictions = {
        'deep_seg': tuple(torch.full((1, 1, 2, 2), 0.5) for _ in range(5)),
        'region': region,
        'edge': edge,
        'out': torch.full((1, 1, 4, 4), 0.5),
    }
    zeros = torch.zeros(1, 1, 4, 4)
    assert torch.isclose(criterion(predictions, zeros, zeros, zeros), torch.tensor(0.0))


def test_loss_is_finite_for_empty_and_tiny_lesions():
    criterion = RegionEdgeDeepSupervisionLoss(include_consistency=True)
    predictions = {
        'deep_seg': tuple(torch.full((1, 1, 2, 2), 0.5) for _ in range(5)),
        'region': tuple(torch.full((1, 1, 2, 2), 0.5) for _ in range(5)),
        'edge': tuple(torch.full((1, 1, 2, 2), 0.5) for _ in range(5)),
        'out': torch.full((1, 1, 4, 4), 0.5),
    }
    empty_mask = torch.zeros(1, 1, 4, 4)
    tiny_mask = empty_mask.clone()
    tiny_mask[:, :, 1, 1] = 1
    for mask in (empty_mask, tiny_mask):
        region, edge = make_region_edge_labels(mask)
        assert torch.isfinite(criterion(predictions, mask, region, edge))
