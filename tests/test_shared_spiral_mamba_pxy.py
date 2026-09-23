import pytest
import torch
from torch import nn

import models.egeunet as egeunet


class TestMamba(nn.Module):
    """CPU-safe test double with the same [B, L, D] contract as Mamba."""

    __test__ = False

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.calls = 0

    def forward(self, sequence):
        self.calls += 1
        return self.proj(sequence)


@pytest.fixture
def use_test_mamba(monkeypatch):
    monkeypatch.setattr(egeunet, "Mamba", TestMamba)


@pytest.mark.parametrize("height,width", [(1, 1), (2, 2), (3, 4), (4, 3), (5, 5)])
def test_spiral_indices_are_complete_unique_and_invertible(height, width):
    order = egeunet.clockwise_spiral_indices(height, width)
    numel = height * width

    assert order.shape == (numel,)
    assert torch.unique(order).numel() == numel
    assert order.min().item() == 0
    assert order.max().item() == numel - 1

    inverse_order = torch.empty_like(order)
    inverse_order[order] = torch.arange(numel)
    image = torch.arange(numel).reshape(1, 1, height, width)
    sequence = egeunet.SharedSpiralMambaPxy._spiral_serialize(image, order)
    restored = egeunet.SharedSpiralMambaPxy._inverse_spiral(
        sequence, inverse_order, height, width
    )
    torch.testing.assert_close(restored, image)


def test_spiral_starts_top_left_and_moves_clockwise():
    expected = torch.tensor([0, 1, 2, 3, 7, 11, 15, 14, 13, 12, 8, 4, 5, 6, 10, 9])
    torch.testing.assert_close(egeunet.clockwise_spiral_indices(4, 4), expected)


@pytest.mark.parametrize(
    "dim_in,dim_out",
    [(24, 32), (32, 48), (48, 64), (64, 48), (48, 32), (32, 24)],
)
@pytest.mark.parametrize("height,width", [(8, 8), (7, 11)])
def test_all_ege_transitions_preserve_spatial_shape(
    use_test_mamba, dim_in, dim_out, height, width
):
    block = egeunet.SharedSpiralMambaPxy(dim_in, dim_out)
    output = block(torch.randn(2, dim_in, height, width))
    assert output.shape == (2, dim_out, height, width)


def test_three_groups_call_one_shared_mamba_instance(use_test_mamba):
    block = egeunet.SharedSpiralMambaPxy(24, 32)
    block(torch.randn(1, 24, 3, 4))

    mamba_modules = [module for module in block.modules() if isinstance(module, TestMamba)]
    assert mamba_modules == [block.shared_mamba]
    assert block.shared_mamba.calls == 3

    state_keys = tuple(block.state_dict())
    assert any(key.startswith("shared_mamba.") for key in state_keys)
    assert not any("mamba1" in key or "mamba2" in key or "mamba3" in key for key in state_keys)


def test_initialization_and_pvm_configuration(use_test_mamba):
    block = egeunet.SharedSpiralMambaPxy(48, 64)

    assert block.shared_mamba.d_model == 12
    assert block.shared_mamba.d_state == 16
    assert block.shared_mamba.d_conv == 4
    assert block.shared_mamba.expand == 2
    assert block.pxy.shape == (1, 12, 8, 8)
    torch.testing.assert_close(block.pxy, torch.ones_like(block.pxy))
    torch.testing.assert_close(block.alpha, torch.zeros_like(block.alpha))
    torch.testing.assert_close(block.skip_scale, torch.ones_like(block.skip_scale))
    assert sum(isinstance(module, nn.LayerNorm) for module in block.modules()) == 1


def test_backward_reaches_all_learnable_components(use_test_mamba):
    block = egeunet.SharedSpiralMambaPxy(24, 32)
    output = block(torch.randn(2, 24, 5, 7, requires_grad=True))
    output.square().mean().backward()

    assert block.shared_mamba.proj.weight.grad is not None
    assert block.pxy.grad is not None
    assert torch.count_nonzero(block.pxy.grad) == 0
    assert block.alpha.grad is not None
    assert block.skip_scale.grad is not None
    assert block.proj.weight.grad is not None


def test_original_pvm_processes_all_four_groups_with_one_mamba(use_test_mamba):
    block = egeunet.PVMLayer(48, 64)
    output = block(torch.randn(2, 48, 5, 7))

    assert output.shape == (2, 64, 5, 7)
    assert block.mamba.calls == 4
    assert block.mamba.d_model == 12
    assert block.mamba.d_state == 16
    assert block.mamba.d_conv == 4
    assert block.mamba.expand == 2
    assert not hasattr(block, "pxy")
    assert not hasattr(block, "alpha")


def test_original_pvm_matches_paper_equations(use_test_mamba):
    block = egeunet.PVMLayer(48, 64)
    image = torch.randn(2, 48, 5, 7)

    batch, channels, height, width = image.shape
    sequence = image.reshape(batch, channels, height * width).transpose(-1, -2)
    normalized = block.norm(sequence)
    groups = torch.chunk(normalized, 4, dim=2)
    processed = [
        block.mamba(group) + block.skip_scale * group
        for group in groups
    ]
    expected = block.proj(block.norm(torch.cat(processed, dim=2)))
    expected = expected.transpose(-1, -2).reshape(
        batch, block.output_dim, height, width
    )

    actual = block(image)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_egeunet_uses_original_pvm_only_at_bottleneck_pair(use_test_mamba):
    model = egeunet.EGEUNet(use_bottleneck_pvm=True)
    blocks = dict(model.named_children())

    for name in ("encoder4", "encoder5", "decoder2", "decoder3"):
        assert isinstance(
            blocks[name][0],
            egeunet.Grouped_multi_axis_Hadamard_Product_Attention,
        )

    expected_pvm = {
        "encoder6": (48, 64),
        "decoder1": (64, 48),
    }
    for name, dimensions in expected_pvm.items():
        block = blocks[name][0]
        assert isinstance(block, egeunet.PVMLayer)
        assert (block.input_dim, block.output_dim) == dimensions

    assert sum(
        isinstance(module, egeunet.PVMLayer) for module in model.modules()
    ) == 2
    assert not any(
        isinstance(module, egeunet.SharedSpiralMambaPxy)
        for module in model.modules()
    )


def test_egeunet_can_disable_bottleneck_pvm_for_baseline():
    model = egeunet.EGEUNet(use_bottleneck_pvm=False)

    for block in (
        model.encoder4[0],
        model.encoder5[0],
        model.encoder6[0],
        model.decoder1[0],
        model.decoder2[0],
        model.decoder3[0],
    ):
        assert isinstance(
            block,
            egeunet.Grouped_multi_axis_Hadamard_Product_Attention,
        )

    assert not any(isinstance(module, egeunet.PVMLayer) for module in model.modules())


def test_ege_initializer_preserves_mamba_internal_initialization(monkeypatch):
    class InitializationProbeMamba(nn.Module):
        def __init__(self, d_model, **kwargs):
            super().__init__()
            self.dt_proj = nn.Linear(d_model, d_model)
            with torch.no_grad():
                self.dt_proj.weight.fill_(0.125)
                self.dt_proj.bias.fill_(0.25)
            self.dt_proj.bias._no_reinit = True

        def forward(self, sequence):
            return self.dt_proj(sequence)

    monkeypatch.setattr(egeunet, "Mamba", InitializationProbeMamba)
    model = egeunet.EGEUNet(use_bottleneck_pvm=True)

    for module in model.modules():
        if isinstance(module, InitializationProbeMamba):
            torch.testing.assert_close(
                module.dt_proj.weight,
                torch.full_like(module.dt_proj.weight, 0.125),
            )
            torch.testing.assert_close(
                module.dt_proj.bias,
                torch.full_like(module.dt_proj.bias, 0.25),
            )

    torch.testing.assert_close(
        model.encoder1[0].bias,
        torch.zeros_like(model.encoder1[0].bias),
    )
