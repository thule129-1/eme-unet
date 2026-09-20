import torch
from torch import nn

from models.egeunet import (
    EGEUNet,
    AxialLiteMamba,
    Grouped_multi_axis_Hadamard_Product_Attention,
    MambaGHPA,
)


def _parameter_count(module):
    return sum(parameter.numel() for parameter in module.parameters())


class _RecordingIdentitySSM(nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, sequence):
        self.inputs.append(sequence.detach().clone())
        return sequence


def test_axial_scan_uses_width_then_height_sequences():
    branch = AxialLiteMamba(dim=2, bottleneck_ratio=1.0)
    branch.reduce = nn.Identity()
    branch.expand = nn.Identity()
    branch.ssm = _RecordingIdentitySSM()
    feature = torch.arange(1 * 2 * 2 * 3).reshape(1, 2, 2, 3).float()

    output = branch(feature)

    horizontal, vertical = branch.ssm.inputs
    expected_horizontal = feature.permute(0, 2, 3, 1).reshape(2, 3, 2)
    expected_vertical = feature.permute(0, 3, 2, 1).reshape(3, 2, 2)
    assert torch.equal(horizontal, expected_horizontal)
    assert torch.equal(vertical, expected_vertical)
    assert torch.equal(output, 3 * feature)


def test_mamba_ghpa_stage_shapes_parameters_and_gradients():
    stage_specs = ((24, 32, 32, 3), (32, 48, 16, 4), (48, 64, 8, 6))

    for dim_in, dim_out, spatial, hidden_dim in stage_specs:
        baseline = Grouped_multi_axis_Hadamard_Product_Attention(
            dim_in, dim_out)
        modified = MambaGHPA(dim_in, dim_out)
        feature = torch.randn(2, dim_in, spatial, spatial, requires_grad=True)

        output = modified(feature)
        output.mean().backward()

        assert output.shape == (2, dim_out, spatial, spatial)
        assert modified.hw_mamba.hidden_dim == hidden_dim
        assert _parameter_count(modified) < _parameter_count(baseline)
        assert all(parameter.grad is not None
                   for parameter in modified.hw_mamba.parameters())


def test_mamba_option_changes_only_encoder_ghpa_stages():
    baseline = EGEUNet(use_mamba_ghpa=False)
    modified = EGEUNet(use_mamba_ghpa=True)

    for stage in (4, 5, 6):
        baseline_ghpa = getattr(baseline, f'encoder{stage}')[0]
        modified_ghpa = getattr(modified, f'encoder{stage}')[0]
        assert type(baseline_ghpa) is \
            Grouped_multi_axis_Hadamard_Product_Attention
        assert type(modified_ghpa) is MambaGHPA

        baseline_unchanged_keys = {
            key for key in baseline_ghpa.state_dict()
            if not key.startswith(('params_xy', 'conv_xy'))
        }
        modified_unchanged_keys = {
            key for key in modified_ghpa.state_dict()
            if not key.startswith('hw_mamba')
        }
        assert modified_unchanged_keys == baseline_unchanged_keys

    for stage in (1, 2, 3):
        assert type(getattr(modified, f'decoder{stage}')[0]) is \
            Grouped_multi_axis_Hadamard_Product_Attention


def test_full_mamba_egeunet_forward_and_backward():
    model = EGEUNet(use_mamba_ghpa=True)
    image = torch.randn(1, 3, 64, 64, requires_grad=True)

    deep_outputs, output = model(image)
    loss = output.mean() + sum(prediction.mean()
                               for prediction in deep_outputs)
    loss.backward()

    assert output.shape == (1, 1, 64, 64)
    assert all(prediction.shape == output.shape
               for prediction in deep_outputs)
    assert torch.isfinite(image.grad).all()
    for stage in (4, 5, 6):
        branch = getattr(model, f'encoder{stage}')[0].hw_mamba
        assert all(parameter.grad is not None
                   for parameter in branch.parameters())
