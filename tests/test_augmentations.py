import torch

import utils


def test_set_seed_enables_strict_determinism():
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    previous_benchmark = torch.backends.cudnn.benchmark
    previous_cudnn_deterministic = torch.backends.cudnn.deterministic
    previous_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    previous_cudnn_tf32 = torch.backends.cudnn.allow_tf32

    try:
        utils.set_seed(42)

        assert torch.are_deterministic_algorithms_enabled()
        assert torch.backends.cudnn.benchmark is False
        assert torch.backends.cudnn.deterministic is True
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cudnn.allow_tf32 is False
    finally:
        torch.use_deterministic_algorithms(previous_deterministic)
        torch.backends.cudnn.benchmark = previous_benchmark
        torch.backends.cudnn.deterministic = previous_cudnn_deterministic
        torch.backends.cuda.matmul.allow_tf32 = previous_matmul_tf32
        torch.backends.cudnn.allow_tf32 = previous_cudnn_tf32


def test_random_rotation_samples_a_new_angle_per_call(monkeypatch):
    sampled_angles = iter((10.0, 20.0))
    uniform_calls = []
    applied_angles = []

    def fake_uniform(lower, upper):
        uniform_calls.append((lower, upper))
        return next(sampled_angles)

    def fake_rotate(tensor, angle):
        applied_angles.append(angle)
        return tensor

    monkeypatch.setattr(utils.random, 'uniform', fake_uniform)
    monkeypatch.setattr(utils.TF, 'rotate', fake_rotate)

    transform = utils.myRandomRotation(p=1.0, degree=(0, 360))
    assert uniform_calls == []

    sample = (torch.zeros(3, 8, 8), torch.zeros(1, 8, 8))
    transform(sample)
    transform(sample)

    assert uniform_calls == [(0, 360), (0, 360)]
    assert applied_angles == [10.0, 10.0, 20.0, 20.0]
