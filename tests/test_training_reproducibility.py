import random

import torch

import utils


def test_rotation_samples_angle_at_call_time_after_seeding(monkeypatch):
    sampled_angles = []

    def record_rotation(value, angle):
        sampled_angles.append(angle)
        return value

    monkeypatch.setattr(utils.TF, "rotate", record_rotation)
    transform = utils.myRandomRotation(p=1.0, degree=(0, 360))
    sample = (torch.zeros(1, 2, 2), torch.zeros(1, 2, 2))

    utils.set_seed(42)
    transform(sample)
    first_angle = sampled_angles[-1]

    utils.set_seed(42)
    transform(sample)
    second_angle = sampled_angles[-1]

    expected_rng = random.Random(42)
    expected_rng.random()
    expected_angle = expected_rng.uniform(0, 360)
    assert first_angle == second_angle
    assert first_angle == expected_angle
