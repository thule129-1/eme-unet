import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
from torchvision import transforms

from datasets.dataset import NPY_datasets
from scripts.generate_augmentation_plan import generate_plan
from utils import myNormalize, myResize, myToTensor


def _write_pair(root, name, offset):
    image_dir = root / 'train' / 'images'
    mask_dir = root / 'train' / 'masks'
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    image = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3) + offset
    mask = np.zeros((4, 5), dtype=np.uint8)
    mask[0:2, 0:3] = 255
    Image.fromarray(image).save(image_dir / f'{name}.png')
    Image.fromarray(mask).save(mask_dir / f'{name}_segmentation.png')


def _config(source, plan_path, seed=42):
    return SimpleNamespace(
        data_path=str(source),
        datasets='isic17',
        epochs=4,
        augmentation_seed=seed,
        augmentation_plan_path=str(plan_path),
        fixed_train_data_path=None,
        horizontal_flip_p=0.5,
        vertical_flip_p=0.5,
        rotation_p=0.5,
        rotation_degree=(0, 360),
        planned_train_pre_transformer=transforms.Compose([
            myNormalize('isic17', train=True),
            myToTensor(),
        ]),
        planned_train_post_transformer=transforms.Compose([
            myResize(8, 8),
        ]),
    )


def test_plan_is_reproducible_and_changes_across_epochs(tmp_path):
    source = tmp_path / 'source'
    _write_pair(source, 'sample_1', 0)
    _write_pair(source, 'sample_2', 10)
    config_a = _config(source, tmp_path / 'plan_a')
    config_b = _config(source, tmp_path / 'plan_b')

    manifest_a = generate_plan(config_a, config_a.augmentation_plan_path)
    manifest_b = generate_plan(config_b, config_b.augmentation_plan_path)
    assert manifest_a['plan_sha256'] == manifest_b['plan_sha256']
    assert manifest_a['source_sha256'] == manifest_b['source_sha256']

    dataset_a = NPY_datasets(str(source), config_a, train=True)
    dataset_b = NPY_datasets(str(source), config_b, train=True)
    with pytest.raises(RuntimeError, match='set_epoch'):
        dataset_a[0]

    saw_different_variant = False
    previous = None
    for epoch in range(1, config_a.epochs + 1):
        dataset_a.set_epoch(epoch)
        dataset_b.set_epoch(epoch)
        image_a, mask_a = dataset_a[0]
        image_b, mask_b = dataset_b[0]
        assert np.array_equal(image_a.numpy(), image_b.numpy())
        assert np.array_equal(mask_a.numpy(), mask_b.numpy())
        if previous is not None and not np.array_equal(previous, image_a.numpy()):
            saw_different_variant = True
        previous = image_a.numpy()
    assert saw_different_variant


def test_plan_rejects_different_source_data(tmp_path):
    source = tmp_path / 'source'
    _write_pair(source, 'sample', 0)
    config = _config(source, tmp_path / 'plan')
    generate_plan(config, config.augmentation_plan_path)

    image_path = source / 'train' / 'images' / 'sample.png'
    changed = np.full((4, 5, 3), 200, dtype=np.uint8)
    Image.fromarray(changed).save(image_path)
    with pytest.raises(ValueError, match='source data'):
        NPY_datasets(str(source), config, train=True)


def test_manifest_records_all_epoch_sample_decisions(tmp_path):
    source = tmp_path / 'source'
    _write_pair(source, 'sample', 0)
    config = _config(source, tmp_path / 'plan')
    manifest = generate_plan(config, config.augmentation_plan_path)
    saved = json.loads((Path(config.augmentation_plan_path) / 'manifest.json').read_text())
    with np.load(Path(config.augmentation_plan_path) / 'plan.npz') as plan:
        assert plan['horizontal_flip'].shape == (config.epochs, 1)
        assert plan['vertical_flip'].shape == (config.epochs, 1)
        assert plan['rotation'].shape == (config.epochs, 1)
        assert plan['rotation_angles'].shape == (config.epochs, 1)
    assert saved['plan_sha256'] == manifest['plan_sha256']
    assert saved['seed'] == 42
    assert saved['rotation_angle_mode'] == 'per_epoch_sample'
    assert saved['format_version'] == 2
