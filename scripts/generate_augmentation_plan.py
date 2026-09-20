#!/usr/bin/env python3
"""Generate a reproducible per-epoch augmentation plan."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _training_pairs(data_path):
    images_dir = Path(data_path) / 'train' / 'images'
    masks_dir = Path(data_path) / 'train' / 'masks'
    image_paths = sorted(path for path in images_dir.iterdir() if path.is_file())
    mask_paths = sorted(path for path in masks_dir.iterdir() if path.is_file())
    if not image_paths:
        raise ValueError(f'No training images found in {images_dir}.')
    if len(image_paths) != len(mask_paths):
        raise ValueError(
            f'Training image/mask count differs: {len(image_paths)} images and '
            f'{len(mask_paths)} masks.'
        )

    pairs = list(zip(image_paths, mask_paths))
    for image_path, mask_path in pairs:
        image_stem = image_path.stem
        mask_stem = mask_path.stem.removesuffix('_segmentation')
        if image_stem != mask_stem:
            raise ValueError(
                f'Image/mask ordering mismatch: {image_path.name} and '
                f'{mask_path.name}.'
            )
    return pairs


def _plan_hash(seed, angles, horizontal, vertical, rotation, source_files):
    digest = hashlib.sha256()
    digest.update(np.asarray([seed], dtype=np.int64).tobytes())
    digest.update(np.ascontiguousarray(angles).tobytes())
    digest.update(np.ascontiguousarray(horizontal).tobytes())
    digest.update(np.ascontiguousarray(vertical).tobytes())
    digest.update(np.ascontiguousarray(rotation).tobytes())
    for pair in source_files:
        digest.update(pair['image'].encode('utf-8'))
        digest.update(b'\0')
        digest.update(pair['mask'].encode('utf-8'))
        digest.update(b'\0')
    return digest.hexdigest()


def _source_hash(pairs):
    digest = hashlib.sha256()
    for image_path, mask_path in pairs:
        for path in (image_path, mask_path):
            digest.update(path.name.encode('utf-8'))
            digest.update(b'\0')
            with path.open('rb') as file:
                for chunk in iter(lambda: file.read(1024 * 1024), b''):
                    digest.update(chunk)
    return digest.hexdigest()


def generate_plan(config, output_path, seed=None, epochs=None):
    """Generate and atomically publish an augmentation plan."""
    seed = config.augmentation_seed if seed is None else seed
    epochs = config.epochs if epochs is None else epochs
    if epochs <= 0:
        raise ValueError('epochs must be positive.')

    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(
            f'{output_path} already exists. Reuse it for every compared model, '
            'or choose a new versioned plan path.'
        )

    pairs = _training_pairs(config.data_path)
    num_samples = len(pairs)
    rng = np.random.default_rng(seed)

    # Each item/epoch receives an independent rotation decision and angle. The
    # complete draw is stored so paired model runs see exactly the same values.
    degree_min, degree_max = config.rotation_degree
    decisions = rng.random((epochs, num_samples, 3))
    horizontal = decisions[:, :, 0] < config.horizontal_flip_p
    vertical = decisions[:, :, 1] < config.vertical_flip_p
    rotation = decisions[:, :, 2] < config.rotation_p
    rotation_angles = rng.uniform(
        degree_min, degree_max, size=(epochs, num_samples)
    ).astype(np.float32)

    source_files = [
        {'image': image.name, 'mask': mask.name}
        for image, mask in pairs
    ]
    content_hash = _plan_hash(
        seed, rotation_angles, horizontal, vertical, rotation, source_files
    )
    manifest = {
        'format_version': 2,
        'dataset': config.datasets,
        'seed': seed,
        'epochs': epochs,
        'num_samples': num_samples,
        'plan_sha256': content_hash,
        'source_sha256': _source_hash(pairs),
        'rotation_angle_mode': 'per_epoch_sample',
        'rotation_degree': [degree_min, degree_max],
        'probabilities': {
            'horizontal_flip': config.horizontal_flip_p,
            'vertical_flip': config.vertical_flip_p,
            'rotation': config.rotation_p,
        },
        'source_files': source_files,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = Path(tempfile.mkdtemp(
        prefix=f'.{output_path.name}.tmp-', dir=output_path.parent
    ))
    try:
        np.savez_compressed(
            temp_path / 'plan.npz',
            horizontal_flip=horizontal,
            vertical_flip=vertical,
            rotation=rotation,
            rotation_angles=rotation_angles,
        )
        with (temp_path / 'manifest.json').open('w', encoding='utf-8') as file:
            json.dump(manifest, file, indent=2)
            file.write('\n')
        os.replace(temp_path, output_path)
        return manifest
    except Exception:
        shutil.rmtree(temp_path, ignore_errors=True)
        raise


def parse_args():
    parser = argparse.ArgumentParser(
        description='Generate a shared per-epoch augmentation plan.'
    )
    parser.add_argument(
        '--output',
        help='Plan directory (defaults to config.augmentation_plan_path).',
    )
    parser.add_argument('--seed', type=int, help='Override augmentation seed.')
    parser.add_argument('--epochs', type=int, help='Override number of epochs.')
    return parser.parse_args()


def main():
    args = parse_args()
    from configs.config_setting import setting_config

    output = args.output or setting_config.augmentation_plan_path
    manifest = generate_plan(
        setting_config, output, seed=args.seed, epochs=args.epochs
    )
    print(f'Augmentation plan saved to: {output}')
    print(f"Epochs: {manifest['epochs']}")
    print(f"Samples per epoch: {manifest['num_samples']}")
    print(
        'Rotation angles: independently sampled per epoch/sample from '
        f"{manifest['rotation_degree']}"
    )
    print(f"Plan SHA-256: {manifest['plan_sha256']}")


if __name__ == '__main__':
    main()
