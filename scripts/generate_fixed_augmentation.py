#!/usr/bin/env python3
"""Materialize the training transform once for fair model comparisons."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from numpy.lib.format import open_memmap
from PIL import Image
import torch
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _as_float32_numpy(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.ascontiguousarray(value, dtype=np.float32)


def _describe_transform(transformer):
    transforms = getattr(transformer, 'transforms', [transformer])
    description = []
    for transform in transforms:
        parameters = {}
        for key, value in vars(transform).items():
            if isinstance(value, (str, int, float, bool, type(None), list, tuple)):
                parameters[key] = value
        description.append({
            'name': type(transform).__name__,
            'parameters': parameters,
        })
    return description


def _training_pairs(data_path):
    images_dir = data_path / 'train' / 'images'
    masks_dir = data_path / 'train' / 'masks'
    image_names = sorted(path.name for path in images_dir.iterdir() if path.is_file())
    mask_names = sorted(path.name for path in masks_dir.iterdir() if path.is_file())

    if not image_names:
        raise ValueError(f'No training images found in {images_dir}.')
    if len(image_names) != len(mask_names):
        raise ValueError(
            f'Training image/mask count differs: {len(image_names)} images and '
            f'{len(mask_names)} masks.'
        )

    pairs = list(zip(image_names, mask_names))
    for image_name, mask_name in pairs:
        image_stem = Path(image_name).stem
        mask_stem = Path(mask_name).stem.removesuffix('_segmentation')
        if image_stem != mask_stem:
            raise ValueError(
                f'Image/mask ordering mismatch: {image_name} and {mask_name}.'
            )
    return [(images_dir / image_name, masks_dir / mask_name)
            for image_name, mask_name in pairs]


def generate_snapshot(config, output_path):
    """Apply config.train_transformer once per sample and atomically publish it."""
    data_path = Path(config.data_path)
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(
            f'{output_path} already exists. Reuse it for every compared model, '
            'or choose a new versioned output path.'
        )

    pairs = _training_pairs(data_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = Path(tempfile.mkdtemp(
        prefix=f'.{output_path.name}.tmp-', dir=output_path.parent
    ))

    images_array = None
    masks_array = None
    content_hash = hashlib.sha256()
    source_files = []

    try:
        for index, (image_path, mask_path) in enumerate(
                tqdm(pairs, desc='Generating fixed augmentation')):
            image = np.array(Image.open(image_path).convert('RGB'))
            mask = np.expand_dims(
                np.array(Image.open(mask_path).convert('L')), axis=2
            ) / 255
            image, mask = config.train_transformer((image, mask))
            image = _as_float32_numpy(image)
            mask = _as_float32_numpy(mask)

            if images_array is None:
                images_array = open_memmap(
                    temp_path / 'images.npy', mode='w+', dtype=np.float32,
                    shape=(len(pairs), *image.shape),
                )
                masks_array = open_memmap(
                    temp_path / 'masks.npy', mode='w+', dtype=np.float32,
                    shape=(len(pairs), *mask.shape),
                )
            elif image.shape != images_array.shape[1:] or mask.shape != masks_array.shape[1:]:
                raise ValueError(
                    'Every transformed sample must have the same shape; got '
                    f'image {image.shape} and mask {mask.shape} at {image_path.name}.'
                )

            images_array[index] = image
            masks_array[index] = mask
            content_hash.update(image.tobytes())
            content_hash.update(mask.tobytes())
            source_files.append({
                'image': image_path.name,
                'mask': mask_path.name,
            })

        images_array.flush()
        masks_array.flush()
        image_shape = list(images_array.shape)
        mask_shape = list(masks_array.shape)
        del images_array, masks_array

        manifest = {
            'format_version': 1,
            'dataset': config.datasets,
            'num_samples': len(pairs),
            'dtype': 'float32',
            'layout': 'NCHW',
            'image_shape': image_shape,
            'mask_shape': mask_shape,
            'content_sha256': content_hash.hexdigest(),
            'transforms': _describe_transform(config.train_transformer),
            'source_files': source_files,
        }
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
        description='Apply the configured training augmentation once and save it.'
    )
    parser.add_argument(
        '--output',
        help='Snapshot directory (defaults to config.fixed_train_data_path).',
    )
    return parser.parse_args()


def main():
    args = parse_args()
    from configs.config_setting import setting_config

    output = args.output or setting_config.fixed_train_data_path
    manifest = generate_snapshot(setting_config, output)
    print(f'Fixed augmentation saved to: {output}')
    print(f"Samples: {manifest['num_samples']}")
    print(f"Content SHA-256: {manifest['content_sha256']}")


if __name__ == '__main__':
    main()
