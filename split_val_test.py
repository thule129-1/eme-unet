"""Deterministically split an existing validation set into val and test sets."""

import argparse
import json
import random
import shutil
from pathlib import Path


def sample_id(path):
    value = path.stem
    if value.endswith('_segmentation'):
        value = value[:-len('_segmentation')]
    return value


def indexed_files(directory):
    files = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        key = sample_id(path)
        if key in files:
            raise ValueError(f"Duplicate sample ID '{key}' in {directory}")
        files[key] = path
    return files


def collect_pairs(data_root):
    val_dir = data_root / 'val'
    images_dir = val_dir / 'images'
    masks_dir = val_dir / 'masks'
    if not images_dir.is_dir() or not masks_dir.is_dir():
        raise FileNotFoundError(
            f'Expected validation images and masks under {val_dir}'
        )

    images = indexed_files(images_dir)
    masks = indexed_files(masks_dir)
    if set(images) != set(masks):
        missing_masks = sorted(set(images) - set(masks))
        missing_images = sorted(set(masks) - set(images))
        raise ValueError(
            'Validation image/mask IDs do not match. '
            f'Missing masks: {missing_masks[:3]}; '
            f'missing images: {missing_images[:3]}'
        )
    if not images:
        raise ValueError('Validation split is empty')
    return {
        key: (images[key], masks[key])
        for key in sorted(images)
    }


def ensure_empty_test_split(data_root):
    test_dir = data_root / 'test'
    test_images = test_dir / 'images'
    test_masks = test_dir / 'masks'
    existing = []
    for directory in (test_images, test_masks):
        if directory.is_dir():
            existing.extend(path for path in directory.iterdir() if path.is_file())
    if existing:
        raise FileExistsError(
            f'{test_dir} already contains files; refusing to mix two test splits'
        )
    return test_images, test_masks


def choose_test_ids(all_ids, test_count, seed):
    if not 0 < test_count < len(all_ids):
        raise ValueError(
            f'--test-count must be between 1 and {len(all_ids) - 1}'
        )
    shuffled = list(sorted(all_ids))
    random.Random(seed).shuffle(shuffled)
    return set(shuffled[:test_count])


def apply_split(data_root, pairs, test_ids, seed):
    val_ids = sorted(set(pairs) - test_ids)
    manifest = {
        'seed': seed,
        'original_validation_count': len(pairs),
        'validation_count': len(val_ids),
        'test_count': len(test_ids),
        'validation_ids': val_ids,
        'test_ids': sorted(test_ids),
    }
    manifest_path = data_root / f'val_test_split_seed{seed}.json'
    if manifest_path.exists():
        raise FileExistsError(
            f'{manifest_path} already exists; refusing to overwrite split metadata'
        )

    test_images, test_masks = ensure_empty_test_split(data_root)
    test_images.mkdir(parents=True, exist_ok=True)
    test_masks.mkdir(parents=True, exist_ok=True)

    moved = []
    try:
        for key in sorted(test_ids):
            image_source, mask_source = pairs[key]
            image_target = test_images / image_source.name
            mask_target = test_masks / mask_source.name
            shutil.move(str(image_source), image_target)
            moved.append((image_source, image_target))
            shutil.move(str(mask_source), mask_target)
            moved.append((mask_source, mask_target))
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + '\n', encoding='utf-8'
        )
    except Exception:
        manifest_path.unlink(missing_ok=True)
        for source, target in reversed(moved):
            if target.exists():
                shutil.move(str(target), source)
        raise
    return manifest_path


def parse_args():
    parser = argparse.ArgumentParser(
        description='Move a deterministic subset of val/ into a new test/ split.'
    )
    parser.add_argument('--data-root', default='data/isic2017', type=Path)
    parser.add_argument('--test-count', default=325, type=int)
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument(
        '--apply',
        action='store_true',
        help='Actually move files. Without this flag, only preview the split.',
    )
    return parser.parse_args()


def main():
    args = parse_args()
    pairs = collect_pairs(args.data_root)
    test_ids = choose_test_ids(pairs, args.test_count, args.seed)
    validation_count = len(pairs) - len(test_ids)

    print(f'Original validation pairs: {len(pairs)}')
    print(f'Validation pairs after split: {validation_count}')
    print(f'Test pairs after split: {len(test_ids)}')
    print(f'Seed: {args.seed}')
    print(f'First test IDs: {", ".join(sorted(test_ids)[:10])}')

    if not args.apply:
        print('Preview only: no files were moved. Add --apply to create the split.')
        return

    manifest_path = apply_split(args.data_root, pairs, test_ids, args.seed)
    print(f'Split created successfully. Manifest: {manifest_path}')


if __name__ == '__main__':
    main()
