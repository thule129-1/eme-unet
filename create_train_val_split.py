"""Create train/val/test datasets from the official ISIC train and test sets.

Only ``train`` and ``test`` in each source dataset are used.  The official
``val`` folder is deliberately ignored.  The official train pairs are shuffled
with a fixed seed and divided into 90% new train and 10% new validation; the
official test pairs are copied (or hard-linked) unchanged to the new test
split.  By default, it processes both ``data/isic2017`` and ``data/isic2018``
and writes their new layouts under ``data_new/``.

The source dataset is never modified.  Run without ``--apply`` first to check
the split, then add ``--apply`` to write it.
"""

import argparse
import json
import random
import shutil
from pathlib import Path


SPLITS = ("train", "test")


def sample_id(path: Path) -> str:
    """Return the ID shared by an image and its ISIC segmentation mask."""
    stem = path.stem
    suffix = "_segmentation"
    return stem[: -len(suffix)] if stem.endswith(suffix) else stem


def index_files(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing directory: {directory}")

    indexed = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        key = sample_id(path)
        if key in indexed:
            raise ValueError(f"Duplicate sample ID {key!r} in {directory}")
        indexed[key] = path
    return indexed


def collect_pairs(data_root: Path, split: str) -> dict[str, tuple[Path, Path]]:
    split_root = data_root / split
    images = index_files(split_root / "images")
    masks = index_files(split_root / "masks")
    image_ids, mask_ids = set(images), set(masks)
    if image_ids != mask_ids:
        missing_masks = sorted(image_ids - mask_ids)
        missing_images = sorted(mask_ids - image_ids)
        raise ValueError(
            f"Image/mask IDs differ in {split_root}. "
            f"Missing masks: {missing_masks[:3]}; missing images: {missing_images[:3]}"
        )
    if not images:
        raise ValueError(f"No image/mask pairs found in {split_root}")
    return {key: (images[key], masks[key]) for key in sorted(images)}


def split_train_ids(ids: list[str], seed: int, val_ratio: float) -> tuple[list[str], list[str]]:
    if not 0 < val_ratio < 1:
        raise ValueError("--val-ratio must be strictly between 0 and 1")
    if len(ids) < 2:
        raise ValueError("The official train split needs at least two pairs")

    shuffled_ids = sorted(ids)
    random.Random(seed).shuffle(shuffled_ids)
    # ``round`` gives the closest whole-number approximation of the requested
    # ratio while keeping the result reproducible for arbitrary dataset sizes.
    val_count = round(len(shuffled_ids) * val_ratio)
    val_count = min(max(val_count, 1), len(shuffled_ids) - 1)
    val_ids = sorted(shuffled_ids[:val_count])
    train_ids = sorted(shuffled_ids[val_count:])
    return train_ids, val_ids


def copy_or_link(source: Path, destination: Path, link: bool) -> None:
    if link:
        destination.hardlink_to(source)
    else:
        shutil.copy2(source, destination)


def write_split(
    output_root: Path,
    source_root: Path,
    train_pairs: dict[str, tuple[Path, Path]],
    test_pairs: dict[str, tuple[Path, Path]],
    assignments: dict[str, list[str]],
    seed: int,
    val_ratio: float,
    link: bool,
) -> None:
    if output_root.exists():
        raise FileExistsError(f"Output root already exists: {output_root}")

    source_pairs = {
        "train": train_pairs,
        "val": train_pairs,
        "test": test_pairs,
    }
    output_root.mkdir(parents=True)
    try:
        for split, ids in assignments.items():
            images_dir = output_root / split / "images"
            masks_dir = output_root / split / "masks"
            images_dir.mkdir(parents=True)
            masks_dir.mkdir(parents=True)
            for key in ids:
                image_source, mask_source = source_pairs[split][key]
                copy_or_link(image_source, images_dir / image_source.name, link)
                copy_or_link(mask_source, masks_dir / mask_source.name, link)

        manifest = {
            "seed": seed,
            "source_root": str(source_root.resolve()),
            "source_splits_used": ["train", "test"],
            "source_val_used": False,
            "new_val_ratio_from_official_train": val_ratio,
            "file_mode": "hardlink" if link else "copy",
            "split_counts": {split: len(ids) for split, ids in assignments.items()},
            "splits": assignments,
        }
        (output_root / "split_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    except Exception:
        shutil.rmtree(output_root)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-roots", type=Path, nargs="+",
        default=(Path("data/isic2017"), Path("data/isic2018")),
        help="Official dataset roots (default: data/isic2017 data/isic2018).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data_new"),
        help="Directory containing the new datasets (default: data_new).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--val-ratio", type=float, default=0.1,
        help="Fraction of official train used as new val (default: 0.1).",
    )
    parser.add_argument(
        "--link", action="store_true",
        help="Hard-link files instead of copying them (same filesystem only).",
    )
    parser.add_argument(
        "--apply", action="store_true",
        help="Create the output. Without it, show only a preview.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plans = []
    output_names = set()
    for data_root in args.data_roots:
        output_root = args.output_dir / data_root.name
        if data_root.name in output_names:
            raise ValueError(f"Duplicate output dataset name: {data_root.name}")
        output_names.add(data_root.name)
        if output_root.exists():
            raise FileExistsError(f"Output root already exists: {output_root}")

        official_train = collect_pairs(data_root, "train")
        official_test = collect_pairs(data_root, "test")
        train_ids, val_ids = split_train_ids(
            list(official_train), args.seed, args.val_ratio
        )
        plans.append((
            data_root,
            output_root,
            official_train,
            official_test,
            {"train": train_ids, "val": val_ids, "test": sorted(official_test)},
        ))

    for data_root, output_root, official_train, official_test, assignments in plans:
        print(f"\nDataset: {data_root}")
        print(f"Official train pairs: {len(official_train)}")
        print(f"Official test pairs (kept unchanged): {len(official_test)}")
        print("Official val pairs: ignored")
        print(f"Seed: {args.seed}; new val ratio: {args.val_ratio:.1%}")
        print(
            "New split counts: "
            f"train={len(assignments['train'])}, val={len(assignments['val'])}, "
            f"test={len(assignments['test'])}"
        )
        print(f"First new val IDs: {', '.join(assignments['val'][:10])}")
        print(f"Output: {output_root}")

    if not args.apply:
        print("\nPreview only. Add --apply to create the new datasets.")
        return

    for data_root, output_root, official_train, official_test, assignments in plans:
        write_split(
            output_root,
            data_root,
            official_train,
            official_test,
            assignments,
            args.seed,
            args.val_ratio,
            args.link,
        )
        print(f"Created: {output_root}")


if __name__ == "__main__":
    main()
