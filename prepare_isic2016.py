#!/usr/bin/env python3
"""Resize ISIC 2016 (ISBI 2016 Part 1) images and masks into a train/val/test layout.

ISIC 2016 ships only a training set (900 images) and a test set (379 images),
so a validation split is carved out of the official training set (9:1 by default,
i.e. 810 train / 90 val).  The split is
stratified by the benign/malignant label of ``Part3B_Training_GroundTruth.csv``
and is fixed by ``--seed``, so it is reproducible.  The official test set is not
touched.

Masks use nearest-neighbour interpolation and keep their original ``0``/``255``
encoding.  They are written as ``<id>_segmentation.png`` (lower case), which is
what ``datasets/dataset.py`` strips when it pairs images with masks.

Usage:
    python3 prepare_isic2016.py
    python3 prepare_isic2016.py --raw-dir "data/isic 2016_raw" --output-dir data/isic2016
    python3 prepare_isic2016.py --size 256 --val-ratio 0.1 --dry-run

Requires: Pillow (``python3 -m pip install Pillow``)
"""

from __future__ import annotations

import argparse
import csv
import random
import re
from pathlib import Path

from prepare_isic2018 import resize_image


TRAIN_IMAGES = "ISBI2016_ISIC_Part1_Training_Data"
TRAIN_MASKS = "ISBI2016_ISIC_Part1_Training_GroundTruth"
TRAIN_LABELS = "ISBI2016_ISIC_Part3B_Training_GroundTruth.csv"
TEST_IMAGES = "ISBI2016_ISIC_Part1_Test_Data"
TEST_MASKS = "ISBI2016_ISIC_Part1_Test_GroundTruth"

IMAGE_NAME = re.compile(r"^ISIC_\d+\.jpg$", re.IGNORECASE)
MASK_NAME = re.compile(r"^(ISIC_\d+)_segmentation\.png$", re.IGNORECASE)


def find_pairs(image_dir: Path, mask_dir: Path) -> dict[str, tuple[Path, Path]]:
    """Return ``{image id: (image path, mask path)}`` and check every image has a mask."""
    if not image_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(f"Missing input folder: {image_dir} or {mask_dir}")
    images = {
        path.stem: path
        for path in image_dir.rglob("*")
        if path.is_file() and IMAGE_NAME.fullmatch(path.name)
    }
    masks: dict[str, Path] = {}
    for path in mask_dir.rglob("*"):
        match = MASK_NAME.fullmatch(path.name) if path.is_file() else None
        if match:
            masks[match.group(1)] = path
    missing = sorted(images.keys() - masks.keys())
    if missing:
        raise ValueError(f"{len(missing)} images have no mask in {mask_dir} (e.g. {', '.join(missing[:5])})")
    extra = sorted(masks.keys() - images.keys())
    if extra:
        raise ValueError(f"{len(extra)} masks have no image in {image_dir} (e.g. {', '.join(extra[:5])})")
    return {key: (images[key], masks[key]) for key in sorted(images)}


def read_labels(csv_path: Path) -> dict[str, str]:
    """Return ``{image id: benign|malignant}`` from the Part 3B ground-truth CSV."""
    with csv_path.open(newline="") as handle:
        return {row[0].strip(): row[1].strip() for row in csv.reader(handle) if len(row) >= 2}


def stratified_val_ids(ids: list[str], labels: dict[str, str], val_size: int, seed: int) -> set[str]:
    """Pick ``val_size`` ids, keeping the benign/malignant ratio of ``ids``."""
    if not 0 <= val_size < len(ids):
        raise ValueError(f"val size must be in [0, {len(ids) - 1}], got {val_size}")
    unlabeled = [identifier for identifier in ids if identifier not in labels]
    if unlabeled:
        raise ValueError(f"{len(unlabeled)} training images have no label in the CSV (e.g. {unlabeled[:3]})")

    rng = random.Random(seed)
    groups: dict[str, list[str]] = {}
    for identifier in ids:
        groups.setdefault(labels[identifier], []).append(identifier)

    chosen: set[str] = set()
    remaining = val_size
    ordered = sorted(groups.items(), key=lambda item: len(item[1]))  # smallest class first
    for position, (_, members) in enumerate(ordered):
        members = sorted(members)
        rng.shuffle(members)
        if position == len(ordered) - 1:
            take = remaining
        else:
            take = round(val_size * len(members) / len(ids))
        chosen.update(members[:take])
        remaining -= take
    return chosen


def write_split(
    split: str,
    pairs: dict[str, tuple[Path, Path]],
    output_root: Path,
    size: tuple[int, int],
) -> None:
    image_output = output_root / split / "images"
    mask_output = output_root / split / "masks"
    image_output.mkdir(parents=True, exist_ok=True)
    mask_output.mkdir(parents=True, exist_ok=True)
    for identifier, (image_path, mask_path) in pairs.items():
        resize_image(image_path, image_output / f"{identifier}.jpg", size, is_mask=False)
        resize_image(mask_path, mask_output / f"{identifier}_segmentation.png", size, is_mask=True)
    print(f"{split}: wrote {len(pairs)} JPG images and {len(pairs)} PNG masks")


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=here / "data" / "isic 2016_raw",
                        help='Folder with the official ISBI2016 downloads (default: ./data/"isic 2016_raw")')
    parser.add_argument("--output-dir", type=Path, default=here / "data" / "isic2016",
                        help="Destination data directory (default: ./data/isic2016)")
    parser.add_argument("--size", type=int, nargs="+", metavar=("HEIGHT", "WIDTH"), default=(192, 256),
                        help="Output HEIGHT WIDTH (default: 192 256); one value keeps square output")
    parser.add_argument("--val-ratio", type=float, default=0.1,
                        help="Fraction of the official training set moved to val (default: 0.1, i.e. a 9:1 split)")
    parser.add_argument("--seed", type=int, default=42, help="Seed of the train/val split (default: 42)")
    parser.add_argument("--dry-run", action="store_true", help="Only print the split sizes; write nothing")
    args = parser.parse_args()
    if len(args.size) == 1:
        args.size *= 2
    elif len(args.size) != 2:
        parser.error("--size accepts one value (square) or HEIGHT WIDTH")
    if any(value <= 0 for value in args.size):
        parser.error("--size HEIGHT WIDTH must both be positive")
    size = tuple(args.size)

    official_train = find_pairs(args.raw_dir / TRAIN_IMAGES, args.raw_dir / TRAIN_MASKS)
    test = find_pairs(args.raw_dir / TEST_IMAGES, args.raw_dir / TEST_MASKS)
    labels = read_labels(args.raw_dir / TRAIN_LABELS)

    if not 0 <= args.val_ratio < 1:
        parser.error("--val-ratio must be in [0, 1)")
    ids = sorted(official_train)
    val_size = round(len(ids) * args.val_ratio)
    val_ids = stratified_val_ids(ids, labels, val_size, args.seed)
    val = {key: official_train[key] for key in ids if key in val_ids}
    train = {key: official_train[key] for key in ids if key not in val_ids}

    malignant = lambda keys: sum(labels[key] == "malignant" for key in keys)
    for name, split in (("train", train), ("val", val)):
        print(f"{name}: {len(split)} images, {malignant(split)} malignant")
    print(f"test: {len(test)} images (official test set)")
    if args.dry_run:
        return

    write_split("train", train, args.output_dir, size)
    write_split("val", val, args.output_dir, size)
    write_split("test", test, args.output_dir, size)
    print(f"Done: {len(train) + len(val) + len(test)} image/mask pairs in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
