#!/usr/bin/env python3
"""Resize ISIC 2018 images and masks into a train/val/test layout.

Images and masks are resized directly to the requested ``(height, width)``.
Masks use nearest-neighbour interpolation and retain their original ``0``/``255``
encoding, so the training pipeline can normalize them later.

Usage:
    python3 prepare_isic2018.py
    python3 prepare_isic2018.py --output-dir /path/to/data --size 192 256

Requires: Pillow (``python3 -m pip install Pillow``)
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from PIL import Image


SPLITS = {
    "train": (
        "ISIC2018_Task1-2_Training_Input",
        "ISIC2018_Task1_Training_GroundTruth",
    ),
    "val": (
        "ISIC2018_Task1-2_Validation_Input",
        "ISIC2018_Task1_Validation_GroundTruth",
    ),
    "test": (
        "ISIC2018_Task1-2_Test_Input",
        "ISIC2018_Task1_Test_GroundTruth",
    ),
}

IMAGE_NAME = re.compile(r"^ISIC_\d+\.jpg$", re.IGNORECASE)
MASK_NAME = re.compile(r"^(ISIC_\d+)_segmentation\.png$", re.IGNORECASE)


def resize_image(
    source: Path,
    destination: Path,
    size: tuple[int, int],
    *,
    is_mask: bool,
) -> None:
    """Resize ``source`` directly to ``(height, width)``."""
    with Image.open(source) as image:
        target_height, target_width = size
        target_size = (target_width, target_height)
        # Matches: image.resize((size[1], size[0])) for images and
        # image.resize((size[1], size[0]), Image.NEAREST) for masks.
        if is_mask:
            resized = image.resize(target_size, resample=Image.Resampling.NEAREST)
        else:
            resized = image.resize(target_size)

        # JPEG cannot store alpha/palette images, though ISIC source photos are RGB.
        if destination.suffix.lower() in {".jpg", ".jpeg"} and resized.mode not in {"RGB", "L"}:
            resized = resized.convert("RGB")
        resized.save(destination)


def find_pairs(image_dir: Path, mask_dir: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    """Return official ISIC sources keyed by image ID.

    The exact filename filter ignores notebook checkpoint images distributed in
    hidden subdirectories of some validation downloads.
    """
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
    return images, masks


def prepare_split(
    dataset_root: Path,
    output_root: Path,
    split: str,
    image_dir_name: str,
    mask_dir_name: str,
    size: tuple[int, int],
) -> int:
    image_source = dataset_root / image_dir_name
    mask_source = dataset_root / mask_dir_name
    if not image_source.is_dir() or not mask_source.is_dir():
        raise FileNotFoundError(
            f"Missing input folder for '{split}': {image_source} or {mask_source}"
        )

    images, masks = find_pairs(image_source, mask_source)
    missing_masks = sorted(images.keys() - masks.keys())
    if missing_masks:
        preview = ", ".join(missing_masks[:5])
        raise ValueError(f"{split}: {len(missing_masks)} JPG files have no mask (e.g. {preview})")

    pair_ids = sorted(images.keys() & masks.keys())
    image_output = output_root / split / "images"
    mask_output = output_root / split / "masks"
    image_output.mkdir(parents=True, exist_ok=True)
    mask_output.mkdir(parents=True, exist_ok=True)

    for identifier in pair_ids:
        resize_image(
            images[identifier],
            image_output / f"{identifier}.jpg",
            size,
            is_mask=False,
        )
        resize_image(
            masks[identifier],
            mask_output / f"{identifier}_segmentation.png",
            size,
            is_mask=True,
        )

    print(f"{split}: wrote {len(images)} JPG images and {len(images)} PNG masks")
    return len(images)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
        help="Destination data directory (default: ./data)",
    )
    parser.add_argument(
        "--size",
        type=int,
        nargs="+",
        metavar=("HEIGHT", "WIDTH"),
        default=(192, 256),
        help="Output HEIGHT WIDTH (default: 192 256); one value keeps legacy square output",
    )
    args = parser.parse_args()
    if len(args.size) == 1:
        args.size *= 2
    elif len(args.size) != 2:
        parser.error("--size accepts one value (square) or HEIGHT WIDTH")
    if any(value <= 0 for value in args.size):
        parser.error("--size HEIGHT WIDTH must both be positive")

    dataset_root = Path(__file__).resolve().parent
    total = 0
    for split, (images, masks) in SPLITS.items():
        total += prepare_split(
            dataset_root,
            args.output_dir,
            split,
            images,
            masks,
            tuple(args.size),
        )
    print(f"Done: {total} image/mask pairs in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
