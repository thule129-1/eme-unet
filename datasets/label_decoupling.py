"""Utilities for distance-transform label decoupling."""

from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt


SUPPORTED_MASK_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
SOFT_LABEL_MAX = np.iinfo(np.uint16).max


def decouple_mask(mask: np.ndarray, threshold: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """Split a binary mask into complementary soft region and boundary maps.

    The implementation follows Eq. (1)-(2) of the Label Decoupling Framework:
    the foreground Euclidean distance map is normalized per image and the
    detail/boundary target is the residual between the mask and region target.
    """

    mask_array = np.asarray(mask)
    if mask_array.ndim == 3:
        mask_array = mask_array[..., 0]
    if mask_array.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got shape {mask_array.shape}")

    if np.issubdtype(mask_array.dtype, np.integer):
        dtype_max = np.iinfo(mask_array.dtype).max
        normalized_mask = mask_array.astype(np.float32) / float(dtype_max)
    else:
        normalized_mask = mask_array.astype(np.float32)
        if normalized_mask.size and normalized_mask.max() > 1.0:
            normalized_mask = normalized_mask / 255.0

    binary_mask = (normalized_mask > threshold).astype(np.float32)
    if not binary_mask.any():
        empty = np.zeros_like(binary_mask, dtype=np.float32)
        return empty, empty.copy()

    # A fully foreground image has no in-image background. Padding supplies the
    # nearest exterior background while leaving normal masks unchanged.
    if binary_mask.all():
        padded = np.pad(binary_mask, 1, mode="constant", constant_values=0)
        distance = distance_transform_edt(padded)[1:-1, 1:-1]
    else:
        distance = distance_transform_edt(binary_mask)

    maximum = float(distance.max())
    if maximum > 0:
        distance = distance / maximum

    soft_region = binary_mask * distance.astype(np.float32)
    soft_boundary = binary_mask - soft_region
    return soft_region.astype(np.float32), soft_boundary.astype(np.float32)


def save_soft_label(label: np.ndarray, path: Path) -> None:
    """Save a [0, 1] soft label as a lossless 16-bit PNG."""

    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = np.rint(np.clip(label, 0.0, 1.0) * SOFT_LABEL_MAX).astype(np.uint16)
    Image.fromarray(encoded).save(path)


def load_soft_label(path: Path) -> np.ndarray:
    """Load a precomputed 16-bit soft label into float32 [0, 1]."""

    encoded = np.asarray(Image.open(path))
    if not np.issubdtype(encoded.dtype, np.integer):
        raise ValueError(f"Soft label must use an integer PNG format: {path}")
    return encoded.astype(np.float32) / float(SOFT_LABEL_MAX)


def _mask_files(mask_dir: Path) -> Iterable[Path]:
    return sorted(
        path
        for path in mask_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_MASK_SUFFIXES
    )


def precompute_split(
    data_path: Path,
    split: str,
    threshold: float = 0.5,
    overwrite: bool = False,
) -> Tuple[int, int]:
    """Generate region and boundary PNGs for one dataset split.

    Returns the numbers of generated and skipped samples.
    """

    split_dir = data_path / split
    mask_dir = split_dir / "masks"
    if not mask_dir.is_dir():
        raise FileNotFoundError(f"Mask directory does not exist: {mask_dir}")

    masks = list(_mask_files(mask_dir))
    if not masks:
        raise FileNotFoundError(f"No supported mask files found in: {mask_dir}")

    region_dir = split_dir / "soft_regions"
    boundary_dir = split_dir / "soft_boundaries"
    region_dir.mkdir(parents=True, exist_ok=True)
    boundary_dir.mkdir(parents=True, exist_ok=True)

    generated = 0
    skipped = 0
    for mask_path in masks:
        output_name = f"{mask_path.stem}.png"
        region_path = region_dir / output_name
        boundary_path = boundary_dir / output_name
        if not overwrite and region_path.exists() and boundary_path.exists():
            skipped += 1
            continue

        mask = np.asarray(Image.open(mask_path).convert("L"))
        soft_region, soft_boundary = decouple_mask(mask, threshold=threshold)
        save_soft_label(soft_region, region_path)
        save_soft_label(soft_boundary, boundary_path)
        generated += 1

    return generated, skipped
