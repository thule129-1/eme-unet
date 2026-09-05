#!/usr/bin/env python3
"""Precompute soft region/boundary labels for EGE/LB-UNet datasets."""

import argparse
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.label_decoupling import precompute_split


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate distance-transform soft labels from binary masks."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        required=True,
        help="Dataset root containing <split>/masks directories.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=("train", "val"),
        help="Dataset splits to process (default: train val).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Threshold used to binarize source masks (default: 0.5).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate labels that already exist.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("--threshold must be in [0, 1]")

    data_path = args.data_path.expanduser().resolve()
    total_generated = 0
    total_skipped = 0
    for split in args.splits:
        generated, skipped = precompute_split(
            data_path,
            split,
            threshold=args.threshold,
            overwrite=args.overwrite,
        )
        total_generated += generated
        total_skipped += skipped
        print(f"{split}: generated={generated}, skipped={skipped}")

    print(f"done: generated={total_generated}, skipped={total_skipped}")


if __name__ == "__main__":
    main()

