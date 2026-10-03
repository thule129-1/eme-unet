"""Create a reproducible ISIC2017 or ISIC2018 split stratified by lesion area.

The source root must contain the original ``train`` and ``val`` directories,
each with matching ``images/`` and ``masks/`` folders.  Both are pooled before
being re-split, so the original folders are never modified.

``--data-root`` and ``--seed`` are required to make the dataset and random
split explicit in every command.  By default this script is a dry run.  Pass
``--apply`` to write a new dataset root and its JSON manifest.  Files are
copied by default; ``--link`` can be used on the same filesystem to save disk
space.
"""

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


DEFAULT_BINS = (0.0, 0.05, 0.10, 0.20, 0.40, 1.0)
SOURCE_SPLITS = ("train", "val")
SPLITS = ("train", "val", "test")
RATIOS = {"train": 0.70, "val": 0.10, "test": 0.20}


def sample_id(path):
    """Return the shared image/mask id, supporting ISIC ``_segmentation`` masks."""
    value = path.stem
    suffix = "_segmentation"
    return value[: -len(suffix)] if value.endswith(suffix) else value


def index_files(directory):
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing directory: {directory}")
    result = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        key = sample_id(path)
        if key in result:
            raise ValueError(f"Duplicate sample ID {key!r} in {directory}")
        result[key] = path
    return result


def collect_pairs(data_root, source_splits):
    pairs = {}
    for source_split in source_splits:
        split_dir = data_root / source_split
        images = index_files(split_dir / "images")
        masks = index_files(split_dir / "masks")
        if set(images) != set(masks):
            raise ValueError(f"Image/mask IDs differ in {split_dir}")
        for key in images:
            # This local dataset numbers each source folder from zero, so an
            # original filename is not globally unique.  Prefix it for both
            # exported image and mask filenames.
            output_id = f"{source_split}_{key}"
            if output_id in pairs:
                raise ValueError(f"Duplicate sample ID across source splits: {output_id!r}")
            pairs[output_id] = (images[key], masks[key])
    if not pairs:
        raise ValueError("No image/mask pairs found")
    return pairs


def lesion_ratio(mask_path):
    with Image.open(mask_path) as image:
        # ISIC masks may be L, P, RGB, or RGBA.  A foreground pixel has any
        # non-zero channel, which is equivalent to the conventional binary mask.
        values = np.asarray(image)
    foreground = np.any(values != 0, axis=-1) if values.ndim == 3 else values != 0
    return float(foreground.mean())


def bin_label(ratio, edges):
    for low, high in zip(edges, edges[1:]):
        if low <= ratio < high or high == edges[-1] and ratio <= high:
            return f"{low * 100:g}-{high * 100:g}%"
    raise ValueError(f"Ratio outside [0, 1]: {ratio}")


def apportion(total, weights):
    """Allocate ``total`` using largest remainder, deterministically."""
    weight_sum = sum(weights.values())
    if total < 0 or weight_sum <= 0:
        raise ValueError("Allocation total and weights must be positive")
    raw = {name: total * weight / weight_sum for name, weight in weights.items()}
    result = {name: int(value) for name, value in raw.items()}
    remaining = total - sum(result.values())
    for name in sorted(weights, key=lambda item: (-(raw[item] - result[item]), item))[:remaining]:
        result[name] += 1
    return result


def make_assignments(pairs, edges, seed):
    grouped = defaultdict(list)
    ratios = {}
    for key, (_, mask_path) in pairs.items():
        ratio = lesion_ratio(mask_path)
        ratios[key] = ratio
        grouped[bin_label(ratio, edges)].append(key)

    rng = random.Random(seed)
    assignments = {split: [] for split in SPLITS}
    labels = sorted(grouped, key=lambda name: float(name.split("-")[0]))
    sizes = {label: len(grouped[label]) for label in labels}
    target_totals = apportion(len(pairs), RATIOS)

    # Allocate train first and validation from the remaining capacity.  This
    # makes the final global totals exact while keeping every bin proportional.
    train_counts = apportion(target_totals["train"], sizes)
    remaining = {label: sizes[label] - train_counts[label] for label in labels}
    val_counts = apportion(target_totals["val"], remaining)
    test_counts = {
        label: sizes[label] - train_counts[label] - val_counts[label]
        for label in labels
    }
    if sum(test_counts.values()) != target_totals["test"] or min(test_counts.values()) < 0:
        raise RuntimeError("Could not satisfy requested split sizes")

    bin_counts = {}
    for label in labels:
        ids = sorted(grouped[label])
        rng.shuffle(ids)
        counts = {
            "train": train_counts[label],
            "val": val_counts[label],
            "test": test_counts[label],
        }
        bin_counts[label] = counts
        offset = 0
        for split in SPLITS:
            assignments[split].extend(ids[offset: offset + counts[split]])
            offset += counts[split]
    return assignments, ratios, bin_counts


def write_split(output_root, source_root, source_splits, pairs, assignments, ratios, bin_counts, seed, edges, link):
    if output_root.exists():
        raise FileExistsError(f"Output root already exists: {output_root}")
    output_root.mkdir(parents=True)
    try:
        for split, ids in assignments.items():
            image_dir = output_root / split / "images"
            mask_dir = output_root / split / "masks"
            image_dir.mkdir(parents=True)
            mask_dir.mkdir(parents=True)
            for key in sorted(ids):
                image_source, mask_source = pairs[key]
                # Use the same generated stem for image and mask.  The dataset
                # loader matches those stems, including when source masks had
                # an ISIC-style ``_segmentation`` suffix.
                for source, destination in (
                    (image_source, image_dir / f"{key}{image_source.suffix}"),
                    (mask_source, mask_dir / f"{key}{mask_source.suffix}"),
                ):
                    if link:
                        destination.hardlink_to(source)
                    else:
                        shutil.copy2(source, destination)

        manifest = {
            "seed": seed,
            "source_root": str(source_root.resolve()),
            "source_splits": list(source_splits),
            "ratios": RATIOS,
            "area_bin_edges_percent": [edge * 100 for edge in edges],
            "area_bin_counts": bin_counts,
            "split_counts": {split: len(ids) for split, ids in assignments.items()},
            "splits": {
                split: [{"id": key, "lesion_area_ratio": ratios[key]} for key in sorted(ids)]
                for split, ids in assignments.items()
            },
        }
        (output_root / "stratified_split_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    except Exception:
        shutil.rmtree(output_root)
        raise


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path, required=True,
        help="Dataset root containing the source train/ and val/ folders.",
    )
    parser.add_argument(
        "--output-root", type=Path,
        help="New dataset directory. Default: <data-root>_stratified_seed<seed>.",
    )
    parser.add_argument("--seed", type=int, required=True, help="Random seed used for within-bin shuffling.")
    parser.add_argument(
        "--bins", type=float, nargs="+", default=DEFAULT_BINS,
        help="Increasing area-ratio edges; default: 0 .05 .10 .20 .40 1",
    )
    parser.add_argument("--link", action="store_true", help="Hard-link files instead of copying them.")
    parser.add_argument("--apply", action="store_true", help="Create output-root; otherwise only preview.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.output_root is None:
        args.output_root = args.data_root.with_name(
            f"{args.data_root.name}_stratified_seed{args.seed}"
        )
    if len(args.bins) < 2 or args.bins[0] != 0 or args.bins[-1] != 1 or any(
        right <= left for left, right in zip(args.bins, args.bins[1:])
    ):
        raise ValueError("--bins must be strictly increasing and start at 0 and end at 1")
    if args.output_root.exists():
        raise FileExistsError(f"Output root already exists: {args.output_root}")

    pairs = collect_pairs(args.data_root, SOURCE_SPLITS)
    assignments, ratios, bin_counts = make_assignments(pairs, args.bins, args.seed)
    print(f"Pooled pairs: {len(pairs)}")
    print(f"Seed: {args.seed}; ratios: train=70%, val=10%, test=20%")
    print("\nBin                 train    val   test  total")
    for label, counts in bin_counts.items():
        print(f"{label: <18}{counts['train']:>6}{counts['val']:>7}{counts['test']:>7}{sum(counts.values()):>7}")
    print("Total              " + "".join(f"{len(assignments[split]):>7}" for split in SPLITS))

    if not args.apply:
        print("\nPreview only. Add --apply to create the new split.")
        return
    write_split(
        args.output_root, args.data_root, SOURCE_SPLITS, pairs, assignments,
        ratios, bin_counts, args.seed, args.bins, args.link,
    )
    print(f"\nCreated: {args.output_root}")


if __name__ == "__main__":
    main()
