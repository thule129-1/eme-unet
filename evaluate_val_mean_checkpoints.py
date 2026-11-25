"""Re-evaluate trained runs using a validation-based checkpoint selection.

For every requested run directory, this script selects a retained candidate by
either highest ``val_mean_per_image_dsc`` or lowest ``val_loss``. It then runs
test inference once and writes a new per-image CSV; the original
``test_per_image_metrics.csv`` is never overwritten.
"""

import argparse
import ast
import csv
import json
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from configs.config_setting import setting_config
from datasets.dataset import NPY_datasets
from engine import test_one_epoch
from models.emeunet import EMEUNet
from utils import GT_BceDiceLoss, myNormalize, myResize, myToTensor


DEFAULT_FILENAMES = {
    "val-mean-dsc": (
        "test_per_image_metrics_val_mean_dsc.csv",
        "selected_checkpoint_val_mean_dsc.json",
    ),
    "val-loss": (
        "test_per_image_metrics_val_loss.csv",
        "selected_checkpoint_val_loss.json",
    ),
}


def parse_run_configuration(run_dir: Path) -> tuple[dict, str, int, int, float]:
    """Read the model and evaluation settings recorded when a run began."""
    log_path = run_dir / "log" / "train.info.log"
    if not log_path.is_file():
        raise FileNotFoundError(f"Missing run log: {log_path}")

    model_config = None
    dataset = None
    input_height = None
    input_width = None
    threshold = None
    prefixes = {
        "model_config": " - model_config: ",
        "datasets": " - datasets: ",
        "input_size_h": " - input_size_h: ",
        "input_size_w": " - input_size_w: ",
        "threshold": " - threshold: ",
    }

    for line in log_path.read_text(encoding="utf-8").splitlines():
        if prefixes["model_config"] in line and model_config is None:
            model_config = ast.literal_eval(line.split(prefixes["model_config"], 1)[1])
            # Config logging appends a comma after the dictionary.  Python
            # parses ``{...},`` as a one-item tuple, so normalize it back to
            # the model-configuration dictionary expected by EMEUNet.
            if (
                isinstance(model_config, tuple)
                and len(model_config) == 1
                and isinstance(model_config[0], dict)
            ):
                model_config = model_config[0]
        elif prefixes["datasets"] in line and dataset is None:
            dataset = line.split(prefixes["datasets"], 1)[1].rstrip(",")
        elif prefixes["input_size_h"] in line and input_height is None:
            input_height = int(line.split(prefixes["input_size_h"], 1)[1].rstrip(","))
        elif prefixes["input_size_w"] in line and input_width is None:
            input_width = int(line.split(prefixes["input_size_w"], 1)[1].rstrip(","))
        elif prefixes["threshold"] in line and threshold is None:
            threshold = float(line.split(prefixes["threshold"], 1)[1].rstrip(","))

    missing = [
        name
        for name, value in {
            "model_config": model_config,
            "datasets": dataset,
            "input_size_h": input_height,
            "input_size_w": input_width,
            "threshold": threshold,
        }.items()
        if value is None
    ]
    if missing:
        raise ValueError(f"Could not read {', '.join(missing)} from {log_path}")
    if dataset not in {"isic16", "isic17", "isic18"}:
        raise ValueError(f"Unsupported dataset in {log_path}: {dataset}")

    return model_config, dataset, input_height, input_width, threshold


def select_candidate(run_dir: Path, selection: str) -> dict:
    """Select the best retained candidate under the requested policy."""
    candidates_path = run_dir / "candidate_validation_metrics.csv"
    if not candidates_path.is_file():
        raise FileNotFoundError(f"Missing candidate metrics: {candidates_path}")

    with candidates_path.open(newline="", encoding="utf-8") as file:
        candidates = list(csv.DictReader(file))
    if not candidates:
        raise ValueError(f"No candidates recorded in {candidates_path}")

    required_fields = {
        "epoch",
        "val_loss",
        "val_mean_per_image_dsc",
        "checkpoint_path",
    }
    missing = required_fields - set(candidates[0])
    if missing:
        raise ValueError(f"Missing columns in {candidates_path}: {sorted(missing)}")

    if selection == "val-mean-dsc":
        selected = max(
            candidates,
            key=lambda row: (
                float(row["val_mean_per_image_dsc"]),
                -float(row["val_loss"]),
                -int(row["epoch"]),
            ),
        )
    elif selection == "val-loss":
        selected = min(
            candidates,
            key=lambda row: (float(row["val_loss"]), int(row["epoch"])),
        )
    else:
        raise ValueError(f"Unsupported selection policy: {selection}")
    checkpoint_path = Path(selected["checkpoint_path"])
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Selected checkpoint no longer exists: {checkpoint_path}"
        )
    selected["checkpoint_path"] = str(checkpoint_path)
    return selected


def build_config(dataset: str, input_height: int, input_width: int,
                 threshold: float, model_config: dict, run_dir: Path):
    """Reconstruct only the configuration required for deterministic test inference."""
    config = setting_config()
    config.datasets = dataset
    config.data_path = {
        "isic16": "./data/isic2016/",
        "isic17": "./data/isic2017/",
        "isic18": "./data/isic2018/",
    }[dataset]
    config.input_size_h = input_height
    config.input_size_w = input_width
    config.threshold = threshold
    config.model_config = dict(model_config)
    config.work_dir = str(run_dir) + "/"
    config.criterion = GT_BceDiceLoss(wb=1, wd=1)
    config.test_transformer = transforms.Compose([
        myNormalize(dataset, train=False),
        myToTensor(),
        myResize(input_height, input_width),
    ])
    return config


def make_logger() -> logging.Logger:
    logger = logging.getLogger("evaluate_val_mean_checkpoints")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    return logger


def evaluate_run(run_dir: Path, output_filename: str,
                 metadata_filename: str, dry_run: bool, selection: str) -> None:
    selected = select_candidate(run_dir, selection)
    model_config, dataset, input_height, input_width, threshold = (
        parse_run_configuration(run_dir)
    )
    output_path = run_dir / output_filename
    metadata_path = run_dir / metadata_filename

    print(
        f"{run_dir}: epoch {selected['epoch']}, "
        f"val_loss={float(selected['val_loss']):.6f}, "
        f"val_mean_per_image_dsc="
        f"{float(selected['val_mean_per_image_dsc']):.6f}"
    )
    if dry_run:
        return

    config = build_config(
        dataset, input_height, input_width, threshold, model_config, run_dir
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_test = NPY_datasets(
        config.data_path, config, split=config.test_split, return_id=True
    )
    test_loader = DataLoader(
        dataset_test,
        batch_size=1,
        shuffle=False,
        pin_memory=device.type == "cuda",
        num_workers=config.num_workers,
        drop_last=False,
    )
    model = EMEUNet(**config.model_config).to(device)
    state_dict = torch.load(
        selected["checkpoint_path"], map_location="cpu", weights_only=True
    )
    model.load_state_dict(state_dict)

    logger = make_logger()
    test_one_epoch(
        test_loader,
        model,
        config.criterion,
        logger,
        config,
        metrics_path=str(output_path),
        save_outputs=False,
        model_name=(
            f"epoch {selected['epoch']} selected by {selection}"
        ),
    )
    metadata = {
        "selection_policy": (
            "max val_mean_per_image_dsc among retained candidates; ties: "
            "lower val_loss, then earlier epoch"
            if selection == "val-mean-dsc"
            else "min val_loss among retained candidates; ties: earlier epoch"
        ),
        "device": str(device),
        "dataset": dataset,
        "threshold": threshold,
        "selected_candidate": selected,
        "metrics_path": str(output_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {output_path}")
    print(f"Saved: {metadata_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Re-evaluate retained candidate checkpoints using val mean Dice."
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        required=True,
        help="Directory containing run subdirectories, e.g. results_17_off.",
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        help="Optional run directory names. Defaults to every run with candidate metrics.",
    )
    parser.add_argument(
        "--output-filename",
        default=None,
        help="New per-image metrics filename (default depends on --selection).",
    )
    parser.add_argument(
        "--metadata-filename",
        default=None,
        help="Selection metadata filename (default depends on --selection).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print selected checkpoints without loading models or writing files.",
    )
    parser.add_argument(
        "--selection",
        choices=DEFAULT_FILENAMES,
        default="val-mean-dsc",
        help="Checkpoint selection criterion (default: val-mean-dsc).",
    )
    args = parser.parse_args()
    default_output, default_metadata = DEFAULT_FILENAMES[args.selection]
    output_filename = args.output_filename or default_output
    metadata_filename = args.metadata_filename or default_metadata

    if args.runs:
        run_dirs = [args.runs_root / name for name in args.runs]
    else:
        run_dirs = sorted(
            path.parent for path in args.runs_root.glob("*/candidate_validation_metrics.csv")
        )
    if not run_dirs:
        raise FileNotFoundError(
            f"No candidate_validation_metrics.csv found under {args.runs_root}"
        )

    for run_dir in run_dirs:
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Missing run directory: {run_dir}")
        evaluate_run(
            run_dir,
            output_filename,
            metadata_filename,
            args.dry_run,
            args.selection,
        )


if __name__ == "__main__":
    main()
