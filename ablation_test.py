"""Inference-only branch ablation for a trained EGE-UNet checkpoint.

Example:
    python ablation_test.py \
        --checkpoint results/<run>/checkpoints/best.pth \
        --data-path ./data/isic2017/

By default the script evaluates the baseline and all 6 GHPA blocks x 4
branches. It never calls backward(), optimizer.step(), or writes a checkpoint.
"""

import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs.config_setting import setting_config
from datasets.dataset import NPY_datasets
from models.egeunet import EGEUNet


BRANCHES = {
    "x1": 0,
    "x2": 1,
    "x3": 2,
    "x4": 3,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run EGE-UNet inference ablation.")
    parser.add_argument("--checkpoint", required=True, help="Path to best.pth or latest.pth")
    parser.add_argument(
        "--data-path",
        default=None,
        help="Validation dataset root; defaults to config.data_path.",
    )
    parser.add_argument(
        "--block",
        choices=("all", *EGEUNet.ghpa_block_names),
        default="all",
        help="GHPA block to test (default: all).",
    )
    parser.add_argument(
        "--branch",
        choices=("all", *BRANCHES),
        default="all",
        help="Branch to zero (default: all).",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument(
        "--stage-specific-gates",
        action="store_true",
        help="Force the gated architecture; normally inferred from the checkpoint.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device, e.g. cuda, cuda:0, or cpu.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="CSV destination (default: inference_ablation.csv beside checkpoint).",
    )
    return parser.parse_args()


def checkpoint_state_dict(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    # best.pth contains a state dict; latest.pth contains the complete trainer state.
    return checkpoint.get("model_state_dict", checkpoint)


@torch.inference_mode()
def evaluate(model, loader, device, threshold):
    """Return binary segmentation metrics over every pixel in ``loader``."""
    model.eval()
    true_positive = false_positive = false_negative = true_negative = 0

    for image, mask in tqdm(loader, leave=False):
        image = image.to(device, non_blocking=True).float()
        mask = mask.to(device, non_blocking=True).float()
        output = model(image)
        # With gt_ds=True, EGE-UNet returns (deep_supervision_outputs, final).
        if isinstance(output, tuple):
            output = output[-1]

        prediction = output >= threshold
        target = mask >= 0.5
        true_positive += torch.logical_and(prediction, target).sum().item()
        false_positive += torch.logical_and(prediction, ~target).sum().item()
        false_negative += torch.logical_and(~prediction, target).sum().item()
        true_negative += torch.logical_and(~prediction, ~target).sum().item()

    eps = 1e-12
    dice = 2 * true_positive / (2 * true_positive + false_positive + false_negative + eps)
    miou = true_positive / (true_positive + false_positive + false_negative + eps)
    accuracy = (true_positive + true_negative) / (
        true_positive + true_negative + false_positive + false_negative + eps
    )
    sensitivity = true_positive / (true_positive + false_negative + eps)
    specificity = true_negative / (true_negative + false_positive + eps)
    return {
        "dice": dice,
        "miou": miou,
        "accuracy": accuracy,
        "sensitivity": sensitivity,
        "specificity": specificity,
    }


def selected_targets(args):
    blocks = EGEUNet.ghpa_block_names if args.block == "all" else (args.block,)
    branches = tuple(BRANCHES) if args.branch == "all" else (args.branch,)
    return [(block, branch) for block in blocks for branch in branches]


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available. Use --device cpu.")

    config = setting_config
    if args.data_path is not None:
        config.data_path = args.data_path
    threshold = config.threshold if args.threshold is None else args.threshold

    dataset = NPY_datasets(config.data_path, config, train=False)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=device.type == "cuda",
        num_workers=args.num_workers,
        drop_last=False,
    )

    state_dict = checkpoint_state_dict(args.checkpoint, device)
    checkpoint_uses_gates = any(key.endswith("branch_logits") for key in state_dict)
    model_cfg = config.model_config
    model = EGEUNet(
        num_classes=model_cfg["num_classes"],
        input_channels=model_cfg["input_channels"],
        c_list=model_cfg["c_list"],
        bridge=model_cfg["bridge"],
        gt_ds=model_cfg["gt_ds"],
        stage_specific_gates=args.stage_specific_gates or checkpoint_uses_gates,
    ).to(device)
    model.load_state_dict(state_dict, strict=True)

    # Run baseline first; every ablation is compared with this identical model.
    model.clear_ghpa_ablation()
    baseline = evaluate(model, loader, device, threshold)
    rows = [{"block": "baseline", "branch": "none", **baseline, "dice_drop": 0.0, "miou_drop": 0.0}]
    print(f"baseline: Dice={baseline['dice']:.6f}, mIoU={baseline['miou']:.6f}")

    for block, branch_name in selected_targets(args):
        model.set_ghpa_ablation(block, BRANCHES[branch_name])
        metrics = evaluate(model, loader, device, threshold)
        row = {
            "block": block,
            "branch": branch_name,
            **metrics,
            "dice_drop": baseline["dice"] - metrics["dice"],
            "miou_drop": baseline["miou"] - metrics["miou"],
        }
        rows.append(row)
        print(
            f"{block:8s} {branch_name}: Dice={metrics['dice']:.6f} "
            f"(drop={row['dice_drop']:+.6f}), mIoU={metrics['miou']:.6f}"
        )

    model.clear_ghpa_ablation()
    output_path = Path(args.output) if args.output else Path(args.checkpoint).resolve().parent / "inference_ablation.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} rows to {output_path}")


if __name__ == "__main__":
    main()
