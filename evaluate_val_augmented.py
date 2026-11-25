"""Re-score each run's selected checkpoint on an augmented validation set.

Every validation image is expanded to the 8 dihedral variants (4 rotations by
90 degrees x optional horizontal flip).  These are exact pixel permutations, so
no interpolation is involved.  For the one checkpoint each run selected, the script writes:

* the original (1x) validation mean per-image Dice,
* the augmented (8x) validation mean Dice,
* a per-image vector (Dice averaged over the 8 variants), saved in an ``.npz``
  so that paired comparisons can be done at the level of the *original* images.

Only the validation split is read.  The test split is never touched.

Note: the 8 variants of one image are strongly correlated, so the number of
independent samples is still the number of original validation images.  Do not
compute standard errors or p-values over the augmented copies as if they were
independent; use the per-image vectors in the ``.npz`` instead.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from configs.config_setting import setting_config
from datasets.dataset import NPY_datasets
from engine import binary_segmentation_metrics
from evaluate_val_mean_checkpoints import build_config, parse_run_configuration
from models.emeunet import EMEUNet

VARIANTS = [(k, flip) for flip in (False, True) for k in range(4)]


def dihedral(tensor: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    """Apply rot90 ``k`` times and an optional horizontal flip to (..., H, W)."""
    out = torch.rot90(tensor, k, dims=(-2, -1))
    return torch.flip(out, dims=(-1,)) if flip else out


def selected_checkpoint(run_dir: Path) -> dict:
    """The single checkpoint the run actually used (best val mean per-image DSC)."""
    with (run_dir / "candidate_validation_metrics.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    row = max(rows, key=lambda r: (float(r["val_mean_per_image_dsc"]),
                                   -float(r["val_loss"]), -int(r["epoch"])))
    # The recorded path may point to a directory that was renamed later,
    # so resolve the file by name inside this run's own checkpoints/.
    path = run_dir / "checkpoints" / Path(row["checkpoint_path"]).name
    if not path.is_file():
        raise FileNotFoundError(path)
    row["resolved_path"] = str(path)
    return row


@torch.no_grad()
def score_checkpoint(model, loader, threshold, device) -> np.ndarray:
    """Return an (n_images, 8) array of Dice scores."""
    model.eval()
    scores = []
    for img, msk in loader:
        img = img.to(device).float()
        msk = msk.to(device).float()
        batch_img = torch.cat([dihedral(img, k, f) for k, f in VARIANTS])
        batch_msk = torch.cat([dihedral(msk, k, f) for k, f in VARIANTS])
        _, out = model(batch_img)
        if isinstance(out, tuple):
            out = out[0]
        out = out.squeeze(1).cpu().numpy()
        target = batch_msk.squeeze(1).cpu().numpy()
        row = [
            binary_segmentation_metrics(p, t, threshold=threshold)["dice"]
            for p, t in zip(out, target)
        ]
        scores.append(row)
    return np.array(scores)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", nargs="+", required=True, type=Path,
                        help="Run directories (each with candidate_validation_metrics.csv).")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    summary_path = args.out_dir / "val_aug_candidates.csv"
    new_file = not summary_path.exists()
    with summary_path.open("a", newline="") as summary:
        writer = csv.writer(summary)
        if new_file:
            writer.writerow(["run", "epoch", "val_dsc_1x_recorded", "val_dsc_1x_recomputed",
                             "val_dsc_8x", "checkpoint"])
        for run_dir in args.runs:
            model_config, dataset, h, w, threshold = parse_run_configuration(run_dir)
            config = build_config(dataset, h, w, threshold, model_config, run_dir)
            val_set = NPY_datasets(config.data_path, config, split=config.val_split)
            loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=0)
            ids = [sample_id for _, _, sample_id in val_set.data]
            per_image = {}
            for row in [selected_checkpoint(run_dir)]:
                model = EMEUNet(**config.model_config).to(device)
                model.load_state_dict(torch.load(row["resolved_path"], map_location="cpu",
                                                 weights_only=True))
                scores = score_checkpoint(model, loader, threshold, device)
                per_image[row["epoch"]] = scores.mean(axis=1)
                writer.writerow([
                    run_dir.name, row["epoch"], row["val_mean_per_image_dsc"],
                    f"{scores[:, 0].mean():.6f}", f"{scores.mean():.6f}", row["resolved_path"],
                ])
                summary.flush()
                print(f"{run_dir.name} epoch {row['epoch']}: "
                      f"1x recorded={float(row['val_mean_per_image_dsc']):.4f} "
                      f"recomputed={scores[:, 0].mean():.4f} 8x={scores.mean():.4f}", flush=True)
            np.savez(args.out_dir / f"{run_dir.name}.npz", ids=np.array(ids),
                     **{f"epoch_{e}": v for e, v in per_image.items()})


if __name__ == "__main__":
    main()
