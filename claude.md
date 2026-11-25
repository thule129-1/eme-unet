# EME-UNet repository guide

## Purpose

This repository implements **EME-UNet**, a lightweight PyTorch model for
binary skin-lesion segmentation.  The training targets are ISIC 2017 and
ISIC 2018.

Two models are kept in the code:

- **Baseline** (`--model baseline`): the original EGE-UNet, with the paper's
  GHPA and GAB.
- **STAR** (`--model star`): the selected model.  The six GHPA blocks become
  four-group residual EMA blocks, and the E1/E2 skip connections go through
  EGA v4 with a channel-wise residual alpha.  It is trained with the
  threshold-hinge rank loss (`--rank-loss`), i.e. the run
  `star_threshold_hinge_fg0025_bg0025_k30_margin03`.

The ablation tables A (plain U-Net ladder) and D (STAR with one detail
removed) are kept as presets of the same model; all other ablations were
removed from the code (they remain in git history).

## Repository map

| Path | Responsibility |
| --- | --- |
| `models/emeunet.py` | Baseline EGE-UNet (GHPA, GAB, deep supervision) and STAR (`FourGroupEMAGHPA`, `EGAAgreement`), selected by the `use_*` flags in `model_config`; `MODEL_PRESETS` names the flag sets behind `--model`. |
| `train.py` | Main train → validation → selected-checkpoint → one-shot test workflow. CLI: `--model`, `--rank-loss*`, `--dataset`, `--work-dir`. |
| `configs/config_setting.py` | Class-level defaults for model, transforms, optimiser, scheduler, data paths, and runtime. |
| `datasets/dataset.py` | Validates and loads paired RGB images and binary masks from a split. |
| `engine.py` | Epoch loops, per-image and pooled metrics, output-image saving.  Reported mIoU is the mean of the per-image IoU (like DSC); the pooled IoU is logged as `pixel_iou`. |
| `utils.py` | BCE/Dice and rank losses, transforms, logging, optimiser/scheduler builders, and image helpers. |
| `evaluate_val_mean_checkpoints.py` | Re-evaluates retained candidates selected by validation mean per-image Dice. |
| `significance_test.py` | Paired t-test or Wilcoxon test for two per-image CSV metric files. |
| `stratified_split_isic.py`, `split_val_test.py` | Explicit, guarded utilities for making local train/val/test splits. |

## Core model and defaults

`EMEUNet` receives 3-channel images and produces a one-channel sigmoid mask.
The default channels are `[8, 16, 24, 32, 48, 64]`.  Five group-aggregation
bridges use deeper decoder predictions to refine encoder skip features; five
auxiliary predictions provide deep supervision.  The default loss is
`GT_BceDiceLoss`, combining BCE + Dice for the final mask and deep-supervision
outputs; with `--rank-loss` it adds the hard-pixel threshold-hinge rank loss
on the final output.

`--model` only sets `model_config` flags: `baseline` sets none;
`star` sets `use_four_group_ema_ghpa`, `use_four_group_ema_ghpa_residual_gates`,
`use_ega_v4` and `use_ega_v4_channelwise_alpha` (EGA flags must be enabled in
pairs, and so are the EMA and residual-gate flags).  Ablation presets
(`scripts/run_ablation_tables.sh`): `plain`, `plain_gma`, `plain_gab_egab`
(plain U-Net ladder: `use_ghpa_blocks=False` / `use_gab=False`) and
`star_no_gate` (needs the explicit
`use_four_group_ema_ghpa_no_residual_gate`), `star_direct_value`,
`star_no_decoder_context` (STAR with one detail removed).  STAR keeps every shared tensor seed-aligned with the baseline: the
EMA blocks and EGA modules are built in forked RNG streams.  Input height and
width must be multiples of 32 and at least 64 when EGA is on.

The default runtime configuration is ISIC 2018, 256×256 images, batch size 8,
300 epochs, AdamW (`lr=1e-3`, `weight_decay=1e-2`), a cosine scheduler,
threshold 0.5, seed 42, and CUDA device `0`.  Training code moves tensors and
the model directly to CUDA, so a CUDA-capable PyTorch setup is required for
the main training/evaluation paths.

## Data contract

The main loader expects exactly this layout (image and mask stems must match;
mask stems may end in `_segmentation`):

```text
data/isic2018/                  # or data/isic2017/
  train/images/  train/masks/
  val/images/    val/masks/
  test/images/   test/masks/
```

Images are converted to RGB; masks are converted to grayscale and scaled to
`[0, 1]`.  Training uses normalisation, random horizontal/vertical flips,
random rotation, and resizing.  Validation and test only normalise and resize.
Dataset folders, results, checkpoints, and model weights are intentionally
gitignored.

For ISIC 2018, preserve the existing `2594 / 100 / 1000` train/val/test
split.  Do not use the local split-generation scripts
(`stratified_split_isic.py`, `split_val_test.py`) to replace it.

## Common commands

Install the dependencies listed in `README.md`, then run from the repository
root:

```bash
# Train.  A supplied work directory avoids timestamped output paths.
# Original EGE-UNet baseline.
python train.py --model baseline --dataset isic18 --work-dir results/my_baseline

# Selected model: STAR + threshold-hinge rank loss.
python train.py --dataset isic18 --model star \
  --rank-loss --rank-loss-weight 0.05 --rank-loss-k 30 --rank-loss-margin 0.3 \
  --rank-foreground-threshold-weight 0.025 --rank-background-threshold-weight 0.025 \
  --work-dir results/my_star

# Re-evaluate one or more existing runs using validation mean per-image Dice.
python evaluate_val_mean_checkpoints.py --runs-root results --runs my_isic18_run

# Test paired per-image Dice results for a candidate against a baseline.
python significance_test.py \
  --baseline baseline/per_image_metrics.csv \
  --candidate candidate/per_image_metrics.csv \
  --metric dice --test ttest --alternative two-sided
```

## Training outputs and selection policy

Each run writes logs, output masks, and checkpoints beneath `work_dir`.
Every epoch is added to a retained set of the `top_k_checkpoints` (default 10)
with the lowest validation loss.  After training, the final checkpoint is the
retained candidate with the highest configured validation Dice (by default,
mean per-image Dice; ties prefer lower validation loss, then earlier epoch).
The test split is evaluated once with that frozen checkpoint.

Important generated artifacts:

- `checkpoints/latest.pth`: resumable model/optimiser/scheduler state.
- `checkpoints/candidate-epoch*.pth`: retained model-only candidates.
- `checkpoints/best-epoch*.pth`: final selected model-only state dict.
- `candidate_validation_metrics.csv`: retained candidate scores and paths.
- `test_per_image_metrics.csv`: per-image test Dice, IoU, accuracy,
  sensitivity, and specificity.  mIoU and DSC in the paper are the means of
  the `iou` and `dice` columns.

## Development notes

- Change experiment defaults in `configs/config_setting.py`.  `train.py`
  exposes `--model`, `--rank-loss`, the `--rank-loss-*` / `--rank-*-threshold-weight`
  overrides, `--dataset` and `--work-dir`.  The config default for
  `rank_foreground_threshold_weight` is 0.10, not the selected 0.025, so pass
  `--rank-foreground-threshold-weight 0.025` explicitly.
- If `work_dir` already holds `checkpoints/latest.pth`, `train.py` resumes from
  it instead of starting over; use a fresh `--work-dir` for a new run.
- Preserve the three-split data contract.  The training script always loads
  `train`, `val`, and `test` and saves test metrics keyed by image ID.
- Checkpoint architecture must match `models/emeunet.py` exactly.  For
  checkpoints of removed ablations, check out the commit that still has their
  model code.
- Result folders under `results*/` (including those of removed ablations)
  are kept as records.  Checkpoints of removed ablations do not load into the
  current model, and `evaluate_val_mean_checkpoints.py` fails on their logs
  because their `model_config` uses removed flags.
- Do not overwrite user-generated datasets, runs, or checkpoints.  Both split
  tools default to preview mode and use `--apply` for mutations.
- Add new experiments as small, clearly named options.  Flags in
  `EMEUNet.__init__` are allowed only for the ablations of tables A and D
  (each with a name in `MODEL_PRESETS` and a check in
  `tests/test_model_presets.py`); do not stack other experimental flags back
  into it (that is what the cleanup removed).
- Run `python -m unittest discover -s tests` after changing `models/emeunet.py`.
