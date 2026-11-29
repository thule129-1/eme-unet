# EME-UNet

Code for **EME-UNet: Efficient Multi-scale attention with Edge guidance for skin lesion segmentation**.

A lightweight U-Net (**53.75K parameters**) built on [EGE-UNet](https://github.com/JCruan519/EGE-UNet), with three additions:

- **GMA**: Group Multi-scale Attention.
- **EGAB**: Edge-Guided Aggregation Bridge.
- **TCR loss**: Threshold-Calibrated Rank loss.

Trained on ISIC2018: **90.07%** mean Dice on the test set, **93.02%** on PH² without fine-tuning.

## Setup

Requires Python 3.11+ and an NVIDIA GPU (CUDA).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Datasets are not included in the repo. Put them in this layout (a mask name may end in `_segmentation`):

```text
data/isic2018/
├── train/  images/  masks/
├── val/    images/  masks/
└── test/   images/  masks/
```

- **ISIC2018**: download the official data and put the six official folders in the repo root. Then resize everything to 256×256 and split it into train/val/test (2594 / 100 / 1000):
  ```bash
  python prepare_isic2018.py --output-dir data/isic2018 --size 256 256
  ```
- **PH²**: only used for testing (no training). Resize the images and masks to 256×256 too.

## Train

```bash
python train.py --dataset isic18 --model star \
  --rank-loss --rank-loss-weight 0.05 --rank-loss-k 30 --rank-loss-margin 0.3 \
  --rank-foreground-threshold-weight 0.025 --rank-background-threshold-weight 0.025 \
  --work-dir results/eme_unet
```

- `--model star` is EME-UNet. Run `python train.py --help` to see other presets (ablations).
- `--rank-loss` turns on the TCR loss.
- Use a new `--work-dir` for each run. If it already has `checkpoints/latest.pth`, training resumes from it.
- Defaults are in `configs/config_setting.py`: 256×256, batch size 8, 300 epochs, AdamW.

The final checkpoint is chosen by mean validation Dice among the 10 epochs with the lowest validation loss. The test set is evaluated once.

## Outputs

In `--work-dir`: `checkpoints/` (latest, candidates, best), `outputs/` (predicted masks), logs, and `test_per_image_metrics.csv` (per-image Dice, IoU, accuracy, sensitivity, specificity).

## Evaluation

```bash
# Paired significance test of two runs
python significance_test.py \
  --baseline results/other_run/test_per_image_metrics.csv \
  --candidate results/eme_unet/test_per_image_metrics.csv \
  --metric dice --test ttest
```

Run the tests with `python -m unittest discover -s tests`.

