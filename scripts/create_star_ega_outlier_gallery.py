"""Render the eight small-lesion cases where EGA most improves on STAR.

The gallery is intentionally produced from the selected checkpoints, rather
than the sparse ``outputs/*.png`` snapshots saved during testing.  It shows
the original image, ground truth, and per-model pixel errors at threshold 0.5.
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torchvision.transforms.functional import resize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.egeunet import EGEUNet
from utils import myNormalize


OUTPUT = ROOT / "reports" / "star_vs_ega_small_outliers.png"
SAMPLES = (
    "ISIC_0036151",
    "ISIC_0036189",
    "ISIC_0022678",
    "ISIC_0036080",
    "ISIC_0036154",
    "ISIC_0036128",
    "ISIC_0023207",
    "ISIC_0036191",
)
RUNS = {
    "STAR": (
        ROOT / "results_18_star/star/checkpoints/best-epoch102-valloss0.6368-valmean_per_imagedsc0.9089.pth",
        {
            "use_four_group_ema_ghpa": True,
            "use_four_group_ema_ghpa_residual_gates": True,
            "use_ega_v4": True,
            "use_ega_v4_channelwise_alpha": True,
        },
    ),
    "EGA": (
        ROOT / "results_18_star/ega_v4_channelwise_alpha/checkpoints/best-epoch123-valloss0.6596-valmean_per_imagedsc0.9076.pth",
        {
            "use_original_ghpa": True,
            "use_ega_v4": True,
            "use_ega_v4_channelwise_alpha": True,
        },
    ),
}


def metrics(path: Path) -> dict[str, dict[str, float]]:
    with path.open(encoding="utf-8", newline="") as file:
        return {
            row["image_id"]: {key: float(row[key]) for key in ("dice", "sensitivity", "specificity")}
            for row in csv.DictReader(file)
        }


def load_model(checkpoint: Path, options: dict[str, bool]) -> EGEUNet:
    model = EGEUNet(
        num_classes=1,
        input_channels=3,
        c_list=[8, 16, 24, 32, 48, 64],
        bridge=True,
        gt_ds=True,
        **options,
    )
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.eval()
    return model


def infer(model: EGEUNet, image: Image.Image) -> np.ndarray:
    values = np.asarray(image.convert("RGB"), dtype=np.float32)
    values, _ = myNormalize("isic18", train=False)((values, np.empty((1, 1))))
    tensor = torch.from_numpy(values).permute(2, 0, 1).unsqueeze(0)
    tensor = resize(tensor, [256, 256]).float()
    with torch.inference_mode():
        _, output = model(tensor)
    if isinstance(output, tuple):
        output = output[0]
    return output.squeeze().numpy() >= 0.5


def error_overlay(image: Image.Image, prediction: np.ndarray, truth: np.ndarray) -> Image.Image:
    """TP green, FP red, FN blue; darkened image keeps lesion context visible."""
    base = np.asarray(image.resize((256, 256)).convert("RGB"), dtype=np.float32) * 0.38
    result = base.astype(np.uint8)
    true_positive = prediction & truth
    false_positive = prediction & ~truth
    false_negative = ~prediction & truth
    result[true_positive] = (55, 220, 90)
    result[false_positive] = (235, 55, 45)
    result[false_negative] = (65, 130, 255)
    return Image.fromarray(result)


def main() -> None:
    all_metrics = {
        "STAR": metrics(ROOT / "results_18_star/star/test_per_image_metrics.csv"),
        "EGA": metrics(ROOT / "results_18_star/ega_v4_channelwise_alpha/test_per_image_metrics.csv"),
    }
    models = {name: load_model(*run) for name, run in RUNS.items()}
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    small_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    header_h, row_h, tile = 64, 292, 256
    canvas = Image.new("RGB", (tile * 4, header_h + row_h * len(SAMPLES)), "white")
    draw = ImageDraw.Draw(canvas)
    for column, text in enumerate(("Original", "Ground truth", "STAR errors", "EGA errors")):
        draw.text((column * tile + 8, 8), text, fill="black", font=font)
    draw.text((8, 32), "Errors: green = TP, red = FP, blue = FN. Threshold = 0.5.", fill="black", font=small_font)

    for row, sample_id in enumerate(SAMPLES):
        image = Image.open(ROOT / "data/isic2018/test/images" / f"{sample_id}.jpg").convert("RGB")
        truth = np.asarray(
            Image.open(ROOT / "data/isic2018/test/masks" / f"{sample_id}_segmentation.png").convert("L").resize((256, 256))
        ) >= 128
        predictions = {name: infer(model, image) for name, model in models.items()}
        top = header_h + row * row_h
        visual_image = image.resize((256, 256))
        truth_image = Image.fromarray(np.where(truth, 255, 0).astype(np.uint8)).convert("RGB")
        canvas.paste(visual_image, (0, top))
        canvas.paste(truth_image, (tile, top))
        canvas.paste(error_overlay(image, predictions["STAR"], truth), (tile * 2, top))
        canvas.paste(error_overlay(image, predictions["EGA"], truth), (tile * 3, top))
        area = truth.mean() * 100
        star = all_metrics["STAR"][sample_id]
        ega = all_metrics["EGA"][sample_id]
        label = (
            f"{sample_id} | GT {area:.2f}% | "
            f"STAR D/Sen/Spe {star['dice']:.3f}/{star['sensitivity']:.3f}/{star['specificity']:.3f} | "
            f"EGA {ega['dice']:.3f}/{ega['sensitivity']:.3f}/{ega['specificity']:.3f}"
        )
        draw.text((8, top + tile + 5), label, fill="black", font=small_font)

    OUTPUT.parent.mkdir(exist_ok=True)
    canvas.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
