#!/usr/bin/env python3
"""Probability ensemble for the STAR and Variant-C EGE-UNet checkpoints.

Use ``select`` on the validation split to choose the STAR weight, then use
``evaluate`` once on test with that fixed weight.  This deliberately keeps the
test labels out of model/ensemble selection.

Examples
--------
python ensemble_star_variant_c.py select --device cuda:0
python ensemble_star_variant_c.py evaluate --split test --star-weight 0.60 \\
    --device cuda:0
"""

import argparse
import csv
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs.config_setting import setting_config
from datasets.dataset import NPY_datasets
from engine import binary_segmentation_metrics, write_per_image_metrics
from models.egeunet import EGEUNet


ROOT = Path(__file__).resolve().parent
DEFAULT_STAR_CHECKPOINT = ROOT / (
    'results_18_star/star/checkpoints/'
    'best-epoch102-valloss0.6368-valmean_per_imagedsc0.9089.pth'
)
DEFAULT_VARIANT_C_CHECKPOINT = ROOT / (
    'results_18_star/4-11/'
    'four_group_ema_ega_v4_channelwise_alpha_variant_c_high_encoder_full_width_mask/'
    'checkpoints/best-epoch201-valloss0.6778-valmean_per_imagedsc0.9066.pth'
)


def model_config(variant_c: bool) -> dict:
    """Return the exact architecture configuration used by each checkpoint."""
    config = {
        'num_classes': 1,
        'input_channels': 3,
        'c_list': [8, 16, 24, 32, 48, 64],
        'bridge': True,
        'gt_ds': True,
        'use_four_group_ema_ghpa': True,
        'use_four_group_ema_ghpa_residual_gates': True,
        'use_ega_v4': True,
        'use_ega_v4_channelwise_alpha': True,
    }
    if variant_c:
        config['use_ega_v4_high_encoder_full_width_mask'] = True
    return config


def load_model(checkpoint_path: Path, variant_c: bool, device: torch.device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f'Checkpoint does not exist: {checkpoint_path}')
    model = EGEUNet(**model_config(variant_c)).to(device)
    payload = torch.load(checkpoint_path, map_location=device)
    # Training stores a raw state_dict; support a conventional wrapped one too.
    state_dict = payload.get('model_state_dict', payload) if isinstance(payload, dict) else payload
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def model_probability(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Return the final probability map used by the existing test loop."""
    _, output = model(images)
    if isinstance(output, tuple):
        output = output[0]
    return output


def make_loader(data_path: str, split: str, batch_size: int, workers: int):
    # NPY_datasets needs only test_transformer for val/test.  deepcopy avoids
    # mutating the global training config imported from config_setting.py.
    data_config = deepcopy(setting_config)
    data_config.test_transformer = setting_config.test_transformer
    dataset = NPY_datasets(data_path, data_config, split=split, return_id=True)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
        num_workers=workers,
        drop_last=False,
    )


def collect_predictions(loader, star_model, variant_c_model, device):
    """Run both frozen networks once and retain their probability maps."""
    records = []
    with torch.no_grad():
        for images, masks, image_ids in tqdm(loader, desc='Ensemble inference'):
            images = images.to(device, non_blocking=device.type == 'cuda').float()
            star_probability = model_probability(star_model, images)
            variant_c_probability = model_probability(variant_c_model, images)

            for image_id, star, variant_c, mask in zip(
                image_ids,
                star_probability.squeeze(1).cpu().numpy(),
                variant_c_probability.squeeze(1).cpu().numpy(),
                masks.squeeze(1).numpy(),
            ):
                records.append((str(image_id), star, variant_c, mask))
    if not records:
        raise RuntimeError('No samples were loaded.')
    return records


def evaluate(records, star_weight: float, threshold: float):
    """Calculate macro (per-image) and pixel-level metrics for one weight."""
    rows = []
    total = {'tp': 0, 'tn': 0, 'fp': 0, 'fn': 0}
    variant_c_weight = 1.0 - star_weight
    for image_id, star, variant_c, mask in records:
        probability = star_weight * star + variant_c_weight * variant_c
        metrics = binary_segmentation_metrics(probability, mask, threshold=threshold)
        rows.append({'image_id': image_id, **metrics})
        for key in total:
            total[key] += metrics[key]

    pixel_dice_denominator = 2 * total['tp'] + total['fp'] + total['fn']
    pixel_dice = (
        1.0 if pixel_dice_denominator == 0
        else (2 * total['tp']) / pixel_dice_denominator
    )
    return {
        'star_weight': star_weight,
        'variant_c_weight': variant_c_weight,
        'threshold': threshold,
        'mean_per_image_dice': float(np.mean([row['dice'] for row in rows])),
        'mean_per_image_iou': float(np.mean([row['iou'] for row in rows])),
        'pixel_dice': pixel_dice,
        'rows': rows,
    }


def write_sweep(results, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        'star_weight', 'variant_c_weight', 'threshold',
        'mean_per_image_dice', 'mean_per_image_iou', 'pixel_dice',
    ]
    with output_path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: result[field] for field in fields} for result in results)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('select', 'evaluate'))
    parser.add_argument('--split', choices=('val', 'test'), default=None)
    parser.add_argument('--star-checkpoint', type=Path, default=DEFAULT_STAR_CHECKPOINT)
    parser.add_argument('--variant-c-checkpoint', type=Path, default=DEFAULT_VARIANT_C_CHECKPOINT)
    parser.add_argument('--data-path', default='./data/isic2018/')
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--weight-step', type=float, default=0.1,
                        help='STAR-weight increment for select mode.')
    parser.add_argument('--star-weight', type=float,
                        help='Fixed STAR weight required in evaluate mode.')
    parser.add_argument('--output-dir', type=Path,
                        default=ROOT / 'results_18_star/ensemble_star_variant_c')
    args = parser.parse_args()

    if args.mode == 'select':
        if args.split is None:
            args.split = 'val'
        if args.split != 'val':
            parser.error("select mode is restricted to --split val; do not tune on test.")
        if not 0 < args.weight_step <= 1:
            parser.error('--weight-step must be in (0, 1].')
    else:
        if args.split is None:
            args.split = 'test'
        if args.star_weight is None:
            parser.error('--star-weight is required in evaluate mode.')
        if not 0 <= args.star_weight <= 1:
            parser.error('--star-weight must be in [0, 1].')
    if not 0 < args.threshold < 1:
        parser.error('--threshold must be in (0, 1).')
    return args


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError(f'{device} was requested but CUDA is unavailable.')

    print(f'Loading STAR checkpoint: {args.star_checkpoint}')
    star_model = load_model(args.star_checkpoint, variant_c=False, device=device)
    print(f'Loading Variant-C checkpoint: {args.variant_c_checkpoint}')
    variant_c_model = load_model(args.variant_c_checkpoint, variant_c=True, device=device)

    records = collect_predictions(
        make_loader(args.data_path, args.split, args.batch_size, args.workers),
        star_model,
        variant_c_model,
        device,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == 'select':
        # round makes the printed/CSV values stable across floating arithmetic.
        weights = np.round(np.arange(0.0, 1.0 + args.weight_step / 2, args.weight_step), 8)
        results = [evaluate(records, float(weight), args.threshold) for weight in weights]
        results.sort(key=lambda result: result['mean_per_image_dice'], reverse=True)
        sweep_path = args.output_dir / 'validation_weight_sweep.csv'
        write_sweep(results, sweep_path)
        best = results[0]
        print(
            'Best validation ensemble: '
            f"w_star={best['star_weight']:.4f}, w_variant_c={best['variant_c_weight']:.4f}, "
            f"mean_per_image_dice={best['mean_per_image_dice']:.6f}, "
            f"pixel_dice={best['pixel_dice']:.6f}"
        )
        print(f'Full validation sweep: {sweep_path}')
        return

    result = evaluate(records, args.star_weight, args.threshold)
    tag = f"{args.split}_star{args.star_weight:.4f}_threshold{args.threshold:.3f}"
    metrics_path = args.output_dir / f'{tag}_per_image_metrics.csv'
    write_per_image_metrics(result['rows'], metrics_path)
    print(
        f"{args.split} ensemble: w_star={result['star_weight']:.4f}, "
        f"w_variant_c={result['variant_c_weight']:.4f}, "
        f"mean_per_image_dice={result['mean_per_image_dice']:.6f}, "
        f"pixel_dice={result['pixel_dice']:.6f}"
    )
    print(f'Per-image metrics: {metrics_path}')


if __name__ == '__main__':
    main()
