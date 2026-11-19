import torch
from torch.utils.data import DataLoader
import timm
from datasets.dataset import NPY_datasets
from tensorboardX import SummaryWriter
from models.emeunet import EMEUNet

from engine import *
import os
import sys
import argparse
import random
from torchvision import transforms
import csv

from utils import *
from configs.config_setting import setting_config

import warnings
warnings.filterwarnings("ignore")


# Model presets.  ``baseline`` is the original EGE-UNet (paper GHPA + GAB);
# ``gma`` swaps GHPA for the four-group EMA block (GMA) only; ``egab`` adds the
# EGA v4 edge gate (EGAB) before GAB1/GAB2 only; ``star`` is the selected
# model with both.  The TCR loss is independent: it is switched on with
# --rank-loss and can be combined with any preset.
GMA_FLAGS = {
    'use_four_group_ema_ghpa': True,
    'use_four_group_ema_ghpa_residual_gates': True,
}
EGAB_FLAGS = {
    'use_ega_v4': True,
    'use_ega_v4_channelwise_alpha': True,
}
MODEL_PRESETS = {
    'baseline': {},
    'gma': GMA_FLAGS,
    'egab': EGAB_FLAGS,
    'star': {**GMA_FLAGS, **EGAB_FLAGS},
}


def configure_run(config, args):
    """Apply command-line run settings before configuration is logged."""
    config.model_config = dict(config.model_config)
    config.model_config.update(MODEL_PRESETS[args.model])

    # Defaults live in config_setting.py; CLI values override them.
    config.rank_loss_weight = (
        config.rank_loss_weight
        if args.rank_loss_weight is None else args.rank_loss_weight
    )
    config.rank_loss_k = (
        config.rank_loss_k if args.rank_loss_k is None else args.rank_loss_k
    )
    config.rank_loss_margin = (
        config.rank_loss_margin
        if args.rank_loss_margin is None else args.rank_loss_margin
    )
    if args.rank_loss_pre_final is not None:
        config.rank_loss_pre_final = args.rank_loss_pre_final
    config.rank_foreground_threshold_weight = (
        config.rank_foreground_threshold_weight
        if args.rank_foreground_threshold_weight is None
        else args.rank_foreground_threshold_weight
    )
    config.rank_background_threshold_weight = (
        config.rank_background_threshold_weight
        if args.rank_background_threshold_weight is None
        else args.rank_background_threshold_weight
    )
    if config.rank_loss_weight < 0.0:
        raise ValueError('rank_loss_weight must be non-negative')
    if config.rank_loss_k < 1:
        raise ValueError('rank_loss_k must be at least one')
    if config.rank_loss_margin < 0.0:
        raise ValueError('rank_loss_margin must be non-negative')
    if config.rank_foreground_threshold_weight < 0.0:
        raise ValueError(
            'rank_foreground_threshold_weight must be non-negative'
        )
    if config.rank_background_threshold_weight < 0.0:
        raise ValueError(
            'rank_background_threshold_weight must be non-negative'
        )
    if config.rank_loss_pre_final and not args.rank_loss:
        raise ValueError('--rank-loss-pre-final requires --rank-loss')

    if args.rank_loss:
        config.criterion = GT_BceDiceLoss(
            wb=1,
            wd=1,
            rank_weight=config.rank_loss_weight,
            rank_k=config.rank_loss_k,
            rank_margin=config.rank_loss_margin,
            rank_pre_final=config.rank_loss_pre_final,
            rank_foreground_threshold_weight=(
                config.rank_foreground_threshold_weight
            ),
            rank_background_threshold_weight=(
                config.rank_background_threshold_weight
            ),
        )

    if args.dataset is not None:
        config.datasets = args.dataset
        config.data_path = {
            'isic17': './data/isic2017/',
            'isic18': './data/isic2018/',
        }[args.dataset]

    if args.dataset is not None:
        # Seed before rebuilding transforms so sequential runs start from
        # the same reproducible augmentation sequence.
        random.seed(config.seed)
        config.train_transformer = transforms.Compose([
            myNormalize(args.dataset, train=True),
            myToTensor(),
            myRandomHorizontalFlip(p=0.5),
            myRandomVerticalFlip(p=0.5),
            myRandomRotation(p=0.5, degree=[0, 360]),
            myResize(config.input_size_h, config.input_size_w),
        ])
        config.test_transformer = transforms.Compose([
            myNormalize(args.dataset, train=False),
            myToTensor(),
            myResize(config.input_size_h, config.input_size_w),
        ])

    if args.work_dir is not None:
        config.work_dir = args.work_dir.rstrip('/') + '/'


def main(config):

    print('#----------Creating logger----------#')
    sys.path.append(config.work_dir + '/')
    log_dir = os.path.join(config.work_dir, 'log')
    checkpoint_dir = os.path.join(config.work_dir, 'checkpoints')
    resume_model = os.path.join(checkpoint_dir, 'latest.pth')
    outputs = os.path.join(config.work_dir, 'outputs')
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)
    if not os.path.exists(outputs):
        os.makedirs(outputs)

    global logger
    logger = get_logger('train', log_dir)
    global writer
    writer = SummaryWriter(config.work_dir + 'summary')

    log_config_info(config, logger)





    print('#----------GPU init----------#')
    os.environ["CUDA_VISIBLE_DEVICES"] = config.gpu_id
    set_seed(config.seed)
    torch.cuda.empty_cache()





    print('#----------Preparing dataset----------#')
    train_dataset = NPY_datasets(
        config.data_path, config, split=config.train_split
    )

    train_loader = DataLoader(train_dataset,
                                batch_size=config.batch_size,
                                shuffle=True,
                                pin_memory=True,
                                num_workers=config.num_workers)
    val_dataset = NPY_datasets(
        config.data_path, config, split=config.val_split
    )
    val_loader = DataLoader(val_dataset,
                                batch_size=1,
                                shuffle=False,
                                pin_memory=True,
                                num_workers=config.num_workers,
                                drop_last=False)
    test_dataset = NPY_datasets(
        config.data_path,
        config,
        split=config.test_split,
        return_id=True,
    )
    test_loader = DataLoader(test_dataset,
                                batch_size=1,
                                shuffle=False,
                                pin_memory=True,
                                num_workers=config.num_workers,
                                drop_last=False)





    print('#----------Prepareing Model----------#')
    model_cfg = config.model_config
    if config.network == 'emeunet':
        model = EMEUNet(**model_cfg)
    else: raise Exception('network in not right!')
    model = model.cuda()





    print('#----------Prepareing loss, opt, sch and amp----------#')
    criterion = config.criterion
    optimizer = get_optimizer(config, model)
    scheduler = get_scheduler(config, optimizer)





    print('#----------Set other params----------#')
    start_epoch = 1
    top_candidates = []





    if os.path.exists(resume_model):
        print('#----------Resume Model and Other params----------#')
        checkpoint = torch.load(resume_model, map_location=torch.device('cpu'))
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        saved_epoch = checkpoint['epoch']
        start_epoch += saved_epoch
        top_candidates = checkpoint.get('top_candidates', [])
        min_loss = checkpoint.get('min_loss', 999)
        min_epoch = checkpoint.get('min_epoch', 1)
        loss = checkpoint['loss']

        log_info = f'resuming model from {resume_model}. resume_epoch: {saved_epoch}, min_loss: {min_loss:.4f}, min_epoch: {min_epoch}, loss: {loss:.4f}, top_candidates: {len(top_candidates)}'
        logger.info(log_info)




    step = 0
    print('#----------Training----------#')
    for epoch in range(start_epoch, config.epochs + 1):

        torch.cuda.empty_cache()

        step = train_one_epoch(
            train_loader,
            model,
            criterion,
            optimizer,
            scheduler,
            epoch,
            step,
            logger,
            config,
            writer
        )

        val_metrics = val_one_epoch(
                val_loader,
                model,
                criterion,
                epoch,
                logger,
                config
            )
        loss = val_metrics['loss']

        candidate_path = os.path.join(
            checkpoint_dir, f'candidate-epoch{epoch}-loss{loss:.4f}.pth'
        )
        candidate = {
            'epoch': epoch,
            'val_loss': float(loss),
            'val_pixel_dsc': val_metrics['pixel_dsc'],
            'val_mean_per_image_dsc': val_metrics['mean_per_image_dsc'],
            'path': candidate_path,
        }
        top_candidates.append(candidate)
        top_candidates.sort(key=lambda item: (item['val_loss'], item['epoch']))

        # Keep only the checkpoints with the K lowest validation losses.
        while len(top_candidates) > config.top_k_checkpoints:
            removed_candidate = top_candidates.pop()
            if os.path.exists(removed_candidate['path']):
                os.remove(removed_candidate['path'])

        if candidate in top_candidates:
            torch.save(model.state_dict(), candidate_path)

        min_loss = top_candidates[0]['val_loss']
        min_epoch = top_candidates[0]['epoch']

        torch.save(
            {
                'epoch': epoch,
                'min_loss': min_loss,
                'min_epoch': min_epoch,
                'loss': loss,
                'top_candidates': top_candidates,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
            }, os.path.join(checkpoint_dir, 'latest.pth'))

    if top_candidates:
        selection_dsc_fields = {
            'pixel': 'val_pixel_dsc',
            'mean_per_image': 'val_mean_per_image_dsc',
        }
        if config.selection_dsc not in selection_dsc_fields:
            raise ValueError(
                "selection_dsc must be either 'pixel' or 'mean_per_image'"
            )
        selection_dsc_field = selection_dsc_fields[config.selection_dsc]
        results_path = os.path.join(config.work_dir, 'candidate_validation_metrics.csv')
        with open(results_path, 'w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    'epoch', 'val_loss', 'val_pixel_dsc',
                    'val_mean_per_image_dsc', 'selection_dsc_type',
                    'selection_dsc', 'checkpoint_path',
                ],
            )
            writer.writeheader()
            for candidate in top_candidates:
                writer.writerow({
                    'epoch': candidate['epoch'],
                    'val_loss': candidate['val_loss'],
                    'val_pixel_dsc': candidate['val_pixel_dsc'],
                    'val_mean_per_image_dsc': candidate['val_mean_per_image_dsc'],
                    'selection_dsc_type': config.selection_dsc,
                    'selection_dsc': candidate[selection_dsc_field],
                    'checkpoint_path': candidate['path'],
                })

        selected = max(
            top_candidates,
            key=lambda item: (
                item[selection_dsc_field], -item['val_loss'], -item['epoch']
            ),
        )
        logger.info(
            f"selected epoch {selected['epoch']} from top {len(top_candidates)} validation-loss "
            f"checkpoints: val_loss={selected['val_loss']:.4f}, "
            f"{config.selection_dsc}_dsc={selected[selection_dsc_field]:.6f}; "
            f"candidate validation metrics saved to: {results_path}"
        )

        selected_weight = torch.load(selected['path'], map_location=torch.device('cpu'))
        model.load_state_dict(selected_weight)
        test_one_epoch(
            test_loader,
            model,
            criterion,
            logger,
            config,
            metrics_path=os.path.join(config.work_dir, config.test_metrics_filename),
            model_name=f"selected epoch {selected['epoch']}",
        )
        torch.save(
            selected_weight,
            os.path.join(
                checkpoint_dir,
                f"best-epoch{selected['epoch']}-valloss{selected['val_loss']:.4f}-val{config.selection_dsc}dsc{selected[selection_dsc_field]:.4f}.pth",
            ),
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--model', choices=MODEL_PRESETS, default='star',
        help=(
            "'baseline': original EGE-UNet (paper GHPA + GAB). "
            "'gma': baseline with GHPA replaced by four-group EMA-GHPA. "
            "'egab': baseline with the EGA v4 edge gate added before GAB. "
            "'star': both (four-group EMA-GHPA + EGA v4, channel-wise alpha)."
        ),
    )
    parser.add_argument(
        '--rank-loss', action='store_true',
        help=(
            'Add the hard-pixel ranking loss to the final segmentation output. '
            'Use --rank-loss-pre-final to also supervise gt_pre1.'
        ),
    )
    parser.add_argument(
        '--rank-loss-pre-final', action='store_true', default=None,
        help=(
            'Also apply rank loss to gt_pre1, the auxiliary head immediately '
            'before final output, with its deep-supervision weight of 0.5. '
            'Overrides rank_loss_pre_final in config_setting.py.'
        ),
    )
    parser.add_argument(
        '--rank-loss-weight', type=float, default=None,
        help=(
            'Override rank_loss_weight in config_setting.py when --rank-loss '
            'is enabled.'
        ),
    )
    parser.add_argument(
        '--rank-loss-k', type=int, default=None,
        help='Override rank_loss_k in config_setting.py.',
    )
    parser.add_argument(
        '--rank-loss-margin', type=float, default=None,
        help='Override rank_loss_margin in config_setting.py.',
    )
    parser.add_argument(
        '--rank-foreground-threshold-weight', type=float, default=None,
        help=(
            'Override rank_foreground_threshold_weight in '
            'config_setting.py.'
        ),
    )
    parser.add_argument(
        '--rank-background-threshold-weight', type=float, default=None,
        help=(
            'Override rank_background_threshold_weight in '
            'config_setting.py.'
        ),
    )
    parser.add_argument(
        '--dataset', choices=('isic17', 'isic18'),
        help='Override the dataset configured in config_setting.py.',
    )
    parser.add_argument(
        '--work-dir',
        help='Result directory for this run. A trailing slash is optional.',
    )
    args = parser.parse_args()
    config = setting_config
    configure_run(config, args)
    main(config)
