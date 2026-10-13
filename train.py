import argparse
import torch
from torch.utils.data import DataLoader
import timm
from datasets.dataset import NPY_datasets
from tensorboardX import SummaryWriter
from models.egeunet import EGALite, EGEUNet

from engine import *
import os
import sys
import csv
from datetime import datetime

from utils import *
from configs.config_setting import configure_dataset, setting_config

import warnings
warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(description='Train and evaluate EGE-UNet')
    parser.add_argument(
        '--dataset',
        choices=('isic17', 'isic18'),
        help='Dataset to train. Defaults to config_setting.datasets.',
    )
    parser.add_argument(
        '--variant',
        choices=('baseline', 'ega-lite'),
        help='Override use_ega_lite from the config for this run.',
    )
    parser.add_argument(
        '--work-dir',
        help='Explicit result directory. Useful for automated comparisons.',
    )
    parser.add_argument(
        '--ega-stage',
        choices=('e1', 'e2', 'e3', 'e4', 'd3'),
        help=(
            'Enable EGA-Lite at exactly one stage. Without this option, the '
            'ega-lite variant keeps the original E1+E2 placement.'
        ),
    )
    parser.add_argument(
        '--ega-enhancement',
        choices=(
            'none', 'artifact', 'region', 'combined', 'attention', 'ega_v3',
            'ega_v3_1', 'ega_v3_1_weighted', 'ega_v3_2',
            'ega_v3_2_projected', 'ega_v3_dilated_fusion', 'ega_v4',
            'ega_v4_e1',
            'ega_v4_channelwise', 'ega_v4_channelwise_region',
            'ega_v4_context_gn',
            'ega_v4_e3', 'ega_v4_relational', 'ega_v4_region_validated',
            'ega_v4_context_dilated_edge_gate',
            'mega_bridge',
        ),
        help=(
            'Enhance the default E1+E2 EGA-Lite placement with artifact-mask '
            'edge suppression, soft region attention, their combination, or '
            'the original EGA-style fused spatial attention mask, or a '
            'EGA v3: E1--E4 edge-region bridge that replaces GAB. '
            'EGA v3 dilated fusion adds grouped depth-wise fusion with '
            'dilation rates 1, 2, 5, and 7. '
            'EGA v3.1 adds the refined encoder feature directly to every '
            'edge-region bridge output. '
            'EGA v3.1 weighted learns residual scales for encoder, decoder, '
            'and fusion. EGA v3.2 learns encoder and decoder scales without '
            'a fusion branch; EGA v3.2 projected fuses them with Conv1x1. '
            'EGA v4 retains E1+E2 and GAB, and learns an edge-boundary '
            'agreement mask from image edges, decoder boundaries, and decoder '
            'context to gate an encoder residual. EGA v4 E1 applies that '
            'gate only at E1. EGA v4 channel-wise uses a '
            'single Conv1x1 to generate one direct encoder gate per channel. '
            'EGA v4 channel-wise region additionally provides a soft decoder '
            'foreground-support map to that gate. '
            'EGA v4 context GN normalizes projected decoder context before '
            'the original edge-boundary-context fusion. '
            'EGA v4 E3 extends this to '
            'E1+E2+E3; EGA v4 relational also '
            'provides explicit edge-boundary agreement and conflict channels; '
            'EGA v4 region validated adds a soft lesion-region support check '
            'to the edge-boundary agreement; EGA v4 context dilated edge gate '
            'uses decoder context and lightweight multi-scale dilated filtering '
            'to suppress unreliable input-image edges. '
            '`mega_bridge` is retained as a legacy alias for EGA v3.'
        ),
    )
    parser.add_argument(
        '--eval-split',
        choices=('val', 'test'),
        default='test',
        help=(
            'Split used to evaluate the best checkpoint after training. Use '
            'val for stage screening and reserve test for the final model.'
        ),
    )
    parser.add_argument(
        '--loss',
        choices=('bce-dice', 'bce-tversky', 'bce-focal-tversky'),
        default='bce-dice',
        help=(
            'Segmentation loss for the final and deep-supervision outputs. '
            'The default preserves the existing BCE + Dice training setup.'
        ),
    )
    parser.add_argument(
        '--tversky-alpha',
        type=float,
        default=0.5,
        help='False-positive weight in Tversky loss (default: 0.5).',
    )
    parser.add_argument(
        '--tversky-beta',
        type=float,
        default=0.5,
        help='False-negative weight in Tversky loss (default: 0.5).',
    )
    parser.add_argument(
        '--focal-tversky-gamma',
        type=float,
        default=1.33,
        help='Exponent for bce-focal-tversky (default: 1.33).',
    )
    return parser.parse_args()


def apply_cli_overrides(config, args):
    config.model_config = dict(config.model_config)
    if args.dataset is not None:
        configure_dataset(config, args.dataset)
        if args.work_dir is None:
            config.work_dir = (
                f'results/{config.network}_{args.dataset}_'
                f'{datetime.now().strftime("%A_%d_%B_%Y_%Hh_%Mm_%Ss")}/'
            )
    if args.variant is not None:
        config.model_config['use_ega_lite'] = args.variant == 'ega-lite'
        if args.variant == 'baseline':
            config.model_config['ega_stage'] = None
            config.model_config['ega_enhancement'] = 'none'
    if args.ega_stage is not None:
        if args.variant == 'baseline':
            raise ValueError('--ega-stage cannot be combined with --variant baseline')
        config.model_config['use_ega_lite'] = True
        config.model_config['ega_stage'] = args.ega_stage
    if args.ega_enhancement is not None:
        if args.variant == 'baseline':
            raise ValueError(
                '--ega-enhancement cannot be combined with --variant baseline'
            )
        if args.ega_stage is not None:
            raise ValueError('--ega-enhancement cannot be combined with --ega-stage')
        config.model_config['use_ega_lite'] = True
        config.model_config['ega_stage'] = None
        config.model_config['ega_enhancement'] = args.ega_enhancement
    if args.work_dir is not None:
        config.work_dir = os.path.join(args.work_dir, '')
    if args.tversky_alpha < 0 or args.tversky_beta < 0:
        raise ValueError('Tversky alpha and beta must be non-negative')
    if args.tversky_alpha + args.tversky_beta == 0:
        raise ValueError('At least one Tversky weight must be positive')
    if args.focal_tversky_gamma <= 0:
        raise ValueError('Focal Tversky gamma must be positive')
    config.loss_name = args.loss
    config.tversky_alpha = args.tversky_alpha
    config.tversky_beta = args.tversky_beta
    config.focal_tversky_gamma = args.focal_tversky_gamma
    if args.loss == 'bce-tversky':
        config.criterion = GT_BceTverskyLoss(
            alpha=args.tversky_alpha, beta=args.tversky_beta
        )
    elif args.loss == 'bce-focal-tversky':
        config.criterion = GT_BceTverskyLoss(
            alpha=args.tversky_alpha,
            beta=args.tversky_beta,
            gamma=args.focal_tversky_gamma,
        )
    config.eval_split = args.eval_split
    return config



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
    if config.eval_split == 'test':
        eval_dataset = NPY_datasets(
            config.data_path,
            config,
            split=config.test_split,
            return_id=True,
        )
        eval_loader = DataLoader(eval_dataset,
                                    batch_size=1,
                                    shuffle=False,
                                    pin_memory=True,
                                    num_workers=config.num_workers,
                                    drop_last=False)
    else:
        eval_loader = val_loader





    print('#----------Prepareing Model----------#')
    model_cfg = config.model_config
    if config.network == 'egeunet':
        model = EGEUNet(num_classes=model_cfg['num_classes'], 
                        input_channels=model_cfg['input_channels'], 
                        c_list=model_cfg['c_list'], 
                        bridge=model_cfg['bridge'],
                        gt_ds=model_cfg['gt_ds'],
                        use_ega_lite=model_cfg.get('use_ega_lite', False),
                        ega_stage=model_cfg.get('ega_stage'),
                        ega_enhancement=model_cfg.get('ega_enhancement', 'none'),
                        artifact_hair_kernel_size=model_cfg.get(
                            'artifact_hair_kernel_size', 7
                        ),
                        artifact_hair_threshold=model_cfg.get(
                            'artifact_hair_threshold', 0.08
                        ),
                        artifact_hair_temperature=model_cfg.get(
                            'artifact_hair_temperature', 0.02
                        ),
                        artifact_hair_density_kernel_size=model_cfg.get(
                            'artifact_hair_density_kernel_size', 9
                        ),
                        artifact_hair_density_threshold=model_cfg.get(
                            'artifact_hair_density_threshold', 0.5
                        ),
                        artifact_hair_density_temperature=model_cfg.get(
                            'artifact_hair_density_temperature', 0.15
                        ),
                        artifact_hair_min_length=model_cfg.get(
                            'artifact_hair_min_length', 17
                        ),
                        artifact_corner_threshold=model_cfg.get(
                            'artifact_corner_threshold', 0.12
                        ),
                        artifact_corner_temperature=model_cfg.get(
                            'artifact_corner_temperature', 0.02
                        ),
                        artifact_corner_margin_ratio=model_cfg.get(
                            'artifact_corner_margin_ratio', 0.25
                        ),
                        )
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
        checkpoint = torch.load(
            resume_model,
            map_location=torch.device('cpu'),
            # latest.pth is a locally created training checkpoint containing
            # optimizer/scheduler state, not a weights-only state dict.
            weights_only=False,
        )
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

        selected_weight = torch.load(
            selected['path'], map_location=torch.device('cpu'), weights_only=False
        )
        model.load_state_dict(selected_weight)
        learned_alphas = {
            name: module.alpha.detach().cpu().item()
            for name, module in model.named_modules()
            if isinstance(module, EGALite) and hasattr(module, 'alpha')
        }
        if learned_alphas:
            alpha_info = ', '.join(
                f'{name}.alpha={value:.6f}'
                for name, value in learned_alphas.items()
            )
            logger.info(f'learned EGA residual scales: {alpha_info}')
        branch_norms = []
        for name, module in model.named_modules():
            if not isinstance(module, EGALite):
                continue
            channels = module.fusion.out_channels
            for branch_index, branch_name in enumerate(module.branch_names):
                branch_weight = module.fusion.weight[
                    :, branch_index * channels : (branch_index + 1) * channels
                ]
                branch_norms.append(
                    f'{name}.{branch_name}={branch_weight.norm().item():.6f}'
                )
        if branch_norms:
            logger.info(
                'EGA fusion branch weight norms: ' + ', '.join(branch_norms)
            )
        test_one_epoch(
            eval_loader,
            model,
            criterion,
            logger,
            config,
            test_data_name=config.eval_split,
            metrics_path=os.path.join(
                config.work_dir, f'{config.eval_split}_per_image_metrics.csv'
            ),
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
    config = apply_cli_overrides(setting_config, parse_args())
    main(config)
