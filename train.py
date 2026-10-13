import torch
from torch.utils.data import DataLoader
import timm
from datasets.dataset import NPY_datasets
from tensorboardX import SummaryWriter
from models.egeunet import EGEUNet

from engine import *
import os
import sys
import argparse
import csv
from datetime import datetime

from utils import *
from configs.config_setting import setting_config

import warnings
warnings.filterwarnings("ignore")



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
    if config.network == 'egeunet':
        model = EGEUNet(num_classes=model_cfg['num_classes'], 
                        input_channels=model_cfg['input_channels'], 
                        c_list=model_cfg['c_list'], 
                        bridge=model_cfg['bridge'],
                        gt_ds=model_cfg['gt_ds'],
                        gab_mode=model_cfg.get('gab_mode', 'independent'),
                        gab_dilation_lists=model_cfg.get('gab_dilation_lists'),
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
        '--dataset',
        choices=('isic17', 'isic18'),
        default=setting_config.datasets,
        help='Dataset to train (default: config_setting.datasets).',
    )
    parser.add_argument(
        '--work-dir',
        default=None,
        help='Directory for logs, checkpoints, and outputs. Defaults to a timestamped directory in results/.',
    )
    args = parser.parse_args()

    config = setting_config
    config.datasets = args.dataset
    config.data_path = {
        'isic17': './data/isic2017/',
        'isic18': './data/isic2018/',
    }[args.dataset]
    if args.work_dir is None:
        config.work_dir = (
            f'results/{config.network}_{args.dataset}_'
            f'{datetime.now().strftime("%A_%d_%B_%Y_%Hh_%Mm_%Ss")}/'
        )
    else:
        config.work_dir = os.path.join(args.work_dir, '')
    main(config)
