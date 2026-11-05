import csv
import numpy as np
from pathlib import Path
from tqdm import tqdm
import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast as autocast
from sklearn.metrics import confusion_matrix
from utils import save_imgs


def star_preview_auxiliary_loss(model, target, weight):
    """Supervise Star preview maps with shallow-to-deep scale weighting.

    Maps sharing a resolution are averaged first, so repeated deep 4x4 maps
    cannot outweigh one shallow map merely because there are more of them.
    The three resolutions from shallow to deep receive fixed weights
    0.5, 0.4, and 0.3, respectively; ``weight`` is applied afterward.
    """
    if weight <= 0:
        return target.new_zeros(())
    root_model = model.module if hasattr(model, 'module') else model
    if not hasattr(root_model, 'star_preview_logits'):
        return target.new_zeros(())
    logits_per_stage = root_model.star_preview_logits()
    if not logits_per_stage:
        return target.new_zeros(())

    losses_by_size = {}
    for logits in logits_per_stage:
        target_low = F.interpolate(
            target, size=logits.shape[-2:], mode='area'
        )
        probability = torch.sigmoid(logits)
        intersection = (probability * target_low).sum(dim=(1, 2, 3))
        denominator = probability.sum(dim=(1, 2, 3)) + target_low.sum(
            dim=(1, 2, 3)
        )
        dice_loss = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0))
        stage_loss = (
            F.binary_cross_entropy_with_logits(logits, target_low)
            + dice_loss.mean()
        )
        losses_by_size.setdefault(tuple(logits.shape[-2:]), []).append(stage_loss)

    scale_losses = [
        (height * width, torch.stack(losses).mean())
        for (height, width), losses in losses_by_size.items()
    ]
    scale_losses.sort(key=lambda item: item[0], reverse=True)
    scale_weights = (0.5, 0.4, 0.3)
    if len(scale_losses) != len(scale_weights):
        raise ValueError(
            'Star preview supervision expects exactly three spatial scales, '
            f'but received {len(scale_losses)}: '
            f'{[area for area, _ in scale_losses]}'
        )
    return weight * sum(
        scale_weight * scale_loss
        for scale_weight, (_, scale_loss) in zip(scale_weights, scale_losses)
    )


def binary_segmentation_metrics(prediction, target, threshold=0.5):
    """Calculate metrics for one image or one flattened collection of pixels."""
    predicted = np.asarray(prediction) >= threshold
    expected = np.asarray(target) >= 0.5

    tp = int(np.logical_and(predicted, expected).sum())
    tn = int(np.logical_and(~predicted, ~expected).sum())
    fp = int(np.logical_and(predicted, ~expected).sum())
    fn = int(np.logical_and(~predicted, expected).sum())

    dice_denominator = 2 * tp + fp + fn
    iou_denominator = tp + fp + fn
    positive_count = tp + fn
    negative_count = tn + fp
    pixel_count = tp + tn + fp + fn

    return {
        'dice': 1.0 if dice_denominator == 0 else (2 * tp) / dice_denominator,
        'iou': 1.0 if iou_denominator == 0 else tp / iou_denominator,
        'accuracy': 0.0 if pixel_count == 0 else (tp + tn) / pixel_count,
        'sensitivity': 1.0 if positive_count == 0 else tp / positive_count,
        'specificity': 1.0 if negative_count == 0 else tn / negative_count,
        'tp': tp,
        'tn': tn,
        'fp': fp,
        'fn': fn,
    }


def write_per_image_metrics(rows, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        'image_id', 'dice', 'iou', 'accuracy', 'sensitivity', 'specificity'
    ]
    with output_path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(
            {field: row[field] for field in fieldnames}
            for row in rows
        )


def train_one_epoch(train_loader,
                    model,
                    criterion, 
                    optimizer, 
                    scheduler,
                    epoch, 
                    step,
                    logger, 
                    config,
                    writer):
    '''
    train model for one epoch
    '''
    # switch to train mode
    model.train() 
 
    loss_list = []

    for iter, data in enumerate(train_loader):
        step += iter
        optimizer.zero_grad()
        images, targets = data
        images, targets = images.cuda(non_blocking=True).float(), targets.cuda(non_blocking=True).float()

        gt_pre, out = model(images)
        loss = criterion(gt_pre, out, targets)
        loss = loss + star_preview_auxiliary_loss(
            model, targets,
            config.model_config.get('star_preview_loss_weight', 0.0),
        )

        loss.backward()
        optimizer.step()
        
        loss_list.append(loss.item())

        now_lr = optimizer.state_dict()['param_groups'][0]['lr']

        writer.add_scalar('loss', loss, global_step=step)

        if iter % config.print_interval == 0:
            log_info = f'train: epoch {epoch}, iter:{iter}, loss: {np.mean(loss_list):.4f}, lr: {now_lr}'
            print(log_info)
            logger.info(log_info)
    scheduler.step() 
    return step


def val_one_epoch(test_loader,
                    model,
                    criterion, 
                    epoch, 
                    logger,
                    config):
    # switch to evaluate mode
    model.eval()
    preds = []
    gts = []
    per_image_dice = []
    loss_list = []
    with torch.no_grad():
        for data in tqdm(test_loader):
            img, msk = data
            img, msk = img.cuda(non_blocking=True).float(), msk.cuda(non_blocking=True).float()

            gt_pre, out = model(img)
            loss = criterion(gt_pre, out, msk)

            loss_list.append(loss.item())
            msk = msk.squeeze(1).cpu().detach().numpy()
            gts.append(msk)
            if type(out) is tuple:
                out = out[0]
            out = out.squeeze(1).cpu().detach().numpy()
            preds.append(out) 
            per_image_dice.extend(
                binary_segmentation_metrics(
                    prediction, target, threshold=config.threshold
                )['dice']
                for prediction, target in zip(out, msk)
            )

    mean_per_image_dice = float(np.mean(per_image_dice))
    preds = np.array(preds).reshape(-1)
    gts = np.array(gts).reshape(-1)

    y_pre = np.where(preds>=config.threshold, 1, 0)
    y_true = np.where(gts>=0.5, 1, 0)

    confusion = confusion_matrix(y_true, y_pre)
    TN, FP, FN, TP = confusion[0,0], confusion[0,1], confusion[1,0], confusion[1,1]

    accuracy = float(TN + TP) / float(np.sum(confusion)) if float(np.sum(confusion)) != 0 else 0
    sensitivity = float(TP) / float(TP + FN) if float(TP + FN) != 0 else 0
    specificity = float(TN) / float(TN + FP) if float(TN + FP) != 0 else 0
    f1_or_dsc = float(2 * TP) / float(2 * TP + FP + FN) if float(2 * TP + FP + FN) != 0 else 0
    miou = float(TP) / float(TP + FP + FN) if float(TP + FP + FN) != 0 else 0

    if epoch % config.val_interval == 0:
        log_info = f'val epoch: {epoch}, loss: {np.mean(loss_list):.4f}, miou: {miou}, f1_or_dsc: {f1_or_dsc}, accuracy: {accuracy}, \
                specificity: {specificity}, sensitivity: {sensitivity}, mean_per_image_dice: {mean_per_image_dice}, confusion_matrix: {confusion}'
        print(log_info)
        logger.info(log_info)

    else:
        log_info = f'val epoch: {epoch}, loss: {np.mean(loss_list):.4f}'
        print(log_info)
        logger.info(log_info)
    
    return {
        'loss': float(np.mean(loss_list)),
        'pixel_dsc': f1_or_dsc,
        'mean_per_image_dsc': mean_per_image_dice,
    }


def test_one_epoch(test_loader,
                    model,
                    criterion,
                    logger,
                    config,
                    test_data_name=None,
                    metrics_path=None,
                    save_outputs=True,
                    model_name='best model'):
    # switch to evaluate mode
    model.eval()
    device = next(model.parameters()).device
    preds = []
    gts = []
    loss_list = []
    per_image_rows = []
    with torch.no_grad():
        for i, data in enumerate(tqdm(test_loader)):
            if len(data) == 3:
                img, msk, image_ids = data
            else:
                img, msk = data
                image_ids = [f'image_{i:06d}']
            non_blocking = device.type == 'cuda'
            img = img.to(device, non_blocking=non_blocking).float()
            msk = msk.to(device, non_blocking=non_blocking).float()

            gt_pre, out = model(img)
            loss = criterion(gt_pre, out, msk)

            loss_list.append(loss.item())
            msk = msk.squeeze(1).cpu().detach().numpy()
            gts.append(msk)
            if type(out) is tuple:
                out = out[0]
            out = out.squeeze(1).cpu().detach().numpy()
            preds.append(out)
            if len(image_ids) != len(out):
                raise ValueError('Number of image IDs does not match test batch size')
            for image_id, prediction, target in zip(image_ids, out, msk):
                metrics = binary_segmentation_metrics(
                    prediction, target, threshold=config.threshold
                )
                per_image_rows.append({'image_id': image_id, **metrics})
            if save_outputs and i % config.save_interval == 0:
                save_imgs(img, msk, out, i, config.work_dir + 'outputs/', config.datasets, config.threshold, test_data_name=test_data_name)

        preds = np.array(preds).reshape(-1)
        gts = np.array(gts).reshape(-1)

        y_pre = np.where(preds>=config.threshold, 1, 0)
        y_true = np.where(gts>=0.5, 1, 0)

        confusion = confusion_matrix(y_true, y_pre)
        TN, FP, FN, TP = confusion[0,0], confusion[0,1], confusion[1,0], confusion[1,1] 

        accuracy = float(TN + TP) / float(np.sum(confusion)) if float(np.sum(confusion)) != 0 else 0
        sensitivity = float(TP) / float(TP + FN) if float(TP + FN) != 0 else 0
        specificity = float(TN) / float(TN + FP) if float(TN + FP) != 0 else 0
        f1_or_dsc = float(2 * TP) / float(2 * TP + FP + FN) if float(2 * TP + FP + FN) != 0 else 0
        miou = float(TP) / float(TP + FP + FN) if float(TP + FP + FN) != 0 else 0

        if test_data_name is not None:
            log_info = f'test_datasets_name: {test_data_name}'
            print(log_info)
            logger.info(log_info)
        log_info = f'test of {model_name}, loss: {np.mean(loss_list):.4f},miou: {miou}, f1_or_dsc: {f1_or_dsc}, accuracy: {accuracy}, \
                specificity: {specificity}, sensitivity: {sensitivity}, confusion_matrix: {confusion}'
        print(log_info)
        logger.info(log_info)

        mean_image_dice = np.mean([row['dice'] for row in per_image_rows])
        log_info = f'mean per-image dice: {mean_image_dice:.6f}'
        print(log_info)
        logger.info(log_info)

        if metrics_path is not None:
            write_per_image_metrics(per_image_rows, metrics_path)
            log_info = f'per-image test metrics saved to: {metrics_path}'
            print(log_info)
            logger.info(log_info)

    return {
        'loss': float(np.mean(loss_list)),
        'miou': miou,
        'dsc': f1_or_dsc,
        'accuracy': accuracy,
        'specificity': specificity,
        'sensitivity': sensitivity,
    }
