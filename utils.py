import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import torchvision.transforms.functional as TF
import numpy as np
import os
import math
import random
import logging
import logging.handlers
from matplotlib import pyplot as plt


def set_seed(seed):
    # for hash
    os.environ['PYTHONHASHSEED'] = str(seed)
    # for python and numpy
    random.seed(seed)
    np.random.seed(seed)
    # for cpu gpu
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # for cudnn
    cudnn.benchmark = False
    cudnn.deterministic = True


def get_logger(name, log_dir):
    '''
    Args:
        name(str): name of logger
        log_dir(str): path of log
    '''

    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    info_name = os.path.join(log_dir, '{}.info.log'.format(name))
    info_handler = logging.handlers.TimedRotatingFileHandler(info_name,
                                                             when='D',
                                                             encoding='utf-8')
    info_handler.setLevel(logging.INFO)

    formatter = logging.Formatter('%(asctime)s - %(message)s',
                                  datefmt='%Y-%m-%d %H:%M:%S')

    info_handler.setFormatter(formatter)

    logger.addHandler(info_handler)

    return logger


def log_config_info(config, logger):
    config_dict = config.__dict__
    log_info = f'#----------Config info----------#'
    logger.info(log_info)
    for k, v in config_dict.items():
        if k[0] == '_':
            continue
        else:
            log_info = f'{k}: {v},'
            logger.info(log_info)



def get_optimizer(config, model):
    assert config.opt in ['Adadelta', 'Adagrad', 'Adam', 'AdamW', 'Adamax', 'ASGD', 'RMSprop', 'Rprop', 'SGD'], 'Unsupported optimizer!'

    if config.opt == 'Adadelta':
        return torch.optim.Adadelta(
            model.parameters(),
            lr = config.lr,
            rho = config.rho,
            eps = config.eps,
            weight_decay = config.weight_decay
        )
    elif config.opt == 'Adagrad':
        return torch.optim.Adagrad(
            model.parameters(),
            lr = config.lr,
            lr_decay = config.lr_decay,
            eps = config.eps,
            weight_decay = config.weight_decay
        )
    elif config.opt == 'Adam':
        return torch.optim.Adam(
            model.parameters(),
            lr = config.lr,
            betas = config.betas,
            eps = config.eps,
            weight_decay = config.weight_decay,
            amsgrad = config.amsgrad
        )
    elif config.opt == 'AdamW':
        return torch.optim.AdamW(
            model.parameters(),
            lr = config.lr,
            betas = config.betas,
            eps = config.eps,
            weight_decay = config.weight_decay,
            amsgrad = config.amsgrad
        )
    elif config.opt == 'Adamax':
        return torch.optim.Adamax(
            model.parameters(),
            lr = config.lr,
            betas = config.betas,
            eps = config.eps,
            weight_decay = config.weight_decay
        )
    elif config.opt == 'ASGD':
        return torch.optim.ASGD(
            model.parameters(),
            lr = config.lr,
            lambd = config.lambd,
            alpha  = config.alpha,
            t0 = config.t0,
            weight_decay = config.weight_decay
        )
    elif config.opt == 'RMSprop':
        return torch.optim.RMSprop(
            model.parameters(),
            lr = config.lr,
            momentum = config.momentum,
            alpha = config.alpha,
            eps = config.eps,
            centered = config.centered,
            weight_decay = config.weight_decay
        )
    elif config.opt == 'Rprop':
        return torch.optim.Rprop(
            model.parameters(),
            lr = config.lr,
            etas = config.etas,
            step_sizes = config.step_sizes,
        )
    elif config.opt == 'SGD':
        return torch.optim.SGD(
            model.parameters(),
            lr = config.lr,
            momentum = config.momentum,
            weight_decay = config.weight_decay,
            dampening = config.dampening,
            nesterov = config.nesterov
        )
    else: # default opt is SGD
        return torch.optim.SGD(
            model.parameters(),
            lr = 0.01,
            momentum = 0.9,
            weight_decay = 0.05,
        )


def get_scheduler(config, optimizer):
    assert config.sch in ['StepLR', 'MultiStepLR', 'ExponentialLR', 'CosineAnnealingLR', 'ReduceLROnPlateau',
                        'CosineAnnealingWarmRestarts', 'WP_MultiStepLR', 'WP_CosineLR'], 'Unsupported scheduler!'
    if config.sch == 'StepLR':
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size = config.step_size,
            gamma = config.gamma,
            last_epoch = config.last_epoch
        )
    elif config.sch == 'MultiStepLR':
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones = config.milestones,
            gamma = config.gamma,
            last_epoch = config.last_epoch
        )
    elif config.sch == 'ExponentialLR':
        scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer,
            gamma = config.gamma,
            last_epoch = config.last_epoch
        )
    elif config.sch == 'CosineAnnealingLR':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max = config.T_max,
            eta_min = config.eta_min,
            last_epoch = config.last_epoch
        )
    elif config.sch == 'ReduceLROnPlateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 
            mode = config.mode, 
            factor = config.factor, 
            patience = config.patience, 
            threshold = config.threshold, 
            threshold_mode = config.threshold_mode, 
            cooldown = config.cooldown, 
            min_lr = config.min_lr, 
            eps = config.eps
        )
    elif config.sch == 'CosineAnnealingWarmRestarts':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0 = config.T_0,
            T_mult = config.T_mult,
            eta_min = config.eta_min,
            last_epoch = config.last_epoch
        )
    elif config.sch == 'WP_MultiStepLR':
        lr_func = lambda epoch: epoch / config.warm_up_epochs if epoch <= config.warm_up_epochs else config.gamma**len(
                [m for m in config.milestones if m <= epoch])
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_func)
    elif config.sch == 'WP_CosineLR':
        lr_func = lambda epoch: epoch / config.warm_up_epochs if epoch <= config.warm_up_epochs else 0.5 * (
                math.cos((epoch - config.warm_up_epochs) / (config.epochs - config.warm_up_epochs) * math.pi) + 1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_func)

    return scheduler



def save_imgs(img, msk, msk_pred, i, save_path, datasets, threshold=0.5, test_data_name=None):
    img = img.squeeze(0).permute(1,2,0).detach().cpu().numpy()
    img = img / 255. if img.max() > 1.1 else img
    if datasets == 'retinal':
        msk = np.squeeze(msk, axis=0)
        msk_pred = np.squeeze(msk_pred, axis=0)
    else:
        msk = np.where(np.squeeze(msk, axis=0) > 0.5, 1, 0)
        msk_pred = np.where(np.squeeze(msk_pred, axis=0) > threshold, 1, 0) 

    plt.figure(figsize=(7,15))

    plt.subplot(3,1,1)
    plt.imshow(img)
    plt.axis('off')

    plt.subplot(3,1,2)
    plt.imshow(msk, cmap= 'gray')
    plt.axis('off')

    plt.subplot(3,1,3)
    plt.imshow(msk_pred, cmap = 'gray')
    plt.axis('off')

    if test_data_name is not None:
        save_path = save_path + test_data_name + '_'
    plt.savefig(save_path + str(i) +'.png')
    plt.close()
    


class BCELoss(nn.Module):
    def __init__(self):
        super(BCELoss, self).__init__()
        self.bceloss = nn.BCELoss()

    def forward(self, pred, target):
        size = pred.size(0)
        pred_ = pred.view(size, -1)
        target_ = target.view(size, -1)

        return self.bceloss(pred_, target_)


class DiceLoss(nn.Module):
    def __init__(self):
        super(DiceLoss, self).__init__()

    def forward(self, pred, target):
        smooth = 1
        size = pred.size(0)

        pred_ = pred.view(size, -1)
        target_ = target.view(size, -1)
        intersection = pred_ * target_
        dice_score = (2 * intersection.sum(1) + smooth)/(pred_.sum(1) + target_.sum(1) + smooth)
        dice_loss = 1 - dice_score.sum()/size

        return dice_loss


class FocalTverskyLoss(nn.Module):
    """Probability-space Focal-Tversky loss for binary segmentation.

    ``pred`` must already be a probability in [0, 1].  The model returns
    sigmoid probabilities, so applying sigmoid here again would be incorrect.
    ``alpha`` weights false positives and ``beta`` weights false negatives.
    """
    def __init__(self, alpha=0.3, beta=0.7, gamma=4 / 3, smooth=1.0):
        super().__init__()
        if alpha < 0 or beta < 0 or alpha + beta <= 0:
            raise ValueError('alpha and beta must be non-negative with positive sum')
        if gamma <= 0:
            raise ValueError('gamma must be positive')
        if smooth <= 0:
            raise ValueError('smooth must be positive')
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, pred, target):
        if pred.shape != target.shape:
            raise ValueError(
                'FocalTverskyLoss requires pred and target with identical shapes'
            )
        if pred.ndim < 2:
            raise ValueError('FocalTverskyLoss requires batched predictions')

        pred_ = pred.flatten(start_dim=1)
        target_ = target.flatten(start_dim=1)
        true_positive = (pred_ * target_).sum(dim=1)
        false_positive = (pred_ * (1 - target_)).sum(dim=1)
        false_negative = ((1 - pred_) * target_).sum(dim=1)
        tversky = (true_positive + self.smooth) / (
            true_positive
            + self.alpha * false_positive
            + self.beta * false_negative
            + self.smooth
        )
        return (1 - tversky).pow(self.gamma).mean()


class TverskyLoss(FocalTverskyLoss):
    """Probability-space Tversky loss for binary segmentation."""
    def __init__(self, alpha=0.3, beta=0.7, smooth=1.0):
        super().__init__(alpha=alpha, beta=beta, gamma=1.0, smooth=smooth)


class BceDiceLoss(nn.Module):
    def __init__(self, wb=1, wd=1):
        super(BceDiceLoss, self).__init__()
        self.bce = BCELoss()
        self.dice = DiceLoss()
        self.wb = wb
        self.wd = wd

    def forward(self, pred, target):
        bceloss = self.bce(pred, target)
        diceloss = self.dice(pred, target)

        loss = self.wd * diceloss + self.wb * bceloss
        return loss


class HardPixelRankLoss(nn.Module):
    """Pairwise ranking loss over the hardest foreground/background pixels.

    For every image, hard foreground pixels are the K lowest predicted lesion
    probabilities and hard background pixels are the K highest ones.  The
    loss enforces every selected foreground score to exceed every selected
    background score by ``margin``. Optional threshold terms penalize hard
    foreground scores below 0.5 and hard background scores above 0.5.
    """
    def __init__(
            self, k=30, margin=0.3, foreground_threshold_weight=0.0,
            background_threshold_weight=0.0):
        super().__init__()
        if k < 1:
            raise ValueError('Rank-loss K must be at least one')
        if margin < 0:
            raise ValueError('Rank-loss margin must be non-negative')
        if foreground_threshold_weight < 0:
            raise ValueError(
                'foreground_threshold_weight must be non-negative'
            )
        if background_threshold_weight < 0:
            raise ValueError(
                'background_threshold_weight must be non-negative'
            )
        self.k = int(k)
        self.margin = float(margin)
        self.foreground_threshold_weight = float(foreground_threshold_weight)
        self.background_threshold_weight = float(background_threshold_weight)

    def forward(self, probability, target):
        if probability.shape != target.shape:
            raise ValueError(
                'HardPixelRankLoss requires matching prediction and target shapes'
            )
        if probability.ndim < 2:
            raise ValueError(
                'HardPixelRankLoss requires batched predictions'
            )

        scores = probability.flatten(start_dim=1)
        labels = target.flatten(start_dim=1) >= 0.5
        image_losses = []
        for score, label in zip(scores, labels):
            foreground_scores = score[label]
            background_scores = score[~label]
            current_k = min(
                self.k, foreground_scores.numel(), background_scores.numel()
            )
            # Empty foreground/background masks cannot form foreground-vs-
            # background ranking pairs, so omit them from the batch average.
            if current_k == 0:
                continue

            hard_foreground = torch.topk(
                foreground_scores, current_k, largest=False
            ).values
            hard_background = torch.topk(
                background_scores, current_k, largest=True
            ).values
            violations = (
                hard_background[:, None] - hard_foreground[None, :]
                + self.margin
            )
            pair_loss = violations.clamp_min(0).mean()
            # delta_fg = delta_bg = 0: the desired absolute threshold is 0.5.
            # Unlike the pairwise term, these terms calibrate the selected
            # scores with respect to the threshold used for binary DSC.
            foreground_threshold_loss = (0.5 - hard_foreground).clamp_min(0)
            background_threshold_loss = (hard_background - 0.5).clamp_min(0)
            image_losses.append(
                pair_loss
                + self.foreground_threshold_weight
                * foreground_threshold_loss.mean()
                + self.background_threshold_weight
                * background_threshold_loss.mean()
            )

        if not image_losses:
            return probability.new_zeros(())
        return torch.stack(image_losses).mean()


def soft_mask_boundary(mask, radius=1):
    """Return a differentiable morphological boundary map for a binary mask.

    ``mask`` may be either a binary target or a probability map.  Dilation and
    erosion are implemented with max pooling, so gradients can reach a
    prediction map while the same operation produces the target boundary.
    A radius of one yields a compact two-sided contour band, which remains
    visible after the H/2 and H/4 decoder resolutions used by EGA.
    """
    if mask.ndim != 4:
        raise ValueError('soft_mask_boundary expects a BxCxHxW tensor')
    if radius < 1:
        raise ValueError('soft_mask_boundary radius must be at least one')
    kernel_size = 2 * radius + 1
    dilated = F.max_pool2d(mask, kernel_size, stride=1, padding=radius)
    eroded = -F.max_pool2d(-mask, kernel_size, stride=1, padding=radius)
    return (dilated - eroded).clamp_(0, 1)

class BceFocalTverskyLoss(nn.Module):
    """BCE plus Focal-Tversky, both evaluated on sigmoid probabilities."""
    def __init__(self, wb=1, wf=1, alpha=0.3, beta=0.7, gamma=4 / 3):
        super().__init__()
        self.bce = BCELoss()
        self.focal_tversky = FocalTverskyLoss(alpha, beta, gamma)
        self.wb = wb
        self.wf = wf

    def forward(self, pred, target):
        return (
            self.wb * self.bce(pred, target)
            + self.wf * self.focal_tversky(pred, target)
        )


class BceTverskyLoss(nn.Module):
    """BCE plus Tversky, both evaluated on sigmoid probabilities."""
    def __init__(self, wb=1, wt=1, alpha=0.3, beta=0.7):
        super().__init__()
        self.bce = BCELoss()
        self.tversky = TverskyLoss(alpha, beta)
        self.wb = wb
        self.wt = wt

    def forward(self, pred, target):
        return self.wb * self.bce(pred, target) + self.wt * self.tversky(
            pred, target
        )


class BceDiceAreaAdaptiveTverskyLoss(nn.Module):
    """One smooth area-adaptive BCE + Dice + Tversky objective per image.

    Every image uses the same three terms. The ground-truth lesion coverage
    only changes their continuous image weight and the Tversky FP/FN
    trade-off; it never selects a different loss branch. ``area_median`` is
    measured once from the training masks before training begins.
    """
    def __init__(
            self, wb=1.0, wd=1.0, tversky_weight=0.1,
            alpha_small=0.6, alpha_large=0.45, area_median=0.1,
            eta=0.25, tau=0.5, min_weight=0.001, max_weight=3.0,
            smooth=1.0):
        super().__init__()
        if not 0.0 <= alpha_small <= 1.0:
            raise ValueError('alpha_small must be in [0, 1]')
        if not 0.0 <= alpha_large <= 1.0:
            raise ValueError('alpha_large must be in [0, 1]')
        if tversky_weight < 0.0:
            raise ValueError('tversky_weight must be non-negative')
        if not 0.0 < area_median <= 1.0:
            raise ValueError('area_median must be in (0, 1]')
        if eta < 0.0:
            raise ValueError('eta must be non-negative')
        if tau <= 0.0:
            raise ValueError('tau must be positive')
        if not 0.0 < min_weight <= max_weight:
            raise ValueError('Require 0 < min_weight <= max_weight')
        if smooth <= 0.0:
            raise ValueError('smooth must be positive')
        self.wb = wb
        self.wd = wd
        self.tversky_weight = tversky_weight
        self.alpha_small = alpha_small
        self.alpha_large = alpha_large
        self.area_median = float(area_median)
        self.eta = eta
        self.tau = tau
        self.min_weight = min_weight
        self.max_weight = max_weight
        self.smooth = smooth

    def set_area_median(self, area_median):
        """Set the fixed train-split median lesion coverage."""
        if not 0.0 < area_median <= 1.0:
            raise ValueError('area_median must be in (0, 1]')
        self.area_median = float(area_median)

    def forward(self, pred, target):
        if pred.shape != target.shape:
            raise ValueError(
                'BceDiceAreaAdaptiveTverskyLoss requires matching shapes'
            )
        if pred.ndim < 2:
            raise ValueError(
                'BceDiceAreaAdaptiveTverskyLoss requires batched predictions'
            )

        pred_ = pred.flatten(start_dim=1)
        target_ = target.flatten(start_dim=1)
        bce_loss = F.binary_cross_entropy(pred_, target_, reduction='none').mean(1)
        true_positive = (pred_ * target_).sum(dim=1)
        false_positive = (pred_ * (1 - target_)).sum(dim=1)
        false_negative = ((1 - pred_) * target_).sum(dim=1)
        dice_loss = 1.0 - (2.0 * true_positive + self.smooth) / (
            pred_.sum(dim=1) + target_.sum(dim=1) + self.smooth
        )

        # Coverage is binarized exactly as in the existing size-aware losses.
        area = (target_ >= 0.5).to(pred_.dtype).mean(dim=1)
        median = pred_.new_tensor(self.area_median)
        eps = torch.finfo(pred_.dtype).eps
        smallness = torch.sigmoid(
            (torch.log(median + eps) - torch.log(area.clamp_min(eps)))
            / self.tau
        )
        alpha = self.alpha_large + smallness * (
            self.alpha_small - self.alpha_large
        )
        beta = 1.0 - alpha
        tversky_loss = 1.0 - (true_positive + self.smooth) / (
            true_positive + alpha * false_positive + beta * false_negative
            + self.smooth
        )
        image_weight = (median / area.clamp_min(eps)).pow(self.eta).clamp(
            self.min_weight, self.max_weight
        )
        per_image_loss = (
            self.wb * bce_loss
            + self.wd * dice_loss
            + self.tversky_weight * tversky_loss
        )
        return (image_weight * per_image_loss).sum() / image_weight.sum().clamp_min(eps)


class BceContinuousSizeTverskyLoss(nn.Module):
    """Continuously blend Dice and size-adaptive Tversky without a threshold.

    All images share ``BCE + (1-s) * Dice + s * Tversky``. ``s`` is a smooth
    function of lesion coverage relative to the fixed training-set median;
    therefore no image is routed through a hard size threshold. Tversky's
    false-positive coefficient also changes continuously from ``alpha_large``
    to ``alpha_small``.
    """
    def __init__(
            self, wb=1.0, wo=1.0, alpha_small=0.6, alpha_large=0.5,
            area_median=0.1, tau=0.25, smooth=1.0):
        super().__init__()
        if not 0.0 <= alpha_small <= 1.0:
            raise ValueError('alpha_small must be in [0, 1]')
        if not 0.0 <= alpha_large <= 1.0:
            raise ValueError('alpha_large must be in [0, 1]')
        if not 0.0 < area_median <= 1.0:
            raise ValueError('area_median must be in (0, 1]')
        if tau <= 0.0:
            raise ValueError('tau must be positive')
        if smooth <= 0.0:
            raise ValueError('smooth must be positive')
        self.wb = wb
        self.wo = wo
        self.alpha_small = alpha_small
        self.alpha_large = alpha_large
        self.area_median = float(area_median)
        self.tau = tau
        self.smooth = smooth

    def set_area_median(self, area_median):
        if not 0.0 < area_median <= 1.0:
            raise ValueError('area_median must be in (0, 1]')
        self.area_median = float(area_median)

    def forward(self, pred, target):
        if pred.shape != target.shape:
            raise ValueError(
                'BceContinuousSizeTverskyLoss requires matching shapes'
            )
        if pred.ndim < 2:
            raise ValueError(
                'BceContinuousSizeTverskyLoss requires batched predictions'
            )
        pred_ = pred.flatten(start_dim=1)
        target_ = target.flatten(start_dim=1)
        bce_loss = F.binary_cross_entropy(pred_, target_, reduction='none').mean(1)
        true_positive = (pred_ * target_).sum(dim=1)
        false_positive = (pred_ * (1 - target_)).sum(dim=1)
        false_negative = ((1 - pred_) * target_).sum(dim=1)
        dice_loss = 1.0 - (2.0 * true_positive + self.smooth) / (
            pred_.sum(dim=1) + target_.sum(dim=1) + self.smooth
        )
        area = (target_ >= 0.5).to(pred_.dtype).mean(dim=1)
        median = pred_.new_tensor(self.area_median)
        eps = torch.finfo(pred_.dtype).eps
        smallness = torch.sigmoid(
            (torch.log(median + eps) - torch.log(area.clamp_min(eps)))
            / self.tau
        )
        alpha = self.alpha_large + smallness * (
            self.alpha_small - self.alpha_large
        )
        beta = 1.0 - alpha
        tversky_loss = 1.0 - (true_positive + self.smooth) / (
            true_positive + alpha * false_positive + beta * false_negative
            + self.smooth
        )
        overlap_loss = (1.0 - smallness) * dice_loss + smallness * tversky_loss
        return (self.wb * bce_loss + self.wo * overlap_loss).mean()


class BceSizeAwareTverskyLoss(nn.Module):
    """Apply group-balanced BCE plus size-aware Tversky loss."""
    def __init__(
            self, wb=1, wt=1, small_lesion_threshold=0.05,
            small_alpha=0.7, small_beta=0.3, smooth=1.0,
            group_balance=True):
        super().__init__()
        if not 0 < small_lesion_threshold <= 1:
            raise ValueError('small_lesion_threshold must be in (0, 1]')
        if small_alpha < 0 or small_beta < 0 or small_alpha + small_beta <= 0:
            raise ValueError(
                'Tversky alpha and beta must be non-negative with positive sum'
            )
        if smooth <= 0:
            raise ValueError('smooth must be positive')
        self.wb = wb
        self.wt = wt
        self.small_lesion_threshold = small_lesion_threshold
        self.small_alpha = small_alpha
        self.small_beta = small_beta
        self.smooth = smooth
        self.group_balance = group_balance

    def forward(self, pred, target):
        if pred.shape != target.shape:
            raise ValueError(
                'BceSizeAwareTverskyLoss requires pred and target with '
                'identical shapes'
            )
        if pred.ndim < 2:
            raise ValueError(
                'BceSizeAwareTverskyLoss requires batched predictions'
            )

        pred_ = pred.flatten(start_dim=1)
        target_ = target.flatten(start_dim=1)
        bce_loss = F.binary_cross_entropy(
            pred_, target_, reduction='none'
        ).mean(dim=1)
        true_positive = (pred_ * target_).sum(dim=1)
        false_positive = (pred_ * (1 - target_)).sum(dim=1)
        false_negative = ((1 - pred_) * target_).sum(dim=1)
        lesion_ratio = (target_ >= 0.5).to(pred_.dtype).mean(dim=1)
        is_small_lesion = lesion_ratio < self.small_lesion_threshold
        tversky_loss = 1.0 - (true_positive + self.smooth) / (
            true_positive
            + self.small_alpha * false_positive
            + self.small_beta * false_negative
            + self.smooth
        )
        dice_loss = 1.0 - (2.0 * true_positive + self.smooth) / (
            pred_.sum(dim=1) + target_.sum(dim=1) + self.smooth
        )
        overlap_loss = torch.where(is_small_lesion, tversky_loss, dice_loss)
        per_image_loss = self.wb * bce_loss + self.wt * overlap_loss
        if not self.group_balance:
            return per_image_loss.mean()

        small_weight = is_small_lesion.to(per_image_loss.dtype)
        large_weight = 1.0 - small_weight
        small_loss = (per_image_loss * small_weight).sum() / (
            small_weight.sum().clamp_min(1.0)
        )
        large_loss = (per_image_loss * large_weight).sum() / (
            large_weight.sum().clamp_min(1.0)
        )
        has_both_groups = (small_weight.sum() > 0) & (
            large_weight.sum() > 0
        )
        group_balanced_loss = 0.5 * (small_loss + large_loss)
        return torch.where(
            has_both_groups, group_balanced_loss, per_image_loss.mean()
        )


class BceBlendedSmallTverskyLoss(nn.Module):
    """Blend Dice and Tversky only for small lesions, without group balance."""
    def __init__(
            self, wb=1, wo=1, small_lesion_threshold=0.05,
            small_alpha=0.6, tversky_weight=0.25, smooth=1.0):
        super().__init__()
        if not 0 < small_lesion_threshold <= 1:
            raise ValueError('small_lesion_threshold must be in (0, 1]')
        if not 0 <= small_alpha <= 1:
            raise ValueError('small_alpha must be in [0, 1]')
        if not 0 <= tversky_weight <= 1:
            raise ValueError('tversky_weight must be in [0, 1]')
        if smooth <= 0:
            raise ValueError('smooth must be positive')
        self.wb = wb
        self.wo = wo
        self.small_lesion_threshold = small_lesion_threshold
        self.small_alpha = small_alpha
        self.small_beta = 1.0 - small_alpha
        self.tversky_weight = tversky_weight
        self.smooth = smooth

    def forward(self, pred, target):
        if pred.shape != target.shape:
            raise ValueError(
                'BceBlendedSmallTverskyLoss requires pred and target with '
                'identical shapes'
            )
        if pred.ndim < 2:
            raise ValueError(
                'BceBlendedSmallTverskyLoss requires batched predictions'
            )

        pred_ = pred.flatten(start_dim=1)
        target_ = target.flatten(start_dim=1)
        bce_loss = F.binary_cross_entropy(
            pred_, target_, reduction='none'
        ).mean(dim=1)
        true_positive = (pred_ * target_).sum(dim=1)
        false_positive = (pred_ * (1 - target_)).sum(dim=1)
        false_negative = ((1 - pred_) * target_).sum(dim=1)
        dice_loss = 1.0 - (2.0 * true_positive + self.smooth) / (
            pred_.sum(dim=1) + target_.sum(dim=1) + self.smooth
        )
        tversky_loss = 1.0 - (true_positive + self.smooth) / (
            true_positive
            + self.small_alpha * false_positive
            + self.small_beta * false_negative
            + self.smooth
        )
        is_small_lesion = (
            (target_ >= 0.5).to(pred_.dtype).mean(dim=1)
            < self.small_lesion_threshold
        )
        blended_overlap_loss = (
            (1.0 - self.tversky_weight) * dice_loss
            + self.tversky_weight * tversky_loss
        )
        overlap_loss = torch.where(
            is_small_lesion, blended_overlap_loss, dice_loss
        )
        return (self.wb * bce_loss + self.wo * overlap_loss).mean()


class BceFourGroupTverskyLoss(nn.Module):
    """Apply size-specific Tversky penalties using train-set quartiles."""
    def __init__(
            self, wb=1, wt=1, first_lesion_threshold=3386 / 65536,
            second_lesion_threshold=9047 / 65536,
            third_lesion_threshold=20875 / 65536, first_alpha=0.6,
            second_alpha=0.55, fourth_alpha=0.45, smooth=1.0):
        super().__init__()
        if not (0 < first_lesion_threshold < second_lesion_threshold
                < third_lesion_threshold < 1):
            raise ValueError(
                'Lesion thresholds must satisfy 0 < first < second < third < 1'
            )
        if smooth <= 0:
            raise ValueError('smooth must be positive')
        for alpha in (first_alpha, second_alpha, fourth_alpha):
            if alpha is not None and not 0 <= alpha <= 1:
                raise ValueError('Tversky alpha values must be in [0, 1]')
        self.wb = wb
        self.wt = wt
        self.first_lesion_threshold = first_lesion_threshold
        self.second_lesion_threshold = second_lesion_threshold
        self.third_lesion_threshold = third_lesion_threshold
        self.first_alpha = first_alpha
        self.second_alpha = second_alpha
        self.fourth_alpha = fourth_alpha
        self.smooth = smooth

    def forward(self, pred, target):
        if pred.shape != target.shape:
            raise ValueError(
                'BceFourGroupTverskyLoss requires pred and target with '
                'identical shapes'
            )
        if pred.ndim < 2:
            raise ValueError(
                'BceFourGroupTverskyLoss requires batched predictions'
            )

        pred_ = pred.flatten(start_dim=1)
        target_ = target.flatten(start_dim=1)
        bce_loss = F.binary_cross_entropy(
            pred_, target_, reduction='none'
        ).mean(dim=1)
        true_positive = (pred_ * target_).sum(dim=1)
        false_positive = (pred_ * (1 - target_)).sum(dim=1)
        false_negative = ((1 - pred_) * target_).sum(dim=1)
        lesion_ratio = (target_ >= 0.5).to(pred_.dtype).mean(dim=1)

        def tversky_loss(alpha):
            beta = 1.0 - alpha
            return 1.0 - (true_positive + self.smooth) / (
                true_positive
                + alpha * false_positive
                + beta * false_negative
                + self.smooth
            )

        dice_loss = 1.0 - (2.0 * true_positive + self.smooth) / (
            pred_.sum(dim=1) + target_.sum(dim=1) + self.smooth
        )
        first_group_loss = tversky_loss(alpha=self.first_alpha)
        second_group_loss = (
            dice_loss if self.second_alpha is None
            else tversky_loss(alpha=self.second_alpha)
        )
        fourth_group_loss = tversky_loss(alpha=self.fourth_alpha)
        overlap_loss = torch.where(
            lesion_ratio < self.first_lesion_threshold,
            first_group_loss,
            torch.where(
                lesion_ratio < self.second_lesion_threshold,
                second_group_loss,
                torch.where(
                    lesion_ratio < self.third_lesion_threshold,
                    dice_loss,
                    fourth_group_loss,
                ),
            ),
        )
        per_image_loss = self.wb * bce_loss + self.wt * overlap_loss
        return per_image_loss.mean()


class BceExtremeSizeTverskyLoss(nn.Module):
    """Use Tversky for small and large lesions, Dice in between."""
    def __init__(
            self, wb=1, wt=1, small_lesion_threshold=0.10,
            large_lesion_threshold=0.50, small_alpha=0.6,
            large_alpha=0.4, smooth=1.0):
        super().__init__()
        if not 0 < small_lesion_threshold < large_lesion_threshold <= 1:
            raise ValueError(
                'Lesion thresholds must satisfy 0 < small < large <= 1'
            )
        if not 0 <= small_alpha <= 1 or not 0 <= large_alpha <= 1:
            raise ValueError('Tversky alpha values must be in [0, 1]')
        if smooth <= 0:
            raise ValueError('smooth must be positive')
        self.wb = wb
        self.wt = wt
        self.small_lesion_threshold = small_lesion_threshold
        self.large_lesion_threshold = large_lesion_threshold
        self.small_alpha = small_alpha
        self.small_beta = 1.0 - small_alpha
        self.large_alpha = large_alpha
        self.large_beta = 1.0 - large_alpha
        self.smooth = smooth

    def forward(self, pred, target):
        if pred.shape != target.shape:
            raise ValueError(
                'BceExtremeSizeTverskyLoss requires pred and target with '
                'identical shapes'
            )
        if pred.ndim < 2:
            raise ValueError(
                'BceExtremeSizeTverskyLoss requires batched predictions'
            )

        pred_ = pred.flatten(start_dim=1)
        target_ = target.flatten(start_dim=1)
        bce_loss = F.binary_cross_entropy(
            pred_, target_, reduction='none'
        ).mean(dim=1)
        true_positive = (pred_ * target_).sum(dim=1)
        false_positive = (pred_ * (1 - target_)).sum(dim=1)
        false_negative = ((1 - pred_) * target_).sum(dim=1)
        lesion_ratio = (target_ >= 0.5).to(pred_.dtype).mean(dim=1)

        def tversky_loss(alpha, beta):
            return 1.0 - (true_positive + self.smooth) / (
                true_positive
                + alpha * false_positive
                + beta * false_negative
                + self.smooth
            )

        small_tversky_loss = tversky_loss(
            self.small_alpha, self.small_beta
        )
        large_tversky_loss = tversky_loss(
            self.large_alpha, self.large_beta
        )
        dice_loss = 1.0 - (2.0 * true_positive + self.smooth) / (
            pred_.sum(dim=1) + target_.sum(dim=1) + self.smooth
        )
        is_small_lesion = lesion_ratio < self.small_lesion_threshold
        is_large_lesion = lesion_ratio >= self.large_lesion_threshold
        overlap_loss = torch.where(
            is_small_lesion,
            small_tversky_loss,
            torch.where(is_large_lesion, large_tversky_loss, dice_loss),
        )
        per_image_loss = self.wb * bce_loss + self.wt * overlap_loss
        return per_image_loss.mean()


class GT_BceDiceLoss(nn.Module):
    def __init__(
            self, wb=1, wd=1, boundary_weight=0.0, boundary_radius=1,
            rank_weight=0.0, rank_k=30, rank_margin=0.3,
            rank_foreground_threshold_weight=0.0,
            rank_background_threshold_weight=0.0):
        super(GT_BceDiceLoss, self).__init__()
        if boundary_weight < 0:
            raise ValueError('boundary_weight must be non-negative')
        if rank_weight < 0:
            raise ValueError('rank_weight must be non-negative')
        self.bcedice = BceDiceLoss(wb, wd)
        self.boundary_weight = boundary_weight
        self.boundary_radius = boundary_radius
        self.rank_weight = rank_weight
        self.rank_loss = HardPixelRankLoss(
            k=rank_k,
            margin=rank_margin,
            foreground_threshold_weight=rank_foreground_threshold_weight,
            background_threshold_weight=rank_background_threshold_weight,
        )

    def forward(self, gt_pre, out, target):
        bcediceloss = self.bcedice(out, target)
        gt_pre5, gt_pre4, gt_pre3, gt_pre2, gt_pre1 = gt_pre
        gt_loss = self.bcedice(gt_pre5, target) * 0.1 + self.bcedice(gt_pre4, target) * 0.2 + self.bcedice(gt_pre3, target) * 0.3 + self.bcedice(gt_pre2, target) * 0.4 + self.bcedice(gt_pre1, target) * 0.5
        final_rank_loss = (
            self.rank_loss(out, target)
            if self.rank_weight > 0.0 else out.new_zeros(())
        )
        main_loss = bcediceloss + gt_loss + self.rank_weight * final_rank_loss
        if self.boundary_weight == 0:
            return main_loss

        # EGA uses only E1/E2 (the H/2 and H/4 skip levels).  Apply boundary
        # supervision to their matching shallow decoder predictions only:
        # gt_pre1 and gt_pre2 are already resized to the target resolution.
        target_boundary = soft_mask_boundary(target, self.boundary_radius)
        boundary_loss = (
            0.6 * self.bcedice(
                soft_mask_boundary(gt_pre1, self.boundary_radius), target_boundary
            )
            + 0.4 * self.bcedice(
                soft_mask_boundary(gt_pre2, self.boundary_radius), target_boundary
            )
        )
        return main_loss + self.boundary_weight * boundary_loss


class GT_BceFocalTverskyLoss(nn.Module):
    """Apply BCE + Focal-Tversky to the main and all deep-supervision heads."""
    def __init__(
            self, wb=1, wf=1, alpha=0.3, beta=0.7, gamma=4 / 3,
            boundary_weight=0.0, boundary_radius=1):
        super().__init__()
        if boundary_weight < 0:
            raise ValueError('boundary_weight must be non-negative')
        self.bce_focal_tversky = BceFocalTverskyLoss(
            wb=wb, wf=wf, alpha=alpha, beta=beta, gamma=gamma,
        )
        # Keep the boundary objective comparable with the default criterion:
        # BCE + Dice is less brittle than Focal-Tversky on a thin contour.
        self.boundary_bcedice = BceDiceLoss(wb=1, wd=1)
        self.boundary_weight = boundary_weight
        self.boundary_radius = boundary_radius
        self.deep_supervision_weights = (0.1, 0.2, 0.3, 0.4, 0.5)

    def forward(self, gt_pre, out, target):
        if len(gt_pre) != len(self.deep_supervision_weights):
            raise ValueError(
                'GT_BceFocalTverskyLoss expects five deep-supervision heads'
            )
        loss = self.bce_focal_tversky(out, target)
        for weight, prediction in zip(self.deep_supervision_weights, gt_pre):
            loss = loss + weight * self.bce_focal_tversky(prediction, target)
        if self.boundary_weight:
            # See GT_BceDiceLoss: these are precisely the E1/E2 predictions.
            gt_pre2, gt_pre1 = gt_pre[-2:]
            target_boundary = soft_mask_boundary(target, self.boundary_radius)
            boundary_loss = (
                0.6 * self.boundary_bcedice(
                    soft_mask_boundary(gt_pre1, self.boundary_radius), target_boundary
                )
                + 0.4 * self.boundary_bcedice(
                    soft_mask_boundary(gt_pre2, self.boundary_radius), target_boundary
                )
            )
            loss = loss + self.boundary_weight * boundary_loss
        return loss


class GT_BceTverskyLoss(nn.Module):
    """Apply BCE + Tversky to the main and all deep-supervision heads."""
    def __init__(
            self, wb=1, wt=1, alpha=0.3, beta=0.7,
            boundary_weight=0.0, boundary_radius=1):
        super().__init__()
        if boundary_weight < 0:
            raise ValueError('boundary_weight must be non-negative')
        self.bce_tversky = BceTverskyLoss(
            wb=wb, wt=wt, alpha=alpha, beta=beta,
        )
        self.boundary_bcedice = BceDiceLoss(wb=1, wd=1)
        self.boundary_weight = boundary_weight
        self.boundary_radius = boundary_radius
        self.deep_supervision_weights = (0.1, 0.2, 0.3, 0.4, 0.5)

    def forward(self, gt_pre, out, target):
        if len(gt_pre) != len(self.deep_supervision_weights):
            raise ValueError(
                'GT_BceTverskyLoss expects five deep-supervision heads'
            )
        loss = self.bce_tversky(out, target)
        for weight, prediction in zip(self.deep_supervision_weights, gt_pre):
            loss = loss + weight * self.bce_tversky(prediction, target)
        if self.boundary_weight:
            gt_pre2, gt_pre1 = gt_pre[-2:]
            target_boundary = soft_mask_boundary(target, self.boundary_radius)
            boundary_loss = (
                0.6 * self.boundary_bcedice(
                    soft_mask_boundary(gt_pre1, self.boundary_radius), target_boundary
                )
                + 0.4 * self.boundary_bcedice(
                    soft_mask_boundary(gt_pre2, self.boundary_radius), target_boundary
                )
            )
            loss = loss + self.boundary_weight * boundary_loss
        return loss


class GT_BceDiceAreaAdaptiveTverskyLoss(nn.Module):
    """Apply the area-adaptive criterion to the output and five DS heads."""
    def __init__(
            self, wb=1.0, wd=1.0, tversky_weight=0.1,
            alpha_small=0.6, alpha_large=0.45, area_median=0.1,
            eta=0.25, tau=0.5, min_weight=0.001, max_weight=3.0,
            boundary_weight=0.0, boundary_radius=1):
        super().__init__()
        if boundary_weight < 0:
            raise ValueError('boundary_weight must be non-negative')
        self.bce_dice_area_adaptive_tversky = BceDiceAreaAdaptiveTverskyLoss(
            wb=wb,
            wd=wd,
            tversky_weight=tversky_weight,
            alpha_small=alpha_small,
            alpha_large=alpha_large,
            area_median=area_median,
            eta=eta,
            tau=tau,
            min_weight=min_weight,
            max_weight=max_weight,
        )
        self.boundary_bcedice = BceDiceLoss(wb=1, wd=1)
        self.boundary_weight = boundary_weight
        self.boundary_radius = boundary_radius
        self.deep_supervision_weights = (0.1, 0.2, 0.3, 0.4, 0.5)

    def set_area_median(self, area_median):
        self.bce_dice_area_adaptive_tversky.set_area_median(area_median)

    def forward(self, gt_pre, out, target):
        if len(gt_pre) != len(self.deep_supervision_weights):
            raise ValueError(
                'GT_BceDiceAreaAdaptiveTverskyLoss expects five '
                'deep-supervision heads'
            )
        loss = self.bce_dice_area_adaptive_tversky(out, target)
        for weight, prediction in zip(self.deep_supervision_weights, gt_pre):
            loss = loss + weight * self.bce_dice_area_adaptive_tversky(
                prediction, target
            )
        if self.boundary_weight:
            gt_pre2, gt_pre1 = gt_pre[-2:]
            target_boundary = soft_mask_boundary(target, self.boundary_radius)
            boundary_loss = (
                0.6 * self.boundary_bcedice(
                    soft_mask_boundary(gt_pre1, self.boundary_radius), target_boundary
                )
                + 0.4 * self.boundary_bcedice(
                    soft_mask_boundary(gt_pre2, self.boundary_radius), target_boundary
                )
            )
            loss = loss + self.boundary_weight * boundary_loss
        return loss


class GT_BceContinuousSizeTverskyLoss(nn.Module):
    """Apply continuous-size BCE + Dice/Tversky to output and DS heads."""
    def __init__(
            self, wb=1.0, wo=1.0, alpha_small=0.6, alpha_large=0.5,
            area_median=0.1, tau=0.25, boundary_weight=0.0,
            boundary_radius=1):
        super().__init__()
        if boundary_weight < 0:
            raise ValueError('boundary_weight must be non-negative')
        self.bce_continuous_size_tversky = BceContinuousSizeTverskyLoss(
            wb=wb,
            wo=wo,
            alpha_small=alpha_small,
            alpha_large=alpha_large,
            area_median=area_median,
            tau=tau,
        )
        self.boundary_bcedice = BceDiceLoss(wb=1, wd=1)
        self.boundary_weight = boundary_weight
        self.boundary_radius = boundary_radius
        self.deep_supervision_weights = (0.1, 0.2, 0.3, 0.4, 0.5)

    def set_area_median(self, area_median):
        self.bce_continuous_size_tversky.set_area_median(area_median)

    def forward(self, gt_pre, out, target):
        if len(gt_pre) != len(self.deep_supervision_weights):
            raise ValueError(
                'GT_BceContinuousSizeTverskyLoss expects five '
                'deep-supervision heads'
            )
        loss = self.bce_continuous_size_tversky(out, target)
        for weight, prediction in zip(self.deep_supervision_weights, gt_pre):
            loss = loss + weight * self.bce_continuous_size_tversky(
                prediction, target
            )
        if self.boundary_weight:
            gt_pre2, gt_pre1 = gt_pre[-2:]
            target_boundary = soft_mask_boundary(target, self.boundary_radius)
            boundary_loss = (
                0.6 * self.boundary_bcedice(
                    soft_mask_boundary(gt_pre1, self.boundary_radius), target_boundary
                )
                + 0.4 * self.boundary_bcedice(
                    soft_mask_boundary(gt_pre2, self.boundary_radius), target_boundary
                )
            )
            loss = loss + self.boundary_weight * boundary_loss
        return loss


class GT_BceSizeAwareTverskyLoss(nn.Module):
    """Apply group-balanced BCE plus size-aware Tversky at every stage."""
    def __init__(
            self, wb=1, wt=1, small_lesion_threshold=0.05,
            small_alpha=0.7, small_beta=0.3,
            boundary_weight=0.0, boundary_radius=1, group_balance=True):
        super().__init__()
        if boundary_weight < 0:
            raise ValueError('boundary_weight must be non-negative')
        self.bce_size_aware_tversky = BceSizeAwareTverskyLoss(
            wb=wb,
            wt=wt,
            small_lesion_threshold=small_lesion_threshold,
            small_alpha=small_alpha,
            small_beta=small_beta,
            group_balance=group_balance,
        )
        self.boundary_bcedice = BceDiceLoss(wb=1, wd=1)
        self.boundary_weight = boundary_weight
        self.boundary_radius = boundary_radius
        self.deep_supervision_weights = (0.1, 0.2, 0.3, 0.4, 0.5)

    def forward(self, gt_pre, out, target):
        if len(gt_pre) != len(self.deep_supervision_weights):
            raise ValueError(
                'GT_BceSizeAwareTverskyLoss expects five '
                'deep-supervision heads'
            )
        loss = self.bce_size_aware_tversky(out, target)
        for weight, prediction in zip(self.deep_supervision_weights, gt_pre):
            loss = loss + weight * self.bce_size_aware_tversky(
                prediction, target
            )
        if self.boundary_weight:
            gt_pre2, gt_pre1 = gt_pre[-2:]
            target_boundary = soft_mask_boundary(target, self.boundary_radius)
            boundary_loss = (
                0.6 * self.boundary_bcedice(
                    soft_mask_boundary(gt_pre1, self.boundary_radius), target_boundary
                )
                + 0.4 * self.boundary_bcedice(
                    soft_mask_boundary(gt_pre2, self.boundary_radius), target_boundary
                )
            )
            loss = loss + self.boundary_weight * boundary_loss
        return loss


class GT_BceBlendedSmallTverskyLoss(nn.Module):
    """Apply the small-lesion blend to the output and deep-supervision heads."""
    def __init__(
            self, wb=1, wo=1, small_lesion_threshold=0.05,
            small_alpha=0.6, tversky_weight=0.25,
            boundary_weight=0.0, boundary_radius=1):
        super().__init__()
        if boundary_weight < 0:
            raise ValueError('boundary_weight must be non-negative')
        self.bce_blended_small_tversky = BceBlendedSmallTverskyLoss(
            wb=wb,
            wo=wo,
            small_lesion_threshold=small_lesion_threshold,
            small_alpha=small_alpha,
            tversky_weight=tversky_weight,
        )
        self.boundary_bcedice = BceDiceLoss(wb=1, wd=1)
        self.boundary_weight = boundary_weight
        self.boundary_radius = boundary_radius
        self.deep_supervision_weights = (0.1, 0.2, 0.3, 0.4, 0.5)

    def forward(self, gt_pre, out, target):
        if len(gt_pre) != len(self.deep_supervision_weights):
            raise ValueError(
                'GT_BceBlendedSmallTverskyLoss expects five '
                'deep-supervision heads'
            )
        loss = self.bce_blended_small_tversky(out, target)
        for weight, prediction in zip(self.deep_supervision_weights, gt_pre):
            loss = loss + weight * self.bce_blended_small_tversky(
                prediction, target
            )
        if self.boundary_weight:
            gt_pre2, gt_pre1 = gt_pre[-2:]
            target_boundary = soft_mask_boundary(target, self.boundary_radius)
            boundary_loss = (
                0.6 * self.boundary_bcedice(
                    soft_mask_boundary(gt_pre1, self.boundary_radius), target_boundary
                )
                + 0.4 * self.boundary_bcedice(
                    soft_mask_boundary(gt_pre2, self.boundary_radius), target_boundary
                )
            )
            loss = loss + self.boundary_weight * boundary_loss
        return loss


class GT_BceFourGroupTverskyLoss(nn.Module):
    """Apply the four-group loss to the output and deep-supervision heads."""
    def __init__(
            self, wb=1, wt=1, first_alpha=0.6, second_alpha=0.55,
            fourth_alpha=0.45, boundary_weight=0.0, boundary_radius=1):
        super().__init__()
        if boundary_weight < 0:
            raise ValueError('boundary_weight must be non-negative')
        self.bce_four_group_tversky = BceFourGroupTverskyLoss(
            wb=wb,
            wt=wt,
            first_alpha=first_alpha,
            second_alpha=second_alpha,
            fourth_alpha=fourth_alpha,
        )
        self.boundary_bcedice = BceDiceLoss(wb=1, wd=1)
        self.boundary_weight = boundary_weight
        self.boundary_radius = boundary_radius
        self.deep_supervision_weights = (0.1, 0.2, 0.3, 0.4, 0.5)

    def forward(self, gt_pre, out, target):
        if len(gt_pre) != len(self.deep_supervision_weights):
            raise ValueError(
                'GT_BceFourGroupTverskyLoss expects five '
                'deep-supervision heads'
            )
        loss = self.bce_four_group_tversky(out, target)
        for weight, prediction in zip(self.deep_supervision_weights, gt_pre):
            loss = loss + weight * self.bce_four_group_tversky(
                prediction, target
            )
        if self.boundary_weight:
            gt_pre2, gt_pre1 = gt_pre[-2:]
            target_boundary = soft_mask_boundary(target, self.boundary_radius)
            boundary_loss = (
                0.6 * self.boundary_bcedice(
                    soft_mask_boundary(gt_pre1, self.boundary_radius), target_boundary
                )
                + 0.4 * self.boundary_bcedice(
                    soft_mask_boundary(gt_pre2, self.boundary_radius), target_boundary
                )
            )
            loss = loss + self.boundary_weight * boundary_loss
        return loss


class GT_BceExtremeSizeTverskyLoss(nn.Module):
    """Apply the extreme-size loss to the output and deep-supervision heads."""
    def __init__(self, wb=1, wt=1, boundary_weight=0.0, boundary_radius=1):
        super().__init__()
        if boundary_weight < 0:
            raise ValueError('boundary_weight must be non-negative')
        self.bce_extreme_size_tversky = BceExtremeSizeTverskyLoss(wb=wb, wt=wt)
        self.boundary_bcedice = BceDiceLoss(wb=1, wd=1)
        self.boundary_weight = boundary_weight
        self.boundary_radius = boundary_radius
        self.deep_supervision_weights = (0.1, 0.2, 0.3, 0.4, 0.5)

    def forward(self, gt_pre, out, target):
        if len(gt_pre) != len(self.deep_supervision_weights):
            raise ValueError(
                'GT_BceExtremeSizeTverskyLoss expects five '
                'deep-supervision heads'
            )
        loss = self.bce_extreme_size_tversky(out, target)
        for weight, prediction in zip(self.deep_supervision_weights, gt_pre):
            loss = loss + weight * self.bce_extreme_size_tversky(
                prediction, target
            )
        if self.boundary_weight:
            gt_pre2, gt_pre1 = gt_pre[-2:]
            target_boundary = soft_mask_boundary(target, self.boundary_radius)
            boundary_loss = (
                0.6 * self.boundary_bcedice(
                    soft_mask_boundary(gt_pre1, self.boundary_radius), target_boundary
                )
                + 0.4 * self.boundary_bcedice(
                    soft_mask_boundary(gt_pre2, self.boundary_radius), target_boundary
                )
            )
            loss = loss + self.boundary_weight * boundary_loss
        return loss



class myToTensor:
    def __init__(self):
        pass
    def __call__(self, data):
        image, mask = data
        return torch.tensor(image).permute(2,0,1), torch.tensor(mask).permute(2,0,1)
       

class myResize:
    def __init__(self, size_h=256, size_w=256):
        self.size_h = size_h
        self.size_w = size_w
    def __call__(self, data):
        image, mask = data
        return TF.resize(image, [self.size_h, self.size_w]), TF.resize(mask, [self.size_h, self.size_w])
       

class myRandomHorizontalFlip:
    def __init__(self, p=0.5):
        self.p = p
    def __call__(self, data):
        image, mask = data
        if random.random() < self.p: return TF.hflip(image), TF.hflip(mask)
        else: return image, mask
            

class myRandomVerticalFlip:
    def __init__(self, p=0.5):
        self.p = p
    def __call__(self, data):
        image, mask = data
        if random.random() < self.p: return TF.vflip(image), TF.vflip(mask)
        else: return image, mask


class myRandomRotation:
    """Apply a paired random rotation, sampling a new angle per image."""

    def __init__(self, p=0.5, degree=(0.0, 360.0)):
        if not 0.0 <= p <= 1.0:
            raise ValueError('Rotation probability must be in [0, 1]')
        if len(degree) != 2 or degree[0] > degree[1]:
            raise ValueError('Rotation degree must be an ordered (min, max) pair')
        self.degree = (float(degree[0]), float(degree[1]))
        self.p = p

    def __call__(self, data):
        image, mask = data
        if random.random() >= self.p:
            return image, mask

        # Sampling here, rather than in __init__, gives each augmented image
        # an independent angle while keeping image and mask aligned.
        angle = random.uniform(*self.degree)
        return TF.rotate(image, angle), TF.rotate(mask, angle)


class myNormalize:
    def __init__(self, data_name, train=True):
        if data_name == 'isic18':
            if train:
                self.mean = 157.561
                self.std = 26.706
            else:
                self.mean = 149.034
                self.std = 32.022
        elif data_name == 'isic17':
            if train:
                self.mean = 159.922
                self.std = 28.871
            else:
                self.mean = 148.429
                self.std = 25.748
        elif data_name == 'isic18_82':
            if train:
                self.mean = 156.2899
                self.std = 26.5457
            else:
                self.mean = 149.8485
                self.std = 35.3346
            
    def __call__(self, data):
        img, msk = data
        img_normalized = (img-self.mean)/self.std
        img_normalized = ((img_normalized - np.min(img_normalized)) 
                            / (np.max(img_normalized)-np.min(img_normalized))) * 255.
        return img_normalized, msk
