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
    # Fail fast if a CUDA operation has no deterministic implementation.
    torch.use_deterministic_algorithms(True, warn_only=False)
    # Avoid hardware-dependent TF32 execution paths during reproducibility runs.
    torch.backends.cuda.matmul.allow_tf32 = False
    cudnn.allow_tf32 = False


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


class TverskyLoss(nn.Module):
    """Overlap loss with independently weighted false positives and negatives.

    ``alpha`` weights false positives and ``beta`` weights false negatives.
    With ``alpha == beta == 0.5`` it has the same FP/FN balance as Dice.
    The model produces probabilities, not
    logits, so this loss deliberately operates on probabilities.
    """

    def __init__(self, alpha=0.5, beta=0.5, smooth=1.0):
        super().__init__()
        if alpha < 0 or beta < 0:
            raise ValueError('Tversky alpha and beta must be non-negative')
        if alpha + beta == 0:
            raise ValueError('At least one Tversky weight must be positive')
        if smooth <= 0:
            raise ValueError('Tversky smooth must be positive')
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, pred, target):
        size = pred.size(0)
        pred_ = pred.reshape(size, -1)
        target_ = target.reshape(size, -1)

        true_positive = (pred_ * target_).sum(dim=1)
        false_positive = (pred_ * (1 - target_)).sum(dim=1)
        false_negative = ((1 - pred_) * target_).sum(dim=1)
        tversky = (true_positive + self.smooth) / (
            true_positive
            + self.alpha * false_positive
            + self.beta * false_negative
            + self.smooth
        )
        return 1 - tversky.mean()


class FocalTverskyLoss(TverskyLoss):
    """Tversky loss that emphasizes samples with low Tversky overlap."""

    def __init__(self, alpha=0.5, beta=0.5, gamma=1.33, smooth=1.0):
        super().__init__(alpha=alpha, beta=beta, smooth=smooth)
        if gamma <= 0:
            raise ValueError('Focal Tversky gamma must be positive')
        self.gamma = gamma

    def forward(self, pred, target):
        size = pred.size(0)
        pred_ = pred.reshape(size, -1)
        target_ = target.reshape(size, -1)

        true_positive = (pred_ * target_).sum(dim=1)
        false_positive = (pred_ * (1 - target_)).sum(dim=1)
        false_negative = ((1 - pred_) * target_).sum(dim=1)
        tversky = (true_positive + self.smooth) / (
            true_positive
            + self.alpha * false_positive
            + self.beta * false_negative
            + self.smooth
        )
        return torch.pow(1 - tversky, self.gamma).mean()


class BceTverskyLoss(nn.Module):
    """The current BCE term combined with Tversky or Focal Tversky loss."""

    def __init__(
        self, wb=1, wt=1, alpha=0.5, beta=0.5, gamma=None,
    ):
        super().__init__()
        self.bce = BCELoss()
        self.tversky = (
            TverskyLoss(alpha=alpha, beta=beta)
            if gamma is None
            else FocalTverskyLoss(alpha=alpha, beta=beta, gamma=gamma)
        )
        self.wb = wb
        self.wt = wt

    def forward(self, pred, target):
        return self.wb * self.bce(pred, target) + self.wt * self.tversky(pred, target)
    

class GT_BceDiceLoss(nn.Module):
    def __init__(self, wb=1, wd=1):
        super(GT_BceDiceLoss, self).__init__()
        self.bcedice = BceDiceLoss(wb, wd)

    def forward(self, gt_pre, out, target):
        bcediceloss = self.bcedice(out, target)
        gt_pre5, gt_pre4, gt_pre3, gt_pre2, gt_pre1 = gt_pre
        gt_loss = self.bcedice(gt_pre5, target) * 0.1 + self.bcedice(gt_pre4, target) * 0.2 + self.bcedice(gt_pre3, target) * 0.3 + self.bcedice(gt_pre2, target) * 0.4 + self.bcedice(gt_pre1, target) * 0.5
        return bcediceloss + gt_loss


class BoundaryLoss(nn.Module):
    """Kervadec et al.'s signed-distance Boundary Loss for binary masks.

    The network produces foreground probabilities.  For a ground-truth region
    ``G``, the loss is the mean of ``phi_G * p`` where ``phi_G`` is negative
    inside G and positive outside it (Eq. 5 in arXiv:1812.07032).  Distance
    maps are derived only from the target, so this CPU preprocessing is outside
    autograd; gradients still flow normally through ``prediction``.
    """

    def __init__(self):
        super().__init__()

    @staticmethod
    def _signed_distance_maps(target):
        try:
            from scipy.ndimage import distance_transform_edt
        except ImportError as error:
            raise ImportError(
                'BoundaryLoss requires SciPy. Install scipy to enable '
                'boundary_loss_enabled.'
            ) from error

        masks = target.detach().to(device='cpu', dtype=torch.float32).numpy()
        distance_maps = np.zeros_like(masks, dtype=np.float32)
        for batch_index, mask in enumerate(masks[:, 0]):
            foreground = mask >= 0.5
            # ISIC samples may have no lesion.  The paper's foreground loss is
            # then undefined; use zero so the original regional objective alone
            # trains that sample, rather than manufacturing a false contour.
            if not foreground.any() or foreground.all():
                continue
            background = ~foreground
            distance_maps[batch_index, 0] = (
                distance_transform_edt(background) * background
                - (distance_transform_edt(foreground) - 1.0) * foreground
            )
        return torch.from_numpy(distance_maps).to(
            device=target.device, dtype=target.dtype
        )

    def forward(self, prediction, target):
        if prediction.shape != target.shape:
            raise ValueError(
                'BoundaryLoss prediction and target must have identical shapes, '
                f'got {tuple(prediction.shape)} and {tuple(target.shape)}'
            )
        if prediction.ndim != 4 or prediction.shape[1] != 1:
            raise ValueError(
                'BoundaryLoss expects binary tensors shaped (B, 1, H, W)'
            )
        distance_maps = self._signed_distance_maps(target)
        return (prediction * distance_maps).mean()


class GT_BceDiceBoundaryLoss(nn.Module):
    """Keep EGE-UNet's BCE+Dice/deep supervision and add Boundary Loss.

    Boundary supervision is applied to the final segmentation output only. The
    original deep-supervision regional terms are deliberately unchanged.
    """

    def __init__(self, wb=1, wd=1, boundary_weight=0.095):
        super().__init__()
        if boundary_weight < 0:
            raise ValueError('boundary_weight must be non-negative')
        self.regional = GT_BceDiceLoss(wb=wb, wd=wd)
        self.boundary = BoundaryLoss()
        self.boundary_weight = boundary_weight

    def forward(self, gt_pre, out, target):
        return self.regional(gt_pre, out, target) + self.boundary_weight * self.boundary(
            out, target
        )


class GT_BceTverskyLoss(nn.Module):
    """Apply BCE + (Focal) Tversky consistently to final and DS outputs."""

    def __init__(self, wb=1, wt=1, alpha=0.5, beta=0.5, gamma=None):
        super().__init__()
        self.bce_tversky = BceTverskyLoss(
            wb=wb, wt=wt, alpha=alpha, beta=beta, gamma=gamma
        )

    def forward(self, gt_pre, out, target):
        final_loss = self.bce_tversky(out, target)
        gt_pre5, gt_pre4, gt_pre3, gt_pre2, gt_pre1 = gt_pre
        auxiliary_loss = (
            self.bce_tversky(gt_pre5, target) * 0.1
            + self.bce_tversky(gt_pre4, target) * 0.2
            + self.bce_tversky(gt_pre3, target) * 0.3
            + self.bce_tversky(gt_pre2, target) * 0.4
            + self.bce_tversky(gt_pre1, target) * 0.5
        )
        return final_loss + auxiliary_loss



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
    def __init__(self, p=0.5, degree=(0, 360)):
        self.degree = tuple(degree)
        self.p = p

    def __call__(self, data):
        image, mask = data
        if random.random() < self.p:
            angle = random.uniform(self.degree[0], self.degree[1])
            return TF.rotate(image, angle), TF.rotate(mask, angle)
        return image, mask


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
