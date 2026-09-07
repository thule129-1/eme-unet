from torch.utils.data import Dataset
import numpy as np
import os
from PIL import Image
from scipy.ndimage import distance_transform_edt
import torch


def make_region_edge_labels(mask):
    """Decouple a binary mask into complementary soft region/detail labels.

    The distance is normalized once over the complete foreground mask, as in
    the label-decoupling paper.  Empty masks intentionally produce two zero
    maps.  ``mask`` may be a ``[1, H, W]`` tensor or an array with equivalent
    spatial content.
    """
    is_tensor = isinstance(mask, torch.Tensor)
    mask_array = mask.detach().cpu().numpy() if is_tensor else np.asarray(mask)
    binary = (mask_array > 0.5).astype(np.float32)
    distance = distance_transform_edt(binary).astype(np.float32)
    max_distance = distance.max()
    region = distance / max_distance if max_distance > 0 else distance
    region = region * binary
    edge = binary - region
    if is_tensor:
        return (
            torch.as_tensor(region, dtype=mask.dtype, device=mask.device),
            torch.as_tensor(edge, dtype=mask.dtype, device=mask.device),
        )
    return region, edge


class NPY_datasets(Dataset):
    def __init__(self, path_Data, config, train=True):
        super(NPY_datasets, self)
        if train:
            images_list = os.listdir(path_Data+'train/images/')
            masks_list = os.listdir(path_Data+'train/masks/')
            images_list = sorted(images_list)
            masks_list = sorted(masks_list)
            self.data = []
            for i in range(len(images_list)):
                img_path = path_Data+'train/images/' + images_list[i]
                mask_path = path_Data+'train/masks/' + masks_list[i]
                self.data.append([img_path, mask_path])
            self.transformer = config.train_transformer
        else:
            images_list = os.listdir(path_Data+'val/images/')
            masks_list = os.listdir(path_Data+'val/masks/')
            images_list = sorted(images_list)
            masks_list = sorted(masks_list)
            self.data = []
            for i in range(len(images_list)):
                img_path = path_Data+'val/images/' + images_list[i]
                mask_path = path_Data+'val/masks/' + masks_list[i]
                self.data.append([img_path, mask_path])
            self.transformer = config.test_transformer
        self.region_edge_mode = config.model_config.get('region_edge_mode', 'baseline')
        
    def __getitem__(self, indx):
        img_path, msk_path = self.data[indx]
        img = np.array(Image.open(img_path).convert('RGB'))
        msk = np.expand_dims(np.array(Image.open(msk_path).convert('L')), axis=2) / 255
        img, msk = self.transformer((img, msk))
        if self.region_edge_mode != 'baseline':
            # The decomposition is defined for a binary GT segmentation map.
            # torchvision's default tensor resize is bilinear, so restore the
            # binary target before deriving labels and before segmentation loss.
            msk = (msk > 0.5).to(dtype=msk.dtype)
            region, edge = make_region_edge_labels(msk)
            return img, msk, region, edge
        return img, msk

    def __len__(self):
        return len(self.data)
        
    
