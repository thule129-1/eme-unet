from torch.utils.data import Dataset
import numpy as np
from pathlib import Path
from PIL import Image


class NPY_datasets(Dataset):
    def __init__(self, path_Data, config, train=None, split=None, return_id=False):
        super(NPY_datasets, self)
        if split is None:
            if train is None:
                raise ValueError("Pass either split='train'/'val'/'test' or train=True/False")
            split = 'train' if train else 'val'
        if split not in {'train', 'val', 'test'}:
            raise ValueError(f"Unsupported dataset split: {split}")

        split_dir = Path(path_Data) / split
        images_dir = split_dir / 'images'
        masks_dir = split_dir / 'masks'
        if not images_dir.is_dir() or not masks_dir.is_dir():
            raise FileNotFoundError(
                f"Split '{split}' must contain images/ and masks/ under {split_dir}"
            )

        image_paths = sorted(path for path in images_dir.iterdir() if path.is_file())
        mask_paths = sorted(path for path in masks_dir.iterdir() if path.is_file())
        masks_by_id = {}
        for mask_path in mask_paths:
            sample_id = mask_path.stem
            if sample_id.endswith('_segmentation'):
                sample_id = sample_id[:-len('_segmentation')]
            if sample_id in masks_by_id:
                raise ValueError(f"Duplicate mask for sample '{sample_id}' in {masks_dir}")
            masks_by_id[sample_id] = mask_path

        self.data = []
        for image_path in image_paths:
            sample_id = image_path.stem
            mask_path = masks_by_id.pop(sample_id, None)
            if mask_path is None:
                raise ValueError(f"Missing mask for image '{image_path.name}'")
            self.data.append((image_path, mask_path, sample_id))
        if masks_by_id:
            extras = ', '.join(sorted(masks_by_id)[:3])
            raise ValueError(f"Masks without matching images in '{split}': {extras}")
        if not self.data:
            raise ValueError(f"Split '{split}' contains no image/mask pairs")

        self.split = split
        self.return_id = return_id
        self.transformer = (
            config.train_transformer if split == 'train' else config.test_transformer
        )

    def __getitem__(self, indx):
        img_path, msk_path, sample_id = self.data[indx]
        img = np.array(Image.open(img_path).convert('RGB'))
        msk = np.expand_dims(np.array(Image.open(msk_path).convert('L')), axis=2) / 255
        img, msk = self.transformer((img, msk))
        if self.return_id:
            return img, msk, sample_id
        return img, msk

    def __len__(self):
        return len(self.data)


def train_mask_area_median(dataset):
    """Return the median binary lesion coverage from a dataset's raw masks."""
    if not dataset.data:
        raise ValueError('Cannot estimate lesion area from an empty dataset')
    coverages = []
    for _, mask_path, _ in dataset.data:
        mask = np.array(Image.open(mask_path).convert('L'))
        coverages.append(float((mask >= 128).mean()))
    median = float(np.median(coverages))
    if median <= 0.0:
        raise ValueError('Training-mask median lesion coverage must be positive')
    return median
        
    
