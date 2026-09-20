from torch.utils.data import Dataset
import hashlib
import json
import numpy as np
from pathlib import Path
from PIL import Image
import torch
import torchvision.transforms.functional as TF


class NPY_datasets(Dataset):
    def __init__(self, path_Data, config, train=True):
        super(NPY_datasets, self)
        self.precomputed = False
        self.uses_augmentation_plan = False
        self.manifest = None
        self.epoch = None

        augmentation_plan_path = getattr(config, 'augmentation_plan_path', None)
        fixed_train_data_path = getattr(config, 'fixed_train_data_path', None)
        if train and augmentation_plan_path:
            self._load_original_pairs(path_Data, split='train')
            self._load_augmentation_plan(augmentation_plan_path, config)
        elif train and fixed_train_data_path:
            self._load_precomputed(fixed_train_data_path)
        elif train:
            self._load_original_pairs(path_Data, split='train')
            self.transformer = config.train_transformer
        else:
            self._load_original_pairs(path_Data, split='val')
            self.transformer = config.test_transformer

    def _load_original_pairs(self, path_data, split):
        images_dir = Path(path_data) / split / 'images'
        masks_dir = Path(path_data) / split / 'masks'
        image_paths = sorted(path for path in images_dir.iterdir() if path.is_file())
        mask_paths = sorted(path for path in masks_dir.iterdir() if path.is_file())
        if len(image_paths) != len(mask_paths):
            raise ValueError(
                f'{split} image/mask count differs: {len(image_paths)} images and '
                f'{len(mask_paths)} masks.'
            )
        self.data = [[str(image), str(mask)]
                     for image, mask in zip(image_paths, mask_paths)]

    def _load_augmentation_plan(self, path, config):
        path = Path(path)
        manifest_path = path / 'manifest.json'
        plan_path = path / 'plan.npz'
        missing = [str(item) for item in (manifest_path, plan_path)
                   if not item.is_file()]
        if missing:
            raise FileNotFoundError(
                'Augmentation plan is incomplete. Missing: '
                + ', '.join(missing)
                + '. Run scripts/generate_augmentation_plan.py first.'
            )

        with manifest_path.open(encoding='utf-8') as file:
            self.manifest = json.load(file)
        if self.manifest.get('format_version') != 2:
            raise ValueError(
                'Augmentation plan format must be version 2 with random angles '
                'per epoch/sample. Generate a new plan.'
            )
        with np.load(plan_path) as plan:
            self.horizontal_flip = plan['horizontal_flip'].astype(bool)
            self.vertical_flip = plan['vertical_flip'].astype(bool)
            self.rotation = plan['rotation'].astype(bool)
            self.rotation_angles = plan['rotation_angles'].astype(np.float32)

        expected_shape = (config.epochs, len(self.data))
        actual_shapes = {
            self.horizontal_flip.shape,
            self.vertical_flip.shape,
            self.rotation.shape,
            self.rotation_angles.shape,
        }
        if actual_shapes != {expected_shape}:
            raise ValueError(
                f'Augmentation plan must have shape {expected_shape}; got '
                f'{sorted(actual_shapes)}.'
            )
        if self.manifest.get('num_samples') != len(self.data):
            raise ValueError(
                'Augmentation plan sample count does not match the training data.'
            )
        if self.manifest.get('epochs') != config.epochs:
            raise ValueError(
                f"Augmentation plan has {self.manifest.get('epochs')} epochs, "
                f'but config requests {config.epochs}.'
            )
        if self.manifest.get('seed') != config.augmentation_seed:
            raise ValueError(
                f"Augmentation plan seed is {self.manifest.get('seed')}, "
                f'but config requests {config.augmentation_seed}.'
            )
        if self.manifest.get('rotation_degree') != list(config.rotation_degree):
            raise ValueError(
                'Augmentation plan rotation range does not match config.'
            )
        expected_probabilities = {
            'horizontal_flip': config.horizontal_flip_p,
            'vertical_flip': config.vertical_flip_p,
            'rotation': config.rotation_p,
        }
        if self.manifest.get('probabilities') != expected_probabilities:
            raise ValueError(
                'Augmentation plan probabilities do not match config.'
            )

        actual_sources = [
            {'image': Path(image).name, 'mask': Path(mask).name}
            for image, mask in self.data
        ]
        if self.manifest.get('source_files') != actual_sources:
            raise ValueError(
                'Augmentation plan source ordering does not match the current '
                'training dataset.'
            )

        source_digest = hashlib.sha256()
        for image_path, mask_path in self.data:
            for source_path in (Path(image_path), Path(mask_path)):
                source_digest.update(source_path.name.encode('utf-8'))
                source_digest.update(b'\0')
                with source_path.open('rb') as file:
                    for chunk in iter(lambda: file.read(1024 * 1024), b''):
                        source_digest.update(chunk)
        if source_digest.hexdigest() != self.manifest.get('source_sha256'):
            raise ValueError(
                'Training source data does not match the augmentation plan manifest.'
            )

        digest = hashlib.sha256()
        digest.update(np.asarray(
            [self.manifest['seed']], dtype=np.int64
        ).tobytes())
        digest.update(np.ascontiguousarray(self.rotation_angles).tobytes())
        digest.update(np.ascontiguousarray(self.horizontal_flip).tobytes())
        digest.update(np.ascontiguousarray(self.vertical_flip).tobytes())
        digest.update(np.ascontiguousarray(self.rotation).tobytes())
        for pair in actual_sources:
            digest.update(pair['image'].encode('utf-8'))
            digest.update(b'\0')
            digest.update(pair['mask'].encode('utf-8'))
            digest.update(b'\0')
        if digest.hexdigest() != self.manifest.get('plan_sha256'):
            raise ValueError('Augmentation plan content hash does not match manifest.')

        self.pre_transformer = config.planned_train_pre_transformer
        self.post_transformer = config.planned_train_post_transformer
        self.transformer = None
        self.uses_augmentation_plan = True

    def set_epoch(self, epoch):
        if not self.uses_augmentation_plan:
            return
        if not 1 <= epoch <= self.horizontal_flip.shape[0]:
            raise ValueError(
                f'Epoch must be in [1, {self.horizontal_flip.shape[0]}], got {epoch}.'
            )
        self.epoch = epoch

    def _load_precomputed(self, path):
        path = Path(path)
        manifest_path = path / 'manifest.json'
        images_path = path / 'images.npy'
        masks_path = path / 'masks.npy'

        missing = [str(item) for item in (manifest_path, images_path, masks_path)
                   if not item.is_file()]
        if missing:
            raise FileNotFoundError(
                'Fixed augmentation snapshot is incomplete. Missing: '
                + ', '.join(missing)
                + '. Run scripts/generate_fixed_augmentation.py first.'
            )

        with manifest_path.open(encoding='utf-8') as file:
            self.manifest = json.load(file)

        # mmap keeps the snapshot on disk instead of loading the whole dataset
        # into RAM. Each item is copied before conversion to a torch tensor.
        self.images = np.load(images_path, mmap_mode='r')
        self.masks = np.load(masks_path, mmap_mode='r')
        expected_count = self.manifest.get('num_samples')
        if len(self.images) != len(self.masks) or (
                expected_count is not None and len(self.images) != expected_count):
            raise ValueError(
                f'Invalid fixed augmentation snapshot at {path}: '
                f'{len(self.images)} images, {len(self.masks)} masks, '
                f'manifest count {expected_count}.'
            )
        if self.images.ndim != 4 or self.masks.ndim != 4:
            raise ValueError(
                'Fixed augmentation arrays must use NCHW layout; got '
                f'{self.images.shape} and {self.masks.shape}.'
            )

        self.precomputed = True
        self.transformer = None

    def __getitem__(self, indx):
        if self.precomputed:
            image = torch.from_numpy(np.array(self.images[indx], copy=True))
            mask = torch.from_numpy(np.array(self.masks[indx], copy=True))
            return image, mask

        img_path, msk_path = self.data[indx]
        img = np.array(Image.open(img_path).convert('RGB'))
        msk = np.expand_dims(np.array(Image.open(msk_path).convert('L')), axis=2) / 255
        if self.uses_augmentation_plan:
            if self.epoch is None:
                raise RuntimeError('Call dataset.set_epoch(epoch) before iteration.')
            img, msk = self.pre_transformer((img, msk))
            plan_index = self.epoch - 1
            if self.horizontal_flip[plan_index, indx]:
                img, msk = TF.hflip(img), TF.hflip(msk)
            if self.vertical_flip[plan_index, indx]:
                img, msk = TF.vflip(img), TF.vflip(msk)
            if self.rotation[plan_index, indx]:
                angle = float(self.rotation_angles[plan_index, indx])
                img = TF.rotate(img, angle)
                msk = TF.rotate(msk, angle)
            return self.post_transformer((img, msk))

        img, msk = self.transformer((img, msk))
        return img, msk

    def __len__(self):
        if self.precomputed:
            return len(self.images)
        return len(self.data)
