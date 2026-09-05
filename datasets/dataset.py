from torch.utils.data import Dataset
import numpy as np
from pathlib import Path
from PIL import Image

from datasets.label_decoupling import load_soft_label


SUPPORTED_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
SEGMENTATION_SUFFIX = "_segmentation"


def _files_by_stem(directory, strip_segmentation_suffix=False):
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {directory}")

    files = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        stem = path.stem
        if strip_segmentation_suffix and stem.endswith(SEGMENTATION_SUFFIX):
            stem = stem[:-len(SEGMENTATION_SUFFIX)]
        if stem in files:
            raise ValueError(f"Duplicate sample stem '{stem}' in {directory}")
        files[stem] = path
    if not files:
        raise FileNotFoundError(f"No supported image files found in: {directory}")
    return files


class NPY_datasets(Dataset):
    def __init__(self, path_Data, config, train=True):
        super(NPY_datasets, self)
        split = "train" if train else "val"
        split_dir = Path(path_Data) / split
        self.use_soft_labels = getattr(config, "use_soft_labels", False)
        self.transformer = (
            config.train_transformer if train else config.test_transformer
        )

        images = _files_by_stem(split_dir / "images")
        masks = _files_by_stem(
            split_dir / "masks", strip_segmentation_suffix=True
        )
        if images.keys() != masks.keys():
            missing_images = sorted(masks.keys() - images.keys())
            missing_masks = sorted(images.keys() - masks.keys())
            raise ValueError(
                "Image/mask filenames do not match by stem. "
                f"Missing images: {missing_images[:5]}; "
                f"missing masks: {missing_masks[:5]}"
            )

        regions = boundaries = None
        if self.use_soft_labels:
            try:
                regions = _files_by_stem(
                    split_dir / "soft_regions", strip_segmentation_suffix=True
                )
                boundaries = _files_by_stem(
                    split_dir / "soft_boundaries", strip_segmentation_suffix=True
                )
            except FileNotFoundError as error:
                raise FileNotFoundError(
                    f"Soft labels are required for split '{split}'. Run: "
                    f"python scripts/generate_soft_labels.py --data-path {path_Data}"
                ) from error

            mask_stems = set(masks)
            if set(regions) != mask_stems or set(boundaries) != mask_stems:
                raise ValueError(
                    f"Soft-label filenames for split '{split}' do not match masks. "
                    "Regenerate them with --overwrite."
                )

        self.data = []
        for stem in sorted(images):
            sample = [images[stem], masks[stem]]
            if self.use_soft_labels:
                sample.extend((regions[stem], boundaries[stem]))
            self.data.append(tuple(sample))
        
    def __getitem__(self, indx):
        sample_paths = self.data[indx]
        img_path, msk_path = sample_paths[:2]
        img = np.array(Image.open(img_path).convert('RGB'))
        msk = np.expand_dims(
            np.array(Image.open(msk_path).convert('L'), dtype=np.float32) / 255.0,
            axis=2,
        )

        if not self.use_soft_labels:
            return self.transformer((img, msk))

        region = np.expand_dims(load_soft_label(sample_paths[2]), axis=2)
        boundary = np.expand_dims(load_soft_label(sample_paths[3]), axis=2)
        return self.transformer((img, msk, region, boundary))

    def __len__(self):
        return len(self.data)
        
    
