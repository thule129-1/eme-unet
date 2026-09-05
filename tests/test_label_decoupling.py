from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
from torchvision import transforms

from datasets.dataset import NPY_datasets
from datasets.label_decoupling import (
    decouple_mask,
    load_soft_label,
    precompute_split,
)
from utils import myNormalize, myResize, myToTensor


def test_decoupled_labels_are_complementary_and_soft():
    mask = np.zeros((33, 35), dtype=np.uint8)
    mask[5:28, 7:30] = 255

    region, boundary = decouple_mask(mask)
    binary = (mask > 0).astype(np.float32)

    assert region.dtype == np.float32
    assert boundary.dtype == np.float32
    assert np.all((0 <= region) & (region <= 1))
    assert np.all((0 <= boundary) & (boundary <= 1))
    np.testing.assert_allclose(region + boundary, binary, atol=1e-7)
    assert np.all(region[binary == 0] == 0)
    assert np.all(boundary[binary == 0] == 0)
    assert region[16, 17] > region[5, 7]
    assert boundary[5, 7] > boundary[16, 17]


def test_empty_mask_produces_empty_labels():
    region, boundary = decouple_mask(np.zeros((11, 13), dtype=np.uint8))
    assert not region.any()
    assert not boundary.any()


def test_load_soft_label_uses_png_bit_depth_when_pillow_returns_int32(
    monkeypatch,
):
    encoded = np.array([[0, 32768, 65535]], dtype=np.int32)
    monkeypatch.setattr(
        "datasets.label_decoupling.Image.open", lambda _path: encoded
    )

    loaded = load_soft_label("unused.png")

    np.testing.assert_allclose(
        loaded,
        encoded.astype(np.float32) / 65535.0,
        atol=1e-7,
    )


def test_precompute_is_idempotent_and_dataset_loads_aligned_targets(tmp_path):
    for split in ("train", "val"):
        image_dir = tmp_path / split / "images"
        mask_dir = tmp_path / split / "masks"
        image_dir.mkdir(parents=True)
        mask_dir.mkdir(parents=True)

        image = np.zeros((32, 32, 3), dtype=np.uint8)
        image[..., 0] = np.arange(32, dtype=np.uint8)[None, :]
        image[..., 1] = np.arange(32, dtype=np.uint8)[:, None]
        image[..., 2] = 127
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[6:27, 8:25] = 255
        Image.fromarray(image).save(image_dir / "sample.png")
        # Raw ISIC masks conventionally add this suffix to the image stem.
        Image.fromarray(mask).save(mask_dir / "sample_segmentation.png")

        assert precompute_split(tmp_path, split) == (1, 0)
        assert precompute_split(tmp_path, split) == (0, 1)

    saved_region = load_soft_label(
        tmp_path / "train" / "soft_regions" / "sample_segmentation.png"
    )
    assert saved_region.dtype == np.float32
    assert saved_region.max() == 1.0

    transformer = transforms.Compose(
        [myNormalize("isic18", train=True), myToTensor(), myResize(24, 24)]
    )
    config = SimpleNamespace(
        use_soft_labels=True,
        train_transformer=transformer,
        test_transformer=transformer,
    )
    dataset = NPY_datasets(str(tmp_path), config, train=True)
    image, mask, region, boundary = dataset[0]

    assert tuple(image.shape) == (3, 24, 24)
    assert tuple(mask.shape) == (1, 24, 24)
    assert tuple(region.shape) == (1, 24, 24)
    assert tuple(boundary.shape) == (1, 24, 24)
    np.testing.assert_allclose(
        (region + boundary).numpy(), mask.numpy(), atol=2e-5
    )

    baseline_config = SimpleNamespace(
        use_soft_labels=False,
        train_transformer=transformer,
        test_transformer=transformer,
    )
    baseline_sample = NPY_datasets(str(tmp_path), baseline_config, train=True)[0]
    assert len(baseline_sample) == 2


def test_dataset_reports_how_to_generate_missing_soft_labels(tmp_path):
    image_dir = tmp_path / "train" / "images"
    mask_dir = tmp_path / "train" / "masks"
    image_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(
        image_dir / "sample.png"
    )
    Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(
        mask_dir / "sample.png"
    )
    config = SimpleNamespace(
        use_soft_labels=True,
        train_transformer=lambda data: data,
        test_transformer=lambda data: data,
    )

    with pytest.raises(FileNotFoundError, match="generate_soft_labels.py"):
        NPY_datasets(str(tmp_path), config, train=True)
