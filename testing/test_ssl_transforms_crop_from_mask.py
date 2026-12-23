import os
import sys

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import monai
import numpy as np
import torch
from monai.data import MetaTensor

from adell_mri.entrypoints.ssl._train_common import get_ssl_crop_from_mask_args
from adell_mri.transform_factory.transforms import SSLTransforms

IMAGE_KEY = "image"
MASK_KEY = "mask"


def _make_ssl_transforms(
    n_dim, crop_size=(16, 16, 16), skip_augmentations=True
):
    factory = SSLTransforms(
        all_keys=(IMAGE_KEY,),
        copied_keys=(IMAGE_KEY + "_copy",),
        adc_keys=(),
        non_adc_keys=(IMAGE_KEY,),
        target_spacing=None,
        crop_size=crop_size[:n_dim],
        pad_size=None,
        in_channels=1,
        n_dim=n_dim,
        skip_augmentations=skip_augmentations,
        jpeg_dataset=False,
        image_crop_from_mask=MASK_KEY,
    )
    pre_transforms = [
        t
        for t in factory.pre_transforms()
        if not isinstance(t, monai.transforms.LoadImaged)
    ]
    post_transforms = factory.post_transforms()
    return monai.transforms.Compose([*pre_transforms, *post_transforms])


def test_ssl_transforms_3d_mask_crop():
    """
    3D: the crop must be centred on the mask and the mask must be removed
    from the output dictionary.
    """
    spatial = (64, 64, 64)
    mask_slices = [slice(24, 40), slice(24, 40), slice(24, 40)]
    n_vox = int(np.prod(spatial))
    orig = MetaTensor(
        torch.arange(n_vox, dtype=torch.float32).reshape(1, *spatial)
        / (n_vox - 1)
    )
    mask = MetaTensor(torch.zeros(1, *spatial))
    mask[tuple([slice(None)] + mask_slices)] = 1.0
    sample = {IMAGE_KEY: orig.clone(), MASK_KEY: mask}

    transforms = _make_ssl_transforms(3)
    output = transforms(sample)

    expected = orig[(slice(None), *mask_slices)]
    assert output["image"].shape == (1, 16, 16, 16)
    assert output["image"].shape == expected.shape
    assert torch.allclose(output["image"], expected)
    assert MASK_KEY not in output, "mask key should be deleted from output"


def test_ssl_transforms_2d_mask_crop():
    """
    2D: masks with trailing singleton dimensions are handled and the crop
    is centred on the mask.
    """
    spatial = (64, 64)
    mask_slices = [slice(20, 44), slice(20, 44)]
    image = torch.zeros(1, *spatial, 3)
    image[(slice(None), *mask_slices, slice(None))] = 1.0
    mask = torch.zeros(1, *spatial, 1)
    mask[(slice(None), *mask_slices, slice(None))] = 1.0
    sample = {IMAGE_KEY: image, MASK_KEY: mask}

    transforms = _make_ssl_transforms(
        2, crop_size=(16, 16), skip_augmentations=True
    )
    output = transforms(sample)

    assert output["image"].shape == (1, 16, 16)
    assert torch.all(output["image"] == 1.0)
    assert MASK_KEY not in output, "mask key should be deleted from output"


def test_ssl_transforms_3d_mask_crop_with_augmentations():
    """
    With augmentations enabled the crop-from-mask strategy must still
    produce the expected augmented output keys.
    """
    spatial = (64, 64, 64)
    mask_slices = [slice(24, 40), slice(24, 40), slice(24, 40)]
    image = torch.zeros(1, *spatial)
    image[tuple([slice(None)] + mask_slices)] = 1.0
    mask = MetaTensor(torch.zeros(1, *spatial))
    mask[tuple([slice(None)] + mask_slices)] = 1.0
    sample = {IMAGE_KEY: image.clone(), MASK_KEY: mask}

    transforms = _make_ssl_transforms(3, skip_augmentations=False)
    output = transforms(sample)

    assert "augmented_image_1" in output
    assert "augmented_image_2" in output
    assert MASK_KEY not in output, "mask key should be deleted from output"
    # post-transforms crop the image keys to crop_size; the copied keys are
    # cropped by the augmentations in the real pipeline, so here they keep
    # the margin-cropped size
    assert output["augmented_image_1"].shape == (1, 16, 16, 16)
    assert output["augmented_image_2"].shape == (1, 32, 32, 32)


def test_ssl_transforms_3d_mask_crop_boundary_with_pad():
    """
    The pad must be applied before the mask crop (as in
    ClassificationTransforms) so that masks near the image boundary are
    fully contained in the crop.
    """
    spatial = (32, 32, 32)
    mask_slices = [slice(0, 8), slice(0, 8), slice(0, 8)]
    image = torch.zeros(1, *spatial)
    image[tuple([slice(None)] + mask_slices)] = 1.0
    mask = MetaTensor(torch.zeros(1, *spatial))
    mask[tuple([slice(None)] + mask_slices)] = 1.0
    sample = {IMAGE_KEY: image.clone(), MASK_KEY: mask}

    factory = SSLTransforms(
        all_keys=(IMAGE_KEY,),
        copied_keys=(IMAGE_KEY + "_copy",),
        adc_keys=(),
        non_adc_keys=(IMAGE_KEY,),
        target_spacing=None,
        crop_size=(16, 16, 16),
        pad_size=(64, 64, 64),
        in_channels=1,
        n_dim=3,
        skip_augmentations=True,
        jpeg_dataset=False,
        image_crop_from_mask=MASK_KEY,
    )
    pre_transforms = [
        t
        for t in factory.pre_transforms()
        if not isinstance(t, monai.transforms.LoadImaged)
    ]
    transforms = monai.transforms.Compose(
        [*pre_transforms, *factory.post_transforms()]
    )
    output = transforms(sample)

    assert output["image"].shape == (1, 16, 16, 16)
    # the image and the mask are padded (centred) to 64^3 so the mask moves
    # to 16:24, the mask crop covers 4:36 and the final centre crop covers
    # 12:28
    expected = torch.zeros(1, 64, 64, 64)
    padded_slices = [slice(16, 24)] * 3
    expected[tuple([slice(None)] + padded_slices)] = 1.0
    expected = expected[
        (slice(None), slice(12, 28), slice(12, 28), slice(12, 28))
    ]
    assert torch.allclose(output["image"], expected)
    assert MASK_KEY not in output, "mask key should be deleted from output"


def test_ssl_transforms_center_crop_unchanged():
    """
    Without image_crop_from_mask the centre crop strategy must remain
    unchanged.
    """
    spatial = (64, 64, 64)
    n_vox = int(np.prod(spatial))
    orig = MetaTensor(
        torch.arange(n_vox, dtype=torch.float32).reshape(1, *spatial)
        / (n_vox - 1)
    )
    sample = {IMAGE_KEY: orig.clone()}

    factory = SSLTransforms(
        all_keys=(IMAGE_KEY,),
        copied_keys=(IMAGE_KEY + "_copy",),
        adc_keys=(),
        non_adc_keys=(IMAGE_KEY,),
        target_spacing=None,
        crop_size=(16, 16, 16),
        pad_size=None,
        in_channels=1,
        n_dim=3,
        skip_augmentations=True,
        jpeg_dataset=False,
    )
    pre_transforms = [
        t
        for t in factory.pre_transforms()
        if not isinstance(t, monai.transforms.LoadImaged)
    ]
    transforms = monai.transforms.Compose(
        [*pre_transforms, *factory.post_transforms()]
    )
    output = transforms(sample)

    assert output["image"].shape == (1, 16, 16, 16)
    expected = orig[(slice(None), slice(24, 40), slice(24, 40), slice(24, 40))]
    assert torch.allclose(output["image"], expected)


def test_get_ssl_crop_from_mask_args():
    """Utility resolves the mask key and presence keys from args."""
    mask_key = "prostate_mask"

    class Args:
        image_crop_from_mask = mask_key

    class ArgsNoMask:
        pass

    args = get_ssl_crop_from_mask_args(Args())
    assert args["image_crop_from_mask"] == mask_key
    assert args["presence_keys"] == [mask_key]

    args = get_ssl_crop_from_mask_args(ArgsNoMask())
    assert args["image_crop_from_mask"] is None
    assert args["presence_keys"] == []
