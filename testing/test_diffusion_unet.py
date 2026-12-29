import os
import sys

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import pytest
import torch
from monai.networks.nets import DiffusionModelUNet as MonaiDiffusionModelUNet

from adell_mri.modules.diffusion.diffusion_model_unet import DiffusionModelUNet

CHANNELS = (32, 32, 32)
NUM_RES_BLOCKS = (2, 2, 2)


@pytest.mark.parametrize(
    "n_dim,input_shape", [(2, (16, 16)), (3, (16, 16, 16))]
)
def test_diffusion_unet_default_strides_match_monai(n_dim, input_shape):
    kwargs = dict(
        spatial_dims=n_dim,
        in_channels=1,
        out_channels=2,
        channels=CHANNELS,
        num_res_blocks=NUM_RES_BLOCKS,
        attention_levels=(False, True, False),
    )
    monai_unet = MonaiDiffusionModelUNet(**kwargs)
    unet = DiffusionModelUNet(**kwargs)
    assert list(monai_unet.state_dict()) == list(unet.state_dict())
    unet.load_state_dict(monai_unet.state_dict())
    torch.manual_seed(0)
    x = torch.randn(1, 1, *input_shape)
    timesteps = torch.tensor([1])
    assert torch.allclose(monai_unet(x, timesteps), unet(x, timesteps))


@pytest.mark.parametrize(
    "strides,input_shape,output_shape",
    [
        ((2, 2), (16, 16), (16, 16)),
        ((1, 2), (16, 16), (16, 16)),
        (((2, 1), (1, 2)), (16, 32), (16, 32)),
        ((2, 1), (16, 16), (16, 16)),
    ],
)
def test_diffusion_unet_strides_forward(strides, input_shape, output_shape):
    unet = DiffusionModelUNet(
        spatial_dims=len(input_shape),
        in_channels=1,
        out_channels=2,
        channels=CHANNELS,
        num_res_blocks=NUM_RES_BLOCKS,
        attention_levels=(False, True, False),
        strides=strides,
    )
    x = torch.randn(1, 1, *input_shape)
    timesteps = torch.tensor([1])
    out = unet(x, timesteps)
    assert tuple(out.shape[2:]) == output_shape
    assert torch.isfinite(out).all()
    out.sum().backward()


def test_diffusion_unet_strides_resblock_updown():
    unet = DiffusionModelUNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=2,
        channels=CHANNELS,
        num_res_blocks=NUM_RES_BLOCKS,
        attention_levels=(False, False, False),
        resblock_updown=True,
        strides=(2, 1),
    )
    x = torch.randn(1, 1, 16, 16)
    timesteps = torch.tensor([1])
    out = unet(x, timesteps)
    assert tuple(out.shape[2:]) == (16, 16)
    assert torch.isfinite(out).all()


def test_diffusion_unet_strides_residual_balance():
    unet = DiffusionModelUNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=1,
        channels=CHANNELS,
        num_res_blocks=NUM_RES_BLOCKS,
        attention_levels=(False, False, False),
        strides=(1, 2),
    )
    down_residuals = (
        sum(
            len(block.resnets) + (block.downsampler is not None)
            for block in unet.down_blocks
        )
        + 1
    )
    up_residuals = sum(len(block.resnets) for block in unet.up_blocks)
    assert down_residuals == up_residuals


def test_diffusion_unet_strides_validation():
    with pytest.raises(ValueError, match="one entry per sampling level"):
        DiffusionModelUNet(
            spatial_dims=2,
            in_channels=1,
            out_channels=1,
            channels=CHANNELS,
            num_res_blocks=NUM_RES_BLOCKS,
            strides=(2, 2, 2),
        )
    with pytest.raises(ValueError, match="one entry per sampling level"):
        DiffusionModelUNet(
            spatial_dims=2,
            in_channels=1,
            out_channels=1,
            channels=CHANNELS,
            num_res_blocks=NUM_RES_BLOCKS,
            strides=((2, 1),),
        )
