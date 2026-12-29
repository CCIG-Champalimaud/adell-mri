"""
Diffusion U-Net with arbitrary per-level strides.

This is a thin wrapper over MONAI's ``DiffusionModelUNet`` which, instead of
always down/up-sampling with a fixed factor of 2, accepts a stride per level
(as in :class:`adell_mri.modules.gan.unet_generator.UNetGenerator`).

MONAI's network hardcodes the sampling factor in only two places: the
``Convolution`` inside the downsampler of each down block and the
``WrappedUpsample`` (with scale factor 2) inside the upsampler of each up
block. The strides are therefore applied by patching those instances after
construction; all other blocks are reused unchanged.
"""

from collections.abc import Sequence

import torch
from monai.networks.blocks import Convolution
from monai.networks.layers.factories import Pool
from monai.networks.nets.diffusion_model_unet import (
    DiffusionModelUNet as MONAIDiffusionModelUNet,
)
from monai.networks.nets.diffusion_model_unet import (
    DiffusionUnetDownsample,
    DiffusionUNetResnetBlock,
)

__all__ = ["DiffusionModelUNet"]


def _resolve_stride(
    stride: int | Sequence[int], spatial_dims: int
) -> tuple[int, ...]:
    """
    Normalizes a stride specification to a tuple with one value per spatial
    dimension.

    Args:
        stride (int | Sequence[int]): stride specification. A single int is
            applied to every spatial dimension.
        spatial_dims (int): number of spatial dimensions.

    Raises:
        ValueError: if the stride is not positive or if the tuple length does
            not match ``spatial_dims``.

    Returns:
        tuple[int, ...]: stride per spatial dimension.
    """
    if isinstance(stride, int):
        resolved = (stride,) * spatial_dims
    else:
        resolved = tuple(stride)
        if len(resolved) != spatial_dims:
            raise ValueError(
                f"stride should have {spatial_dims} elements but has "
                f"{len(resolved)}"
            )
    if any(value < 1 for value in resolved):
        raise ValueError("stride values should be greater than or equal to 1")
    return resolved


def _is_identity_stride(stride: Sequence[int]) -> bool:
    """
    Returns True if the stride does not change the spatial shape.
    """
    return all(value == 1 for value in stride)


class DiffusionModelUNet(MONAIDiffusionModelUNet):
    """
    Version of MONAI's ``DiffusionModelUNet`` with arbitrary strides.

    Identical to the original network except for the spatial sampling
    factors: each encoder level downsamples with ``strides[level]`` and the
    corresponding decoder level upsamples with the same stride in reverse
    order. The last level never downsamples (as in the original network),
    so it is not specified in ``strides``. When ``strides`` is None the
    default MONAI behaviour (a factor of 2 for every level except the last)
    is reproduced.

    Args are the same as ``monai.networks.nets.DiffusionModelUNet``, plus:

    - strides: stride for each sampling level, i.e. all levels except the
        last one, which never downsamples. Each entry is either an int or a
        per-spatial-dimension tuple, e.g. ``(2, 2)`` or ``((2, 2), (1, 2))``
        for a network with 3 levels. The upsampling blocks use the strides
        in reverse order. Defaults to None.
    """

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        num_res_blocks: Sequence[int] | int = (2, 2, 2, 2),
        channels: Sequence[int] = (32, 64, 64, 64),
        attention_levels: Sequence[bool] = (False, False, True, True),
        norm_num_groups: int = 32,
        norm_eps: float = 1e-6,
        resblock_updown: bool = False,
        num_head_channels: int | Sequence[int] = 8,
        with_conditioning: bool = False,
        transformer_num_layers: int = 1,
        cross_attention_dim: int | None = None,
        num_class_embeds: int | None = None,
        upcast_attention: bool = False,
        dropout_cattn: float = 0.0,
        include_fc: bool = True,
        use_combined_linear: bool = False,
        use_flash_attention: bool = False,
        strides: Sequence[int | Sequence[int]] | None = None,
    ) -> None:
        if strides is None:
            strides = [2] * (len(channels) - 1) + [1]
        strides = [_resolve_stride(stride, spatial_dims) for stride in strides]
        if len(strides) != len(channels):
            raise ValueError(
                "`strides` should have the same length as `channels`."
            )
        if not _is_identity_stride(strides[-1]):
            raise ValueError(
                "the last level of DiffusionModelUNet does not downsample, "
                "so the last stride should be 1."
            )

        super().__init__(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            num_res_blocks=num_res_blocks,
            channels=channels,
            attention_levels=attention_levels,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
            resblock_updown=resblock_updown,
            num_head_channels=num_head_channels,
            with_conditioning=with_conditioning,
            transformer_num_layers=transformer_num_layers,
            cross_attention_dim=cross_attention_dim,
            num_class_embeds=num_class_embeds,
            upcast_attention=upcast_attention,
            dropout_cattn=dropout_cattn,
            include_fc=include_fc,
            use_combined_linear=use_combined_linear,
            use_flash_attention=use_flash_attention,
        )

        self.strides = strides
        self._apply_strides(spatial_dims)

    def _apply_strides(self, spatial_dims: int) -> None:
        """
        Patches the fixed-factor sampling instances built by the parent
        class so that every level samples with the requested stride.

        The network is built with a factor of 2 everywhere, so only the
        levels which deviate from 2 need to be touched. Levels with a stride
        of 1 have their sampler removed (and, in the decoder, the extra
        residual block which consumed the removed sampler's output).
        """
        identity = (1,) * spatial_dims
        double = (2,) * spatial_dims
        num_levels = len(self.block_out_channels)

        # encoder: level i downsamples with strides[i] (except the last one)
        for level in range(num_levels - 1):
            stride = self.strides[level]
            if stride == double:
                continue
            down_block = self.down_blocks[level]
            downsampler = down_block.downsampler
            if stride == identity:
                down_block.downsampler = None
                continue
            if isinstance(downsampler, DiffusionUNetResnetBlock):
                # residual downsampling uses an average pooling op
                downsampler.downsample.op = Pool[Pool.AVG, spatial_dims](
                    kernel_size=stride, stride=stride
                )
            elif isinstance(downsampler, DiffusionUnetDownsample):
                padding = downsampler.op.conv.padding
                downsampler.op = Convolution(
                    spatial_dims=spatial_dims,
                    in_channels=downsampler.num_channels,
                    out_channels=downsampler.out_channels,
                    strides=stride,
                    kernel_size=3,
                    padding=padding,
                    conv_only=True,
                )
            else:
                raise TypeError(
                    f"unsupported downsampler type {type(downsampler)}"
                )

        # decoder: block built in reverse order, up block i undoes
        # strides[num_levels - 2 - i] (the last one does not upsample)
        for index in range(num_levels - 1):
            stride = self.strides[num_levels - 2 - index]
            if stride == double:
                continue
            up_block = self.up_blocks[index]
            if stride == identity:
                up_block.upsampler = None
                # the extra residual block consumed the output of the
                # downsampler which was just removed
                del up_block.resnets[-1]
                continue
            upsampler = up_block.upsampler
            if isinstance(upsampler, DiffusionUNetResnetBlock):
                upsample = upsampler.upsample
            else:
                upsample = upsampler
            upsample.upsample_non_trainable = torch.nn.Upsample(
                scale_factor=tuple(float(value) for value in stride),
                mode="nearest",
                align_corners=None,
            )
