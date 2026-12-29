import math

import numpy as np
import torch

from adell_mri.modules.layers.class_attention import (
    EfficientConditioningAttentionBlock,
)
from adell_mri.modules.segmentation.unet import UNet, crop_to_size


def get_timestep_embedding(
    t: int, channels: int, max_period: int = 10000
) -> torch.Tensor:
    exponent = -math.log(max_period) * torch.arange(
        start=0, end=channels // 2, dtype=torch.float32, device=t.device
    )
    freqs = torch.exp(exponent / (channels // 2))

    args = t[:, None].float() * freqs[None, :]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    # zero pad
    if channels % 2 == 1:
        embedding = torch.nn.functional.pad(embedding, (0, 1, 0, 0))

    return embedding
