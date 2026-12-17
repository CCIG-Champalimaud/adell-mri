import os
import sys

import pytest
import torch

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from adell_mri.modules.classification.classification import (
    EncoderFeatureExtractor,
)
from adell_mri.modules.layers.adn_fn import get_adn_fn
from adell_mri.modules.layers.res_net import ResNetBackbone
from adell_mri.modules.layers.vit import ViT
from adell_mri.utils.network_factories import get_classification_network

VIT_KWARGS = {
    "image_size": (16, 16, 16),
    "patch_size": (4, 4, 4),
    "in_channels": 1,
    "number_of_blocks": 2,
    "attention_dim": 32,
    "embedding_size": 32,
    "n_heads": 2,
    "mlp_structure": [32],
}

NETWORK_CONFIG = {"classification_structure": [8]}


def _get_classification_module(encoder, lr_encoder=None):
    """
    Builds a pretrained-encoder classification module around ``encoder``.

    Args:
        encoder (torch.nn.Module): encoder exposing ``forward_features`` and
            ``out_channels``.
        lr_encoder (float, optional): encoder learning rate. A value of 0
            freezes the encoder. Defaults to None (the encoder uses the
            global learning rate).

    Returns:
        A :class:`CatNetEncoderPL` lightning module.
    """
    return get_classification_network(
        net_type="pretrained_encoder",
        network_config=dict(NETWORK_CONFIG),
        dropout_param=0,
        seed=42,
        n_classes=2,
        keys=["image"],
        clinical_feature_keys=[],
        train_loader_call=None,
        max_epochs=2,
        warmup_steps=1,
        start_decay=1,
        crop_size=[16, 16, 16],
        encoder=encoder,
        lr_encoder=lr_encoder,
    )


def _build_vit(use_class_token: bool, n_registers: int = 2) -> ViT:
    return ViT(
        use_class_token=use_class_token,
        n_registers=n_registers,
        **VIT_KWARGS,
    )


def _build_resnet_with_batchnorm() -> ResNetBackbone:
    structure = [(8, 8, 3, 1), (16, 16, 3, 1)]
    return ResNetBackbone(
        3,
        1,
        structure,
        adn_fn=get_adn_fn(3, "batch", "swish", 0.1),
    )


def test_vit_class_token_forward():
    encoder = _build_vit(use_class_token=True, n_registers=2)
    encoder.eval()
    X = torch.randn(2, 1, 16, 16, 16)
    tokens, _ = encoder.forward(X)
    # token layout is [registers, class_token, patches]
    class_token = tokens[:, 2, :]
    features = encoder.forward_features_class_token(X)
    assert features.shape == (2, 32)
    assert torch.allclose(features, class_token)


def test_vit_class_token_requires_class_token():
    encoder = _build_vit(use_class_token=False)
    X = torch.randn(2, 1, 16, 16, 16)
    with pytest.raises(ValueError):
        encoder.forward_features_class_token(X)


def test_vit_feature_map_unchanged():
    # ``forward_features`` must keep returning a feature map for
    # segmentation-style consumers
    encoder = _build_vit(use_class_token=True)
    X = torch.randn(2, 1, 16, 16, 16)
    feature_map = encoder.forward_features(X)
    assert feature_map.shape == (2, 32, 4, 4, 4)


def test_encoder_feature_extractor_uses_class_token():
    encoder = _build_vit(use_class_token=True)
    encoder.eval()
    extractor = EncoderFeatureExtractor(encoder)
    assert extractor.use_class_token is True
    X = torch.randn(2, 1, 16, 16, 16)
    features = extractor(X)
    assert features.shape == (2, 32)
    assert torch.allclose(features, encoder.forward_features_class_token(X))


def test_encoder_feature_extractor_feature_map_path():
    encoder = _build_vit(use_class_token=False)
    extractor = EncoderFeatureExtractor(encoder)
    assert extractor.use_class_token is False
    X = torch.randn(2, 1, 16, 16, 16)
    assert extractor(X).shape == (2, 32, 4, 4, 4)


def test_classification_module_with_class_token():
    encoder = _build_vit(use_class_token=True)
    module = _get_classification_module(encoder)
    assert module.network.feature_extraction.use_class_token is True
    X = torch.randn(2, 1, 16, 16, 16)
    prediction = module(X)
    assert prediction.shape == (2, 1)


def test_frozen_encoder_stays_in_eval_mode():
    encoder = _build_resnet_with_batchnorm()
    module = _get_classification_module(encoder, lr_encoder=0.0)
    assert all(p.requires_grad is False for p in encoder.parameters())
    assert getattr(encoder, "_adell_frozen_encoder", False) is True

    module.train()
    assert encoder.training is False

    # BatchNorm buffers must not update on forward passes in train mode
    buffer_names = [
        n for n, _ in encoder.named_buffers() if "running_mean" in n
    ]
    assert len(buffer_names) > 0
    before = {n: encoder.state_dict()[n].clone() for n in buffer_names}
    with torch.no_grad():
        module(torch.randn(2, 1, 16, 16, 16))
    after = {n: encoder.state_dict()[n].clone() for n in buffer_names}
    for n in buffer_names:
        assert torch.equal(before[n], after[n]), n


def test_unfrozen_encoder_updates_batchnorm():
    encoder = _build_resnet_with_batchnorm()
    module = _get_classification_module(encoder, lr_encoder=1.0e-4)
    assert getattr(encoder, "_adell_frozen_encoder", False) is False

    module.train()
    assert encoder.training is True

    buffer_names = [
        n for n, _ in encoder.named_buffers() if "running_mean" in n
    ]
    before = {n: encoder.state_dict()[n].clone() for n in buffer_names}
    with torch.no_grad():
        module(torch.randn(2, 1, 16, 16, 16))
    after = {n: encoder.state_dict()[n].clone() for n in buffer_names}
    updated = [
        n for n in buffer_names if torch.equal(before[n], after[n]) is False
    ]
    assert len(updated) > 0
