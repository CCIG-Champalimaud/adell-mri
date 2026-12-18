"""
Shared helpers for the segmentation entrypoints.
"""

from typing import Any

from adell_mri.utils.network_factories import initialise_ssl_from_ckpt


def if_none_else(x: Any, obj: Any) -> Any:
    """
    Returns ``obj`` if ``x`` is None, otherwise ``x``.

    Args:
        x (Any): value to check.
        obj (Any): fallback value.

    Returns:
        Any: ``obj`` if ``x`` is None else ``x``.
    """
    if x is None:
        return obj
    return x


def inter_size(a: Any, b: Any) -> int:
    """
    Returns the size of the intersection between two iterables.

    Args:
        a (Any): first iterable.
        b (Any): second iterable.

    Returns:
        int: size of the intersection.
    """
    return len(set.intersection(set(a), set(b)))


def get_network_aux_keys(
    all_aux_keys: list[str], feature_keys: list[str]
) -> tuple[str | None, str | None]:
    """
    Derives the auxiliary/tabular network input key names.

    Args:
        all_aux_keys (list[str]): concatenated auxiliary image and mask
            keys.
        feature_keys (list[str]): tabular feature keys.

    Returns:
        tuple[str | None, str | None]: the network keys for the
            concatenated auxiliary inputs ("aux_key") and the tabular
            features ("tabular_features"), None when empty.
    """
    aux_key_net = "aux_key" if len(all_aux_keys) > 0 else None
    feature_key_net = "tabular_features" if len(feature_keys) > 0 else None
    return aux_key_net, feature_key_net


def build_interpolation_lists(
    keys: list[str],
    mask_image_keys: list[str],
    adc_keys: list[str],
    aux_keys: list[str],
    aux_mask_keys: list[str],
    n_label_interpolations: int = 0,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """
    Builds the interpolation mode lists for the segmentation transforms.

    Mask keys use nearest-neighbour interpolation, image keys use area
    (spacing) / bilinear (augmentation) interpolation, label keys use
    nearest interpolation and auxiliary keys follow their image/mask
    types.

    Args:
        keys (list[str]): image keys.
        mask_image_keys (list[str]): keys corresponding to masks.
        adc_keys (list[str]): ADC keys (filtered to ``keys``).
        aux_keys (list[str]): auxiliary image keys concatenated to the
            network inputs.
        aux_mask_keys (list[str]): auxiliary mask keys.
        n_label_interpolations (int, optional): number of label entries
            appended to the interpolation lists. Defaults to 0.

    Returns:
        tuple[list[str], list[str], list[str], list[str]]: filtered ADC
            keys, non-ADC keys, spacing interpolation modes and
            augmentation interpolation modes.
    """
    adc_keys = [k for k in adc_keys if k in keys]
    intp = []
    intp_resampling_augmentations = []
    for k in keys:
        if k in mask_image_keys:
            intp.append("nearest")
            intp_resampling_augmentations.append("nearest")
        else:
            intp.append("area")
            intp_resampling_augmentations.append("bilinear")
    non_adc_keys = [k for k in keys if k not in adc_keys]
    intp.extend(["nearest"] * n_label_interpolations)
    intp.extend(["area"] * len(aux_keys))
    intp.extend(["nearest"] * len(aux_mask_keys))
    intp_resampling_augmentations.extend(["nearest"] * n_label_interpolations)
    intp_resampling_augmentations.extend(["bilinear"] * len(aux_keys))
    intp_resampling_augmentations.extend(["nearest"] * len(aux_mask_keys))
    return adc_keys, non_adc_keys, intp, intp_resampling_augmentations


def resolve_encoder(
    args: Any, freeze_encoder_at_zero_lr: bool = False
) -> tuple[Any | None, float | None]:
    """
    Resolves the (optionally pretrained) segmentation encoder.

    Args:
        args (Any): parsed CLI arguments.
        freeze_encoder_at_zero_lr (bool, optional): freezes the encoder
            parameters when ``--lr_encoder`` is 0. Defaults to False.

    Returns:
        tuple[Any | None, float | None]: the encoder (None if not
            requested) and the encoder learning rate.

    Raises:
        ValueError: if ``--net_type pretrained_encoder_unet`` is used
            without ``--encoder_checkpoint``.
    """
    encoder = None
    encoder_lr = getattr(args, "lr_encoder", None)
    if args.net_type == "pretrained_encoder_unet":
        if args.encoder_checkpoint is None:
            raise ValueError(
                "--encoder_checkpoint is required when "
                "--net_type pretrained_encoder_unet"
            )
        encoder = initialise_ssl_from_ckpt(args.encoder_checkpoint[0])
        if freeze_encoder_at_zero_lr and encoder_lr == 0.0:
            for param in encoder.parameters():
                param.requires_grad = False
    return encoder, encoder_lr


def build_network_args(
    args: Any,
    network_config: dict,
    n_classes: int,
    keys: list[str],
    feature_keys: list[str],
    aux_keys: list[str],
    aux_key_net: str | None,
    feature_key_net: str | None,
    all_feature_params: Any,
    encoder: Any | None,
    *,
    max_epochs: int = 100,
    picai_eval: bool = False,
    lr_encoder: float | None = None,
    deep_supervision: bool = False,
    semi_supervised: bool = False,
    crop_size: Any = None,
    pad_size: Any = None,
    resize_size: Any = None,
    train_loader_call: Any = None,
    random_crop_size: Any = None,
) -> dict:
    """
    Builds the keyword arguments for ``get_segmentation_network``.

    Args:
        args (Any): parsed CLI arguments.
        network_config (dict): network configuration.
        n_classes (int): number of classes.
        keys (list[str]): image keys.
        feature_keys (list[str]): tabular feature keys.
        aux_keys (list[str]): concatenated auxiliary keys.
        aux_key_net (str | None): network key for the auxiliary inputs.
        feature_key_net (str | None): network key for the tabular
            features.
        all_feature_params (Any): tabular feature normalization
            parameters.
        encoder (Any | None): pretrained encoder.
        max_epochs (int, optional): number of epochs. Defaults to 100.
        picai_eval (bool, optional): whether to evaluate with PI-CAI
            metrics. Defaults to False.
        lr_encoder (float | None, optional): encoder learning rate.
            Defaults to None.
        deep_supervision (bool, optional): whether deep supervision is
            used. Defaults to False.
        semi_supervised (bool, optional): whether semi-supervised
            training is used. Defaults to False.
        crop_size (Any, optional): crop size. Defaults to None.
        pad_size (Any, optional): pad size. Defaults to None.
        resize_size (Any, optional): resize size. Defaults to None.
        train_loader_call (Any, optional): training data loader callable.
            Defaults to None.
        random_crop_size (Any, optional): random crop size. Defaults to
            None.

    Returns:
        dict: keyword arguments for ``get_segmentation_network``.
    """
    return dict(
        net_type=args.net_type,
        encoder=None if encoder is None else [encoder],
        network_config=network_config,
        bottleneck_classification=args.bottleneck_classification,
        clinical_feature_keys=feature_keys,
        all_aux_keys=aux_keys,
        clinical_feature_params=all_feature_params,
        clinical_feature_key_net=feature_key_net,
        aux_key_net=aux_key_net,
        max_epochs=max_epochs,
        picai_eval=picai_eval,
        lr_encoder=lr_encoder,
        deep_supervision=deep_supervision,
        n_classes=n_classes,
        keys=keys,
        train_loader_call=train_loader_call,
        random_crop_size=random_crop_size,
        crop_size=crop_size,
        pad_size=pad_size,
        resize_size=resize_size,
        semi_supervised=semi_supervised,
    )


def filter_missing_keys(
    data_dict: Any,
    missing_to_empty: list[str] | None,
    all_keys_t: list[str],
    keys: list[str],
    aux_keys: list[str],
    aux_mask_keys: list[str],
    feature_keys: list[str],
) -> None:
    """
    Filters a dataset according to ``--missing_to_empty``.

    Args:
        data_dict (Any): dataset to filter (in place).
        missing_to_empty (list[str] | None): missing key handling mode.
        all_keys_t (list[str]): all keys (including tabular features).
        keys (list[str]): image keys.
        aux_keys (list[str]): auxiliary image keys.
        aux_mask_keys (list[str]): auxiliary mask keys.
        feature_keys (list[str]): tabular feature keys.
    """
    if missing_to_empty is None:
        data_dict.filter_dictionary(filters_presence=all_keys_t)
    elif "image" in missing_to_empty:
        obl_keys = [*aux_keys, *aux_mask_keys, *feature_keys]
        opt_keys = keys
        data_dict.filter_dictionary(filters_presence=obl_keys)
        keep_ids = [
            k for k in data_dict if inter_size(data_dict[k], set(opt_keys)) > 0
        ]
        data_dict.subsample_dataset(key_list=keep_ids)
