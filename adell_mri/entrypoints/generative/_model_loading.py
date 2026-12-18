"""
Shared helpers for loading generative models from checkpoints.

Used by ``generate.py``, ``test.py`` and the training entrypoints.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk
import torch

from adell_mri.entrypoints.generative.autoencoder import (
    attach_autoencoder,
    load_autoencoder,
)
from adell_mri.modules.config_parsing import parse_config_gan
from adell_mri.modules.diffusion.recipes import get_recipe
from adell_mri.utils.generic_utils import return_first_not_none
from adell_mri.utils.logging import get_progress
from adell_mri.utils.network_factories import (
    get_gan_network,
    get_generative_network,
)
from adell_mri.utils.parser import compose
from adell_mri.utils.torch_utils import load_checkpoint_to_model


def image_to_sitk_array(image: torch.Tensor) -> np.ndarray:
    """
    Converts a channel-first tensor (from ``GenerationTransforms``) into the
    array layout expected by ``SimpleITK.GetImageFromArray`` (spatial dims in
    x, y, [z] order with the channel dimension moved last).

    Args:
        image (torch.Tensor): channel-first image tensor with shape
            [C, H, W] (2D) or [C, H, W, D] (3D).

    Returns:
        numpy.ndarray: array with shape [H, W, C] or [D, H, W, C].
    """
    if image.ndim == 4:
        perm = (3, 1, 2, 0)
    elif image.ndim == 3:
        perm = (1, 2, 0)
    else:
        raise ValueError(
            f"Expected a channel-first 2D or 3D tensor, got shape "
            f"{list(image.shape)}"
        )
    return image.permute(perm).numpy()


def get_checkpoint_metadata(ckpt: dict[str, Any]) -> dict[str, Any]:
    """
    Reads the metadata stored by ``ModelCheckpointWithMetadata``.

    Args:
        ckpt (dict[str, Any]): loaded checkpoint.

    Returns:
        dict[str, Any]: checkpoint metadata.

    Raises:
        StopIteration: if the checkpoint contains no metadata callback.
    """
    callbacks = ckpt["callbacks"]
    callback = next(
        value
        for key, value in callbacks.items()
        if "ModelCheckpointWithMetadata" in key
    )
    return callback["metadata"]


def fetch_specifications(state_dict: dict[str, Any]) -> dict[str, Any]:
    """
    Reads network, conditioning and transform specifications from a
    checkpoint.

    Args:
        state_dict (dict[str, Any]): loaded checkpoint.

    Returns:
        dict[str, Any]: checkpoint specifications.
    """
    metadata = get_checkpoint_metadata(state_dict)
    network_config = metadata.get("network_config")
    cat_spec = metadata.get("categorical_specification")
    if cat_spec is not None:
        cat_spec = [[str(v) for v in C] for C in cat_spec]
    num_spec = metadata.get("numerical_specification")
    transform_args = metadata.get("transform_arguments")
    if (
        transform_args is not None
        and ("pre" in transform_args)
        and ("post" in transform_args)
    ):
        transform_args = transform_args["pre"] | transform_args["post"]
    spacing = transform_args.get("target_spacing") if transform_args else None
    return {
        "network_config": network_config,
        "cat_spec": cat_spec,
        "num_spec": num_spec,
        "spacing": spacing,
        "transform_args": transform_args,
        "model_type": metadata.get("model_type"),
        "ae_config": metadata.get("ae_config"),
        "ae_checkpoint": metadata.get("ae_checkpoint"),
        "latent_shape": metadata.get("latent_shape"),
        "scheduler_config": metadata.get("scheduler_config"),
        "diffusion_steps": metadata.get("diffusion_steps"),
        "recipe": metadata.get("recipe"),
        "generator_config": metadata.get("generator_config"),
        "discriminator_config": metadata.get("discriminator_config"),
        "numerical_moments": metadata.get("numerical_moments"),
    }


def resolve_inference_dtype(args: Any, logger: Any) -> torch.dtype:
    """
    Resolves the inference floating point type from ``--precision``.

    Args:
        args (Any): parsed CLI arguments.
        logger (Any): python logger.

    Returns:
        torch.dtype: the inference dtype.
    """
    if args.precision == "16":
        return torch.float16
    if args.precision != "32":
        logger.info("Invalid precision. Using 32-bit precision.")
    return torch.float32


def build_autoencoder_from_specs(
    specs: dict[str, Any], device: str | torch.device, logger: Any
) -> torch.nn.Module:
    """
    Rebuilds the autoencoder stored in a latent diffusion checkpoint.

    Args:
        specs (dict[str, Any]): specifications read from the checkpoint.
        device (str | torch.device): device where the autoencoder is
            placed.
        logger (Any): python logger.

    Returns:
        torch.nn.Module: the autoencoder in evaluation mode.

    Raises:
        ValueError: if the checkpoint has no autoencoder configuration or
            checkpoint.
    """
    if specs["ae_config"] is None:
        raise ValueError(
            "The checkpoint does not contain an autoencoder configuration"
        )
    checkpoint = specs["ae_checkpoint"]
    if checkpoint is None:
        raise ValueError(
            "The checkpoint does not contain an autoencoder checkpoint"
        )
    return load_autoencoder(specs["ae_config"], checkpoint, device, logger)


def build_gan_from_specs(
    ckpt: dict[str, Any],
    specs: dict[str, Any],
    args: Any,
    logger: Any,
) -> torch.nn.Module:
    """
    Rebuilds a GAN from a checkpoint.

    The generator/discriminator configurations are read from the checkpoint
    metadata (stored by ``train_2d.py``/``train_3d.py``). Older checkpoints
    that do not contain them fall back to ``--config_file``.

    Args:
        ckpt (dict[str, Any]): loaded checkpoint.
        specs (dict[str, Any]): specifications from
            :func:`fetch_specifications`.
        args (Any): parsed CLI arguments.
        logger (Any): python logger.

    Returns:
        torch.nn.Module: the GAN in evaluation mode.

    Raises:
        ValueError: if the checkpoint has no generator/discriminator
            configuration and no ``--config_file`` is provided.
    """

    network_config = specs["network_config"]
    generator_config = specs["generator_config"]
    discriminator_config = specs["discriminator_config"]
    if generator_config is None or discriminator_config is None:
        if args.config_file is None:
            raise ValueError(
                "The checkpoint does not contain generator/discriminator "
                "configurations; use --config_file"
            )
        (
            network_config,
            generator_config,
            discriminator_config,
        ) = parse_config_gan(
            args.config_file,
            args.image_keys,
            args.input_image_keys,
            input_mask_keys=args.input_mask_keys,
            mask_classes=args.mask_classes,
            spatial_dims=args.spatial_dims or 2,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
        )
    transform_args = specs["transform_args"] or {}
    input_image_key = (
        "cat_conditioning"
        if transform_args.get("input_image_keys") is not None
        or transform_args.get("input_mask_keys") is not None
        else None
    )
    numerical_moments = specs["numerical_moments"]
    if numerical_moments is not None:
        numerical_moments = tuple(numerical_moments)
    network = get_gan_network(
        network_config=network_config,
        generator_config=generator_config,
        discriminator_config=discriminator_config,
        training_dataloader_call=None,
        input_image_key=input_image_key,
        categorical_specification=specs["cat_spec"],
        numerical_specification=specs["num_spec"],
        numerical_moments=numerical_moments,
        max_epochs=None,
        steps_per_epoch=None,
        pct_start=None,
    )
    load_checkpoint_to_model(network, ckpt, [], prefer_ema=True)
    logger.info("Loaded GAN checkpoint")
    torch.ones([1]).to("cuda" if "cuda" in args.dev else "cpu")
    if "cuda" in args.dev:
        network = network.to(args.dev)
    return network.eval()


def build_generation_network(
    ckpt: dict[str, Any],
    specs: dict[str, Any],
    args: Any,
    logger: Any,
) -> torch.nn.Module:
    """
    Rebuilds a diffusion or latent diffusion network from a checkpoint.

    The network configuration is read from the checkpoint metadata (or
    composed from ``--config_file`` when missing), the recipe/scheduler
    are resolved and the checkpoint weights (EMA weights preferred) are
    loaded.

    Args:
        ckpt (dict[str, Any]): loaded checkpoint.
        specs (dict[str, Any]): specifications from
            :func:`fetch_specifications`.
        args (Any): parsed CLI arguments.
        logger (Any): python logger.

    Returns:
        torch.nn.Module: the network in evaluation mode.

    Raises:
        ValueError: if the checkpoint has no network configuration and no
            ``--config_file`` is provided.
    """
    network_config = specs["network_config"]
    categorical_specification = specs["cat_spec"]
    numerical_specification = specs["num_spec"]
    transform_args = specs["transform_args"]
    model_type = specs["model_type"]
    with_conditioning = (
        args.cat_condition_keys is not None
        or args.num_condition_keys is not None
    )
    if network_config is None:
        if args.config_file is None:
            raise ValueError(
                "The checkpoint does not contain a network configuration; "
                "use --config_file"
            )
        network_config = compose(args.config_file, "diffusion", args.overrides)
        network_config["batch_size"] = return_first_not_none(
            args.batch_size, network_config.get("batch_size")
        )
        network_config["learning_rate"] = return_first_not_none(
            args.learning_rate, network_config.get("learning_rate")
        )
        network_config["with_conditioning"] = with_conditioning
        network_config["cross_attention_dim"] = (
            256 if with_conditioning else None
        )
    recipe_name = specs["recipe"] or ("ldm" if model_type == "ldm" else "ddpm")
    recipe = get_recipe(recipe_name)
    scheduler_config = {
        **recipe.scheduler_config,
        **(specs["scheduler_config"] or {}),
    }
    diffusion_steps = (
        specs["diffusion_steps"]
        or args.diffusion_steps
        or recipe.diffusion_steps
    )
    network_config.pop("reconstruction_weight", None)
    network_config["seed"] = args.seed
    network = get_generative_network(
        network_config=network_config,
        categorical_specification=categorical_specification,
        numerical_specification=numerical_specification,
        train_loader_call=None,
        max_epochs=None,
        warmup_steps=None,
        start_decay=None,
        diffusion_steps=diffusion_steps,
        scheduler_config=scheduler_config,
        uncondition_proba=0.0,
        concat_condition_key=(
            "cat_conditioning"
            if transform_args.get("input_image_keys") is not None
            or transform_args.get("input_mask_keys") is not None
            else None
        ),
    )
    load_checkpoint_to_model(network, ckpt, [], prefer_ema=True)
    torch.ones([1]).to("cuda" if "cuda" in args.dev else "cpu")
    if "cuda" in args.dev:
        network = network.to(args.dev)
    if model_type == "ldm":
        autoencoder = build_autoencoder_from_specs(specs, args.dev, logger)
        attach_autoencoder(network, autoencoder)
    return network.eval()


def generate_diffusion_samples(
    network: torch.nn.Module,
    images: torch.Tensor,
    size: list[int],
    args: Any,
    data: dict[str, Any],
    cat_condition: dict[str, str] | None,
    num_condition: dict[str, float] | None,
    inference_dtype: torch.dtype,
    device: str,
) -> torch.Tensor:
    """
    Generates a sample for each image in a batch (conditional generation
    with a diffusion model).

    Mirrors the dataset mode of ``generate.py``.

    Args:
        network (torch.nn.Module): generative network.
        images (torch.Tensor): input images ``[B, C, *spatial]``.
        size (list[int]): spatial size expected by the sampler.
        args (Any): parsed CLI arguments.
        data (dict[str, Any]): batch data.
        cat_condition (dict[str, str] | None): categorical condition
            overrides.
        num_condition (dict[str, float] | None): numerical condition
            overrides.
        inference_dtype (torch.dtype): inference floating point type.
        device (str): inference device.

    Returns:
        torch.Tensor: generated images ``[B, C, *spatial]``.
    """
    curr_cat, curr_num = build_conditions(
        args,
        data,
        cat_condition,
        num_condition,
        device,
        dtype=inference_dtype,
    )
    return network.generate_image(
        input_image=images.to(inference_dtype),
        size=size,
        n=1,
        skip_steps=args.skip_steps,
        cat_condition=curr_cat,
        num_condition=curr_num,
        uncondition_cat_idx=args.uncondition_cat_idx,
        uncondition_num_idx=args.uncondition_num_idx,
        guidance_strength=args.guidance_strength,
        concat_condition=(
            data["cat_conditioning"].to(device).to(inference_dtype)
            if "cat_conditioning" in data
            else None
        ),
    )


def generate_gan_samples(
    network: torch.nn.Module,
    images: torch.Tensor,
    args: Any,
    data: dict[str, Any],
    cat_condition: dict[str, str] | None,
    num_condition: dict[str, float] | None,
    device: str,
) -> torch.Tensor:
    """
    Generates a sample for each image in a batch with a GAN.

    The generator input is either the concatenated conditioning channels
    (image/mask-conditioned GANs) or noise. Categorical/numerical
    conditions are taken from the batch data (or overridden with
    ``--cat_condition``/``--num_condition``).

    Args:
        network (torch.nn.Module): GAN lightning module.
        images (torch.Tensor): input images ``[B, C, *spatial]``.
        args (Any): parsed CLI arguments.
        data (dict[str, Any]): batch data.
        cat_condition (dict[str, str] | None): categorical condition
            overrides.
        num_condition (dict[str, float] | None): numerical condition
            overrides.
        device (str): inference device.

    Returns:
        torch.Tensor: generated images ``[B, C, *spatial]``.
    """
    curr_cat, curr_num = build_conditions(
        args, data, cat_condition, num_condition, device
    )
    if "cat_conditioning" in data:
        input_tensor = torch.cat(
            [images, data["cat_conditioning"].to(device)], dim=1
        )
    else:
        input_tensor = network.generate_noise(x=images)
    image, _, _ = network.generate(
        input_tensor=input_tensor.to(device),
        class_target=curr_cat,
        reg_target=curr_num,
    )
    return image


def save_sitk_image(
    image: torch.Tensor,
    output_path: str,
    spacing: list[float] | None = None,
    metadata: dict[str, str] | None = None,
) -> None:
    """
    Saves a channel-first image tensor as a compressed ``.mha`` file.

    Args:
        image (torch.Tensor): channel-first image tensor with shape
            ``[C, H, W]`` (2D) or ``[C, H, W, D]`` (3D).
        output_path (str): output file path.
        spacing (list[float] | None, optional): image spacing. Defaults
            to None.
        metadata (dict[str, str] | None, optional): string metadata
            entries set on the image. Defaults to None.
    """
    sitk_image = sitk.GetImageFromArray(image_to_sitk_array(image))
    if spacing is not None:
        sitk_image.SetSpacing(spacing)
    if metadata is not None:
        for k, v in metadata.items():
            sitk_image.SetMetaData(k, v)
    sitk.WriteImage(sitk_image, output_path, useCompression=True)


def generate_unconditional_samples(
    network: torch.nn.Module,
    size: list[int],
    model_type: str | None,
    args: Any,
    inference_dtype: torch.dtype,
    logger: Any,
    cat_condition: dict[str, str] | None,
    num_condition: dict[str, float] | None,
    gen_accumulator: Any | None = None,
    feature_extractor: torch.nn.Module | None = None,
    save_path: str | None = None,
    spacing: list[float] | None = None,
    metadata: dict[str, str] | None = None,
    use_progress: bool = False,
) -> int:
    """
    Generates unconditional samples and accumulates their features.

    Mirrors the unconditional mode of ``generate.py``.

    Args:
        network (torch.nn.Module): generative network.
        size (list[int]): spatial size expected by the sampler.
        model_type (str | None): type of generative model.
        args (Any): parsed CLI arguments.
        inference_dtype (torch.dtype): inference floating point type.
        logger (Any): python logger.
        cat_condition (dict[str, str] | None): categorical conditions.
        num_condition (dict[str, float] | None): numerical conditions.
        gen_accumulator (Any | None, optional): generated feature
            accumulator (None if no distribution metrics are requested).
        feature_extractor (torch.nn.Module | None, optional): feature
            extractor. Defaults to None.
        save_path (str | None, optional): directory where samples are
            saved as ``{i}.mha`` files. Defaults to None (no saving).
        spacing (list[float] | None, optional): image spacing set on the
            saved files. Defaults to None.
        metadata (dict[str, str] | None, optional): string metadata
            entries set on the saved files. Defaults to None.
        use_progress (bool, optional): shows a progress bar while
            generating. Defaults to False.

    Returns:
        int: number of generated samples.
    """
    logger.info("Generating %s samples", args.n_samples_gen)
    cat_values = None
    if args.cat_condition_keys is not None:
        cat_values = [cat_condition[k] for k in args.cat_condition_keys]
    num_values = None
    if args.num_condition_keys is not None:
        num_values = [num_condition[k] for k in args.num_condition_keys]
        num_values = torch.as_tensor(
            [num_values], device=args.dev, dtype=inference_dtype
        )
    concat_condition = None
    if model_type != "gan":
        n_cond_channels = network.in_channels - network.out_channels
        if n_cond_channels > 0:
            concat_condition = torch.zeros(
                [1, n_cond_channels, *size],
                device=args.dev,
                dtype=inference_dtype,
            )
    sample_range = range(args.n_samples_gen)
    progress = None
    if use_progress:
        progress = get_progress(transient=True)
        progress.start()
        sample_range = progress.track(
            range(args.n_samples_gen), description="Generating images"
        )
    count = 0
    for i in sample_range:
        if model_type == "gan":
            # GANPL.generate replaces the channel dimension of the size
            # with the generator input channels and samples noise
            output, _, _ = network.generate(size=[1, 1] + list(size))
        else:
            output = network.generate_image(
                size=size,
                n=1,
                skip_steps=0,
                cat_condition=cat_values,
                num_condition=num_values,
                concat_condition=concat_condition,
            )
        output = output.detach().float().cpu()
        count += output.shape[0]
        if gen_accumulator is not None:
            gen_accumulator.add(output, feature_extractor)
        if save_path is not None:
            Path(save_path).mkdir(exist_ok=True, parents=True)
            save_sitk_image(
                output[0],
                os.path.join(save_path, f"{i}.mha"),
                spacing=spacing,
                metadata=metadata,
            )
    if progress is not None:
        progress.stop()
    return count


def build_conditions(
    args: Any,
    data: dict[str, Any],
    cat_condition: dict[str, str] | None,
    num_condition: dict[str, float] | None,
    device: str,
    dtype: torch.dtype = torch.float32,
) -> tuple[list[list[str]] | None, torch.Tensor | None]:
    """
    Builds the per-item categorical and numerical conditions for a batch.

    Conditions are taken from the batch data (or overridden with
    ``--cat_condition``/``--num_condition``).

    Args:
        args (Any): parsed CLI arguments.
        data (dict[str, Any]): batch data.
        cat_condition (dict[str, str] | None): categorical condition
            overrides.
        num_condition (dict[str, float] | None): numerical condition
            overrides.
        device (str): device for the numerical condition tensor.
        dtype (torch.dtype, optional): dtype of the numerical condition
            tensor. Defaults to torch.float32.

    Returns:
        tuple[list[list[str]] | None, torch.Tensor | None]: per-item
            categorical conditions (one entry per condition key) and the
            numerical condition tensor.
    """
    curr_cat, curr_num = None, None
    if args.cat_condition_keys is not None:
        curr_cat = [[] for _ in range(len(data["key"]))]
        for k in args.cat_condition_keys:
            for i in range(len(curr_cat)):
                if cat_condition is not None:
                    C = cat_condition.get(k, data.get(k, None)[0])
                else:
                    C = data.get(k, None)[0]
                curr_cat[i].append(C)
    if args.num_condition_keys is not None:
        curr_num = [[] for _ in range(len(data["key"]))]
        for k in args.num_condition_keys:
            for i in range(len(curr_num)):
                if num_condition is not None:
                    N = num_condition.get(k, data.get(k, None)[0])
                else:
                    N = data.get(k, None)[0]
                curr_num[i].append(N)
        curr_num = torch.as_tensor(curr_num, device=device, dtype=dtype)
    return curr_cat, curr_num


def get_conditional_specification(
    d: dict, cond_key: str, sort: bool = False
) -> list:
    """
    Returns the possible values of a conditioning key.

    Args:
        d (dict): dataset dictionary.
        cond_key (str): conditioning key.
        sort (bool, optional): whether to sort the values. Defaults to
            False.

    Returns:
        list: possible values of the conditioning key.
    """
    possible_values = []
    for k in d:
        if cond_key in d[k]:
            v = d[k][cond_key]
            if v not in possible_values:
                possible_values.append(d[k][cond_key])
    if sort:
        return sorted(possible_values)
    return possible_values
