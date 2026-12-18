"""
Tests generative models with distribution, reconstruction and memorization
metrics.

The distribution metrics (FID, spatial FID, CMMD and KID) are computed for
every model on features extracted with medical imaging backbones
(RadImageNet for 2D data, MedicalNet for 3D data) instead of the ImageNet
Inception network or CLIP. All distribution metrics are reported per
channel. Reconstruction metrics (LPIPS, SSIM, MS-SSIM, PSNR and MSE) are
computed for models trained to reconstruct a given output (autoencoders,
and paired references in pre-generated image directories).

The memorization metrics estimate whether the model recapitulates training
samples (mode collapse on training data) or generates new samples by
comparing generated nearest-neighbour distances in feature space against
training and held-out real data.

Evaluation can be run from a checkpoint (generating or reconstructing on
the fly) or from pre-generated images produced by ``adell generative
generate`` (``{id}_gen.mha`` files, optionally paired with ``{id}_orig.mha``
files saved with ``--keep_original``).
"""

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import monai
import numpy as np
import SimpleITK as sitk
import torch

from adell_mri.entrypoints.assemble_args import Parser
from adell_mri.entrypoints.generative.autoencoder import (
    attach_autoencoder,
    build_autoencoder,
)
from adell_mri.entrypoints.generative.generate import (
    build_autoencoder_from_specs,
    build_gan_from_specs,
    fetch_specifications,
    image_to_sitk_array,
    resolve_generation_size,
)
from adell_mri.entrypoints.generative.train_3d import return_first_not_none
from adell_mri.modules.diffusion.recipes import get_recipe
from adell_mri.modules.generative_metrics import (
    FeatureAccumulator,
    MedicalFeatureExtractor,
    ReconstructionMetrics,
    compute_cmmd,
    compute_fid,
    compute_kid,
    compute_memorization_metrics,
    compute_spatial_fid,
)
from adell_mri.transform_factory import GenerationTransforms
from adell_mri.utils.dataset import Dataset
from adell_mri.utils.generic_utils import safe_collate
from adell_mri.utils.network_factories import get_generative_network
from adell_mri.utils.parser import compose, get_params, merge_args, parse_ids
from adell_mri.utils.python_logging import get_logger
from adell_mri.utils.torch_utils import (
    get_generator_and_rng,
    load_checkpoint_to_model,
)

# Model types with diffusion model-like sampling
DIFFUSION_MODEL_TYPES = (None, "diffusion", "ldm")
# Model types supporting unconditional sampling
SAMPLING_MODEL_TYPES = (None, "diffusion", "ldm", "gan")


@dataclass
class ModelContext:
    """
    Loaded generative model and its generation settings.
    """

    network: torch.nn.Module | None
    specs: dict[str, Any] | None
    model_type: str | None
    latent_shape: tuple[int, ...] | None
    inference_dtype: torch.dtype
    cat_condition: dict[str, str] | None
    num_condition: dict[str, float] | None


@dataclass
class EvaluationOutputs:
    """
    Outputs of an evaluation mode: sample counts, the accumulated real
    and generated features and the reconstruction metric tracker.
    """

    n_real: int = 0
    n_generated: int = 0
    real_features: FeatureAccumulator | None = None
    gen_features: FeatureAccumulator | None = None
    reconstruction_metrics: ReconstructionMetrics | None = None


def load_sitk_image(path: str) -> torch.Tensor:
    """
    Loads a ``.mha`` file as a channel-first tensor.

    Args:
        path (str): path to the image.

    Returns:
        torch.Tensor: channel-first image tensor with shape ``[C, H, W]``
            (2D) or ``[C, D, H, W]`` (3D).

    Raises:
        ValueError: if the image has an unexpected number of dimensions.
    """
    array = sitk.GetArrayFromImage(sitk.ReadImage(path))
    if array.ndim == 3:
        # [H, W, C] -> [C, H, W]
        tensor = torch.from_numpy(array.transpose(2, 0, 1).copy())
    elif array.ndim == 4:
        # [D, H, W, C] -> [C, D, H, W]
        tensor = torch.from_numpy(array.transpose(3, 0, 1, 2).copy())
    else:
        raise ValueError(f"Expected a 2D or 3D image, got {array.ndim}D")
    return tensor.float()


def get_checkpoint_metadata(ckpt: dict[str, Any]) -> dict[str, Any]:
    """
    Reads the metadata stored by ``ModelCheckpointWithMetadata``.

    Args:
        ckpt (dict[str, Any]): loaded checkpoint.

    Returns:
        dict[str, Any]: checkpoint metadata.
    """
    callbacks = ckpt["callbacks"]
    callback = next(
        value
        for key, value in callbacks.items()
        if "ModelCheckpointWithMetadata" in key
    )
    return callback["metadata"]


def build_transform_arguments(args: Any) -> dict[str, Any]:
    """
    Builds the generation transform arguments from the CLI (used when no
    checkpoint is available, i.e. when testing pre-generated images).

    Args:
        args (Any): parsed CLI arguments.

    Returns:
        dict[str, Any]: transform arguments for
        :class:`adell_mri.transform_factory.GenerationTransforms`.
    """
    all_image_keys = (
        [*args.image_keys, *args.input_image_keys]
        if args.input_image_keys is not None
        else [*args.image_keys]
    )
    return {
        "keys": all_image_keys,
        "image_keys": args.image_keys,
        "input_image_keys": args.input_image_keys,
        "input_mask_keys": args.input_mask_keys,
        "mask_classes": args.mask_classes,
        "target_spacing": args.target_spacing,
        "crop_size": args.crop_size,
        "pad_size": args.pad_size,
        "cat_keys": args.cat_condition_keys,
        "num_keys": args.num_condition_keys,
    }


def build_loader(
    args: Any,
    datalist: list[dict],
    transform_arguments: dict[str, Any],
    rng: np.random.Generator,
    logger: Any,
) -> torch.utils.data.DataLoader:
    """
    Builds an evaluation loader over a list of records.

    Args:
        args (Any): parsed CLI arguments.
        datalist (list[dict]): records to evaluate.
        transform_arguments (dict[str, Any]): arguments for
            :class:`adell_mri.transform_factory.GenerationTransforms`.
        rng (np.random.Generator): random number generator.
        logger (Any): python logger.

    Returns:
        torch.utils.data.DataLoader: the evaluation loader.
    """
    transforms = GenerationTransforms(**transform_arguments).transforms()
    transforms.set_random_state(args.seed)
    dataset = monai.data.CacheDataset(
        datalist,
        transforms,
        cache_rate=args.cache_rate,
        num_workers=args.n_workers,
    )
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size or 1,
        shuffle=False,
        num_workers=args.n_workers,
        pin_memory=True,
        collate_fn=safe_collate,
    )


def setup_real_data(
    args: Any,
    transform_arguments: dict[str, Any],
    rng: np.random.Generator,
    logger: Any,
) -> torch.utils.data.DataLoader:
    """
    Builds the real data loader from the dataset JSON.

    Args:
        args (Any): parsed CLI arguments.
        transform_arguments (dict[str, Any]): arguments for
            :class:`adell_mri.transform_factory.GenerationTransforms`.
        rng (np.random.Generator): random number generator.
        logger (Any): python logger.

    Returns:
        torch.utils.data.DataLoader: the evaluation loader.

    Raises:
        Exception: if no data is available after filtering.
    """
    logger.info("Setting up transforms...")
    data_dict = Dataset(args.dataset_json, rng=rng)
    for k in list(data_dict.keys()):
        data_dict[k] = {**data_dict[k], "key": k}
    if args.excluded_ids is not None:
        args.excluded_ids = parse_ids(args.excluded_ids, output_format="list")
        logger.info("Removing IDs specified in --excluded_ids")
        prev_len = len(data_dict)
        data_dict.subsample_dataset(excluded_key_list=args.excluded_ids)
        logger.info("Removed %s IDs", prev_len - len(data_dict))
    presence_keys = [*args.image_keys]
    if args.cat_condition_keys is not None:
        presence_keys.extend(args.cat_condition_keys)
    if args.num_condition_keys is not None:
        presence_keys.extend(args.num_condition_keys)
    if args.input_image_keys is not None:
        presence_keys.extend(args.input_image_keys)
    if args.input_mask_keys is not None:
        presence_keys.extend(args.input_mask_keys)
    data_dict.filter_dictionary(
        filters_presence=presence_keys,
        filters=args.filter_on_keys,
    )
    if args.cat_condition_keys:
        data_dict.apply(str, args.cat_condition_keys)
    if args.subsample_size is not None:
        data_dict.subsample_dataset(args.subsample_size)
    if len(data_dict) == 0:
        raise Exception(
            f"No data available for testing (dataset={args.dataset_json}; "
            f"keys={args.image_keys})"
        )
    datalist = data_dict.to_datalist(args.test_ids)
    logger.info("Evaluation set size=%s", len(datalist))
    return build_loader(args, datalist, transform_arguments, rng, logger)


def setup_train_datalist(
    args: Any, rng: np.random.Generator, logger: Any
) -> list[dict]:
    """
    Builds the training data list for the memorization metrics.

    Args:
        args (Any): parsed CLI arguments.
        rng (np.random.Generator): random number generator.
        logger (Any): python logger.

    Returns:
        list[dict]: training records.
    """
    data_dict = Dataset(args.dataset_json, rng=rng)
    for k in list(data_dict.keys()):
        data_dict[k] = {**data_dict[k], "key": k}
    train_ids = parse_ids(args.train_pids, output_format="list")
    return data_dict.to_datalist(train_ids)


def list_generated_pairs(
    generated_dir: str,
) -> tuple[list[str], list[str]]:
    """
    Lists generated images and their paired originals.

    Args:
        generated_dir (str): directory containing ``{id}_gen.mha`` files
            and optionally ``{id}_orig.mha`` files.

    Returns:
        tuple[list[str], list[str]]: sorted generated image paths and the
            corresponding original paths (None if no original exists).
    """
    generated_paths = sorted(
        os.path.join(generated_dir, name)
        for name in os.listdir(generated_dir)
        if name.endswith("_gen.mha")
    )
    original_paths = []
    for gen_path in generated_paths:
        orig_path = gen_path.replace("_gen.mha", "_orig.mha")
        original_paths.append(orig_path if os.path.exists(orig_path) else None)
    return generated_paths, original_paths


def save_generated_images(
    generated: torch.Tensor,
    keys: list[str],
    spacing: list[float] | None,
    output_path: str,
    overwrite: bool,
) -> None:
    """
    Saves generated images as ``.mha`` files.

    Args:
        generated (torch.Tensor): generated images ``[B, C, *spatial]``.
        keys (list[str]): identifiers of the generated images.
        spacing (list[float] | None): image spacing from the checkpoint.
        output_path (str): output directory.
        overwrite (bool): whether to overwrite existing files.
    """
    Path(output_path).mkdir(exist_ok=True, parents=True)
    for image, key in zip(generated, keys):
        output_file = os.path.join(output_path, f"{key}_gen.mha")
        if os.path.exists(output_file) and not overwrite:
            continue
        sitk_image = sitk.GetImageFromArray(image_to_sitk_array(image))
        if spacing is not None:
            sitk_image.SetSpacing(spacing)
        sitk.WriteImage(sitk_image, output_file, useCompression=True)


def build_generation_network(
    ckpt: dict[str, Any],
    specs: dict[str, Any],
    args: Any,
    logger: Any,
) -> torch.nn.Module:
    """
    Rebuilds a diffusion or latent diffusion network from a checkpoint.

    Mirrors the network construction of ``generate.py``: the network
    configuration is read from the checkpoint metadata (or composed from
    ``--config_file`` when missing), the recipe/scheduler are resolved and
    the checkpoint weights (EMA weights preferred) are loaded.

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


def build_autoencoder_from_checkpoint(
    ckpt: dict[str, Any],
    specs: dict[str, Any],
    args: Any,
    logger: Any,
) -> torch.nn.Module:
    """
    Rebuilds an autoencoder (or variational autoencoder) from a checkpoint.

    Args:
        ckpt (dict[str, Any]): loaded checkpoint.
        specs (dict[str, Any]): specifications from
            :func:`fetch_specifications`.
        args (Any): parsed CLI arguments.
        logger (Any): python logger.

    Returns:
        torch.nn.Module: the autoencoder in evaluation mode.
    """
    network = build_autoencoder(specs["network_config"])
    load_checkpoint_to_model(network, ckpt, [], prefer_ema=True)
    logger.info("Loaded autoencoder checkpoint")
    torch.ones([1]).to("cuda" if "cuda" in args.dev else "cpu")
    if "cuda" in args.dev:
        network = network.to(args.dev)
    return network.eval()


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


def generate_samples(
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


def generate_unconditional_samples(
    network: torch.nn.Module,
    size: list[int],
    model_type: str | None,
    args: Any,
    inference_dtype: torch.dtype,
    gen_accumulator: FeatureAccumulator | None,
    feature_extractor: torch.nn.Module | None,
    logger: Any,
    cat_condition: dict[str, str] | None,
    num_condition: dict[str, float] | None,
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
        gen_accumulator (FeatureAccumulator | None): generated feature
            accumulator (None if no distribution metrics are requested).
        feature_extractor (torch.nn.Module | None): feature extractor.
        logger (Any): python logger.
        cat_condition (dict[str, str] | None): categorical conditions.
        num_condition (dict[str, float] | None): numerical conditions.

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
    count = 0
    for i in range(args.n_samples_gen):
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
        if args.output_path is not None:
            Path(args.output_path).mkdir(exist_ok=True, parents=True)
            sitk_image = sitk.GetImageFromArray(image_to_sitk_array(output[0]))
            sitk.WriteImage(
                sitk_image,
                os.path.join(args.output_path, f"{i}.mha"),
                useCompression=True,
            )
    return count


def compute_distribution_metrics(
    real_accumulator: FeatureAccumulator,
    gen_accumulator: FeatureAccumulator,
    metric_names: list[str],
) -> dict[str, list[float]]:
    """
    Computes the per-channel distribution metrics.

    Args:
        real_accumulator (FeatureAccumulator): real data features.
        gen_accumulator (FeatureAccumulator): generated data features.
        metric_names (list[str]): metrics to compute (``fid``,
            ``spatial_fid``, ``cmmd``, ``kid``).

    Returns:
        dict[str, list[float]]: mapping from metric name to per-channel
            values.
    """
    n_channels = real_accumulator.pooled[0].shape[1]
    results: dict[str, list[float]] = {}
    for channel in range(n_channels):
        real_pooled = real_accumulator.get_pooled(channel)
        gen_pooled = gen_accumulator.get_pooled(channel)
        for name in metric_names:
            if name == "fid":
                value = float(compute_fid(real_pooled, gen_pooled))
            elif name == "spatial_fid":
                value = float(
                    compute_spatial_fid(
                        real_accumulator.get_maps(channel),
                        gen_accumulator.get_maps(channel),
                    )
                )
            elif name == "cmmd":
                value = float(compute_cmmd(real_pooled, gen_pooled))
            elif name == "kid":
                value = compute_kid(real_pooled, gen_pooled)[0]
            else:
                raise ValueError(f"Unsupported distribution metric '{name}'")
            results.setdefault(name, []).append(value)
    return results


def compute_memorization_results(
    args: Any,
    rng: np.random.Generator,
    feature_extractor: torch.nn.Module,
    real_accumulator: FeatureAccumulator,
    gen_accumulator: FeatureAccumulator,
    logger: Any,
) -> dict[str, list[float]]:
    """
    Computes the per-channel memorization metrics.

    The held-out real set is the evaluation set (``--dataset_json`` with
    ``--test_ids`` or, by default, all data); the training set is given by
    ``--train_pids``. The evaluation set should not overlap with the
    training set.

    Args:
        args (Any): parsed CLI arguments.
        rng (np.random.Generator): random number generator.
        feature_extractor (torch.nn.Module): feature extractor.
        real_accumulator (FeatureAccumulator): evaluation set features.
        gen_accumulator (FeatureAccumulator): generated features.
        logger (Any): python logger.

    Returns:
        dict[str, list[float]]: mapping from metric name to per-channel
            values.
    """
    train_datalist = setup_train_datalist(args, rng, logger)
    loader = build_loader(
        args,
        train_datalist,
        build_transform_arguments(args),
        rng,
        logger,
    )
    train_accumulator = FeatureAccumulator(store_maps=False)
    for data in loader:
        train_accumulator.add(data["image"], feature_extractor)
    train_ids = set(parse_ids(args.train_pids, output_format="list"))
    evaluation_ids = (
        set(parse_ids(args.test_ids, output_format="list"))
        if args.test_ids is not None
        else None
    )
    if evaluation_ids is None or evaluation_ids.intersection(train_ids):
        logger.warning(
            "The memorization metrics assume that the evaluation set is "
            "disjoint from the training set (--test_ids vs --train_pids); "
            "results may be biased otherwise"
        )
    n_channels = real_accumulator.pooled[0].shape[1]
    results: dict[str, list[float]] = {}
    for channel in range(n_channels):
        metrics = compute_memorization_metrics(
            train_accumulator.get_pooled(channel),
            real_accumulator.get_pooled(channel),
            gen_accumulator.get_pooled(channel),
            copy_percentile=args.copy_percentile,
        )
        for name, value in metrics.items():
            results.setdefault(name, []).append(value)
    return results


def write_metrics_rows(
    output_file: Any, results: dict[str, Any], prefix: str = ""
) -> None:
    """
    Writes metric rows to the metrics CSV file.

    Every metric is written once per channel (``{name}_ch{c}``) and once
    as an average over channels (``{name}_mean``).

    Args:
        output_file (Any): file object open for writing.
        results (dict[str, Any]): mapping from metric name to a list of
            per-channel values (or a scalar).
        prefix (str, optional): prefix for the metric names. Defaults to
            "".
    """
    for name, values in results.items():
        if isinstance(values, (int, float)):
            output_file.write(f"{prefix}{name},{values}\n")
            continue
        for channel, value in enumerate(values):
            output_file.write(f"{prefix}{name}_ch{channel},{value}\n")
        finite_values = [v for v in values if v is not None]
        if len(finite_values) > 0:
            output_file.write(f"{prefix}{name}_mean,{np.mean(finite_values)}\n")


def load_model_context(args: Any, logger: Any) -> ModelContext:
    """
    Loads the generative model from the checkpoint (if any) and resolves
    the generation settings.

    Args:
        args (Any): parsed CLI arguments.
        logger (Any): python logger.

    Returns:
        ModelContext: the model context (with ``network=None`` when no
            checkpoint is provided).
    """
    network = None
    specs = None
    model_type = None
    latent_shape = None
    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint[0], weights_only=False)
        metadata = get_checkpoint_metadata(ckpt)
        model_type = metadata.get("model_type")
        if model_type == "ae":
            # autoencoder checkpoints only store the model type and the
            # parsed configuration (no transform arguments); transforms
            # are built from the CLI arguments instead
            specs = {
                "network_config": metadata.get("ae_config"),
                "model_type": "ae",
                "transform_args": None,
                "spacing": None,
            }
            network = build_autoencoder_from_checkpoint(
                ckpt, specs, args, logger
            )
        else:
            specs = fetch_specifications(ckpt)
            model_type = specs["model_type"]
            if model_type in DIFFUSION_MODEL_TYPES:
                network = build_generation_network(ckpt, specs, args, logger)
                if model_type == "ldm":
                    latent_shape = (
                        tuple(specs["latent_shape"])
                        if specs["latent_shape"] is not None
                        else None
                    )
            elif model_type == "gan":
                network = build_gan_from_specs(ckpt, specs, args, logger)
            else:
                raise ValueError(
                    f"Checkpoint model type '{model_type}' is not "
                    "supported. Test pre-generated images with "
                    "--generated_dir instead."
                )
    if args.precision == "16":
        inference_dtype = torch.float16
    else:
        if args.precision != "32":
            logger.info("Invalid precision. Using 32-bit precision.")
        inference_dtype = torch.float32
    cat_condition = None
    num_condition = None
    if args.cat_condition is not None:
        cat_condition = [c.split("=") for c in args.cat_condition]
        cat_condition = {k: v for k, v in cat_condition}
    if args.num_condition is not None:
        num_condition = [c.split("=") for c in args.num_condition]
        num_condition = {k: float(v) for k, v in num_condition}
    return ModelContext(
        network=network,
        specs=specs,
        model_type=model_type,
        latent_shape=latent_shape,
        inference_dtype=inference_dtype,
        cat_condition=cat_condition,
        num_condition=num_condition,
    )


def resolve_feature_extractor(
    args: Any, feature_extractor: torch.nn.Module | None, logger: Any
) -> torch.nn.Module | None:
    """
    Resolves the feature extractor to use for the distribution metrics.

    Args:
        args (Any): parsed CLI arguments.
        feature_extractor (torch.nn.Module | None): pre-built feature
            extractor (used for testing).
        logger (Any): python logger.

    Returns:
        torch.nn.Module | None: the feature extractor on the evaluation
            device, or None if none is available.
    """
    if feature_extractor is None and args.feature_extractor is not None:
        feature_extractor = MedicalFeatureExtractor(
            net_name=args.feature_extractor,
            cache_dir=args.cache_dir,
            max_slices=args.max_feature_slices,
        )
    if feature_extractor is not None:
        feature_extractor = feature_extractor.to(
            args.dev if "cuda" in args.dev else "cpu"
        )
    return feature_extractor


def make_accumulators(
    args: Any,
) -> tuple[FeatureAccumulator, FeatureAccumulator]:
    """
    Creates the real and generated feature accumulators.

    Feature maps are stored when the spatial FID is requested.

    Args:
        args (Any): parsed CLI arguments.

    Returns:
        tuple[FeatureAccumulator, FeatureAccumulator]: the real and
            generated feature accumulators.
    """
    store_maps = "spatial_fid" in args.distribution_metrics
    return (
        FeatureAccumulator(store_maps=store_maps),
        FeatureAccumulator(store_maps=store_maps),
    )


def accumulate_real_features(
    outputs: EvaluationOutputs,
    args: Any,
    images: torch.Tensor,
    feature_extractor: torch.nn.Module,
) -> None:
    """
    Accumulates the features of a batch of real images.

    Args:
        outputs (EvaluationOutputs): evaluation outputs to update.
        args (Any): parsed CLI arguments.
        images (torch.Tensor): real images ``[B, C, *spatial]``.
        feature_extractor (torch.nn.Module): feature extractor.
    """
    if args.distribution_metrics or args.compute_memorization:
        if outputs.real_features is None:
            outputs.real_features, outputs.gen_features = make_accumulators(
                args
            )
        outputs.real_features.add(images, feature_extractor)
        outputs.n_real += images.shape[0]


def evaluate_unconditional(
    args: Any,
    context: ModelContext,
    feature_extractor: torch.nn.Module | None,
    rng: np.random.Generator,
    logger: Any,
) -> EvaluationOutputs:
    """
    Evaluates a checkpoint with unconditional sampling.

    The real reference set is read from ``--dataset_json`` when
    distribution or memorization metrics are requested.

    Args:
        args (Any): parsed CLI arguments.
        context (ModelContext): model context.
        feature_extractor (torch.nn.Module | None): feature extractor.
        rng (np.random.Generator): random number generator.
        logger (Any): python logger.

    Returns:
        EvaluationOutputs: evaluation outputs.

    Raises:
        ValueError: if the model type does not support unconditional
            sampling or no real reference set is provided.
    """
    outputs = EvaluationOutputs()
    if context.model_type not in SAMPLING_MODEL_TYPES:
        raise ValueError(
            "Unconditional sampling is only supported for diffusion, "
            "latent diffusion and GAN checkpoints"
        )
    if context.model_type == "gan":
        transform_args = context.specs["transform_args"] or {}
        if (
            transform_args.get("input_image_keys") is not None
            or transform_args.get("input_mask_keys") is not None
        ):
            raise ValueError(
                "Unconditional sampling is not supported for "
                "image/mask-conditioned GANs; use --dataset_json with "
                "conditioning instead"
            )
    if args.distribution_metrics or args.compute_memorization:
        if args.dataset_json is None:
            raise ValueError(
                "Distribution metrics require a real reference set; "
                "specify --dataset_json"
            )
        outputs.real_features, outputs.gen_features = make_accumulators(args)
        real_loader = setup_real_data(
            args, context.specs["transform_args"], rng, logger
        )
        for data in real_loader:
            outputs.real_features.add(
                data["image"].to(args.dev), feature_extractor
            )
            outputs.n_real += data["image"].shape[0]
    size = resolve_generation_size(
        context.model_type,
        context.latent_shape,
        (
            []
            if context.model_type == "ldm"
            else [
                int(i)
                for i in return_first_not_none(args.crop_size, args.pad_size)
            ]
        ),
    )
    outputs.n_generated = generate_unconditional_samples(
        context.network,
        size,
        context.model_type,
        args,
        context.inference_dtype,
        outputs.gen_features,
        feature_extractor,
        logger,
        context.cat_condition,
        context.num_condition,
    )
    return outputs


def evaluate_from_dataset(
    args: Any,
    context: ModelContext,
    feature_extractor: torch.nn.Module | None,
    rng: np.random.Generator,
    logger: Any,
) -> EvaluationOutputs:
    """
    Evaluates with a real reference set from ``--dataset_json``.

    Autoencoder checkpoints reconstruct every input (paired reconstruction
    metrics); diffusion and GAN checkpoints generate a sample for every
    input (distribution metrics only).

    Args:
        args (Any): parsed CLI arguments.
        context (ModelContext): model context.
        feature_extractor (torch.nn.Module | None): feature extractor.
        rng (np.random.Generator): random number generator.
        logger (Any): python logger.

    Returns:
        EvaluationOutputs: evaluation outputs.
    """
    outputs = EvaluationOutputs()
    transform_arguments = (
        context.specs["transform_args"]
        if context.specs is not None
        and context.specs["transform_args"] is not None
        else build_transform_arguments(args)
    )
    loader = setup_real_data(args, transform_arguments, rng, logger)
    size = None
    compute_reconstruction = (
        args.checkpoint is not None
        and context.model_type == "ae"
        and len(args.reconstruction_metrics) > 0
    )
    if (
        args.checkpoint is not None
        and context.model_type != "ae"
        and len(args.reconstruction_metrics) > 0
    ):
        logger.info(
            "Reconstruction metrics are only computed for models that "
            "reconstruct their inputs (autoencoders); skipping for model "
            f"type '{context.model_type}'"
        )
    for data in loader:
        images = data["image"].to(args.dev)
        if (
            size is None
            and args.checkpoint is not None
            and context.model_type in DIFFUSION_MODEL_TYPES
        ):
            size = resolve_generation_size(
                context.model_type, context.latent_shape, images.shape[2:]
            )
        accumulate_real_features(outputs, args, images, feature_extractor)
        generated = generate_dataset_samples(args, context, images, data, size)
        if generated is None:
            continue
        generated = generated.detach().float().cpu()
        outputs.n_generated += generated.shape[0]
        if args.distribution_metrics:
            outputs.gen_features.add(generated, feature_extractor)
        if args.output_path is not None and args.checkpoint is not None:
            save_generated_images(
                generated,
                data["key"],
                context.specs["spacing"] if context.specs is not None else None,
                args.output_path,
                args.overwrite,
            )
        if compute_reconstruction:
            if outputs.reconstruction_metrics is None:
                outputs.reconstruction_metrics = ReconstructionMetrics(
                    metric_names=args.reconstruction_metrics,
                    spatial_dims=generated.ndim - 2,
                )
            outputs.reconstruction_metrics.update(generated, images.cpu())
    return outputs


def generate_dataset_samples(
    args: Any,
    context: ModelContext,
    images: torch.Tensor,
    data: dict[str, Any],
    size: list[int] | None,
) -> torch.Tensor | None:
    """
    Generates (or reconstructs) one output per input image.

    Args:
        args (Any): parsed CLI arguments.
        context (ModelContext): model context.
        images (torch.Tensor): input images ``[B, C, *spatial]``.
        data (dict[str, Any]): batch data.
        size (list[int] | None): spatial size expected by the sampler
            (diffusion models).

    Returns:
        torch.Tensor | None: generated/reconstructed images, or None if
            no checkpoint is provided.

    Raises:
        ValueError: if the model type is not supported.
    """
    if args.checkpoint is None:
        return None
    model_type = context.model_type
    if model_type == "ae":
        return context.network.reconstruct(images)
    if model_type == "gan":
        return generate_gan_samples(
            context.network,
            images,
            args,
            data,
            context.cat_condition,
            context.num_condition,
            args.dev,
        )
    if model_type in DIFFUSION_MODEL_TYPES:
        return generate_samples(
            context.network,
            images,
            size,
            args,
            data,
            context.cat_condition,
            context.num_condition,
            context.inference_dtype,
            args.dev,
        )
    raise ValueError(f"Unsupported model type '{model_type}'")


def evaluate_generated_dir(
    args: Any,
    feature_extractor: torch.nn.Module | None,
    logger: Any,
) -> EvaluationOutputs:
    """
    Evaluates pre-generated images (from ``adell generative generate``).

    The real reference set is either the paired originals
    (``{id}_orig.mha``) or the dataset JSON.

    Args:
        args (Any): parsed CLI arguments.
        feature_extractor (torch.nn.Module | None): feature extractor.
        logger (Any): python logger.

    Returns:
        EvaluationOutputs: evaluation outputs.

    Raises:
        Exception: if no generated images are found.
        ValueError: if no real reference set is available.
    """
    outputs = EvaluationOutputs()
    generated_paths, original_paths = list_generated_pairs(args.generated_dir)
    logger.info(
        "Found %s generated images (%s paired originals)",
        len(generated_paths),
        sum(1 for p in original_paths if p is not None),
    )
    if len(generated_paths) == 0:
        raise Exception(f"No generated images found in {args.generated_dir}")
    gen_images = torch.stack(
        [load_sitk_image(path) for path in generated_paths], dim=0
    )
    real_images = [
        load_sitk_image(path) for path in original_paths if path is not None
    ]
    if (args.distribution_metrics or args.compute_memorization) and len(
        real_images
    ) == 0:
        raise ValueError(
            "Distribution metrics require a real reference set; "
            "provide --dataset_json or paired originals "
            "({id}_orig.mha files saved with --keep_original)"
        )
    if args.distribution_metrics or args.compute_memorization:
        outputs.real_features, outputs.gen_features = make_accumulators(args)
        outputs.real_features.add(
            torch.stack(real_images, dim=0), feature_extractor
        )
        outputs.gen_features.add(gen_images, feature_extractor)
        outputs.n_real = len(real_images)
        outputs.n_generated = gen_images.shape[0]
    if len(real_images) > 0 and len(args.reconstruction_metrics) > 0:
        outputs.reconstruction_metrics = ReconstructionMetrics(
            metric_names=args.reconstruction_metrics,
            spatial_dims=gen_images.ndim - 2,
        )
        outputs.reconstruction_metrics.update(
            gen_images, torch.stack(real_images, dim=0)
        )
    return outputs


def finalize_results(
    args: Any,
    rng: np.random.Generator,
    outputs: EvaluationOutputs,
    feature_extractor: torch.nn.Module | None,
    logger: Any,
) -> dict[str, Any]:
    """
    Aggregates all metric results from the evaluation outputs.

    Args:
        args (Any): parsed CLI arguments.
        rng (np.random.Generator): random number generator.
        outputs (EvaluationOutputs): evaluation outputs.
        feature_extractor (torch.nn.Module | None): feature extractor.
        logger (Any): python logger.

    Returns:
        dict[str, Any]: mapping from metric name to per-channel values
            (or scalars for the sample counts).
    """
    results: dict[str, Any] = {
        "n_real_samples": outputs.n_real,
        "n_generated_samples": outputs.n_generated,
    }
    if (
        args.distribution_metrics
        and outputs.real_features is not None
        and outputs.gen_features is not None
    ):
        results.update(
            compute_distribution_metrics(
                outputs.real_features,
                outputs.gen_features,
                args.distribution_metrics,
            )
        )
    if (
        args.compute_memorization
        and outputs.real_features is not None
        and outputs.gen_features is not None
    ):
        if args.train_pids is None:
            logger.warning(
                "--compute_memorization requires --train_pids "
                "(the IDs used for training); skipping memorization metrics"
            )
        else:
            results.update(
                compute_memorization_results(
                    args,
                    rng,
                    feature_extractor,
                    outputs.real_features,
                    outputs.gen_features,
                    logger,
                )
            )
    if outputs.reconstruction_metrics is not None:
        for name, values in outputs.reconstruction_metrics.compute().items():
            results[name] = values
    return results


def main(arguments, feature_extractor: torch.nn.Module | None = None):
    """
    Tests generative models with distribution, reconstruction and
    memorization metrics.

    Three evaluation modes are supported:

    1. ``--checkpoint --dataset_json``: generates (diffusion/latent
       diffusion/GAN) or reconstructs (autoencoders) for every record in
       the dataset. Reconstruction metrics are computed against the input
       images for autoencoder checkpoints.
    2. ``--generated_dir``: evaluates pre-generated images (from ``adell
       generative generate``). The real reference set is either the
       dataset JSON or the paired originals (``{id}_orig.mha``).
    3. ``--checkpoint --n_samples_gen``: unconditional sampling.
       Distribution metrics require ``--dataset_json`` as the real
       reference set.

    Args:
        arguments (list[str]): CLI arguments.
        feature_extractor (torch.nn.Module, optional): pre-built feature
            extractor (must expose ``extract_pooled`` and
            ``extract_feature_maps``). Used for testing; if None, the
            extractor is built from ``--feature_extractor``. If no
            extractor is available, the distribution (and memorization)
            metrics are skipped with a warning. Defaults to None.
    """
    logger = get_logger(__name__)
    parser = Parser()

    parser.add_argument_by_key(
        [
            ("dataset_json", "dataset_json", {"required": False}),
            ("image_keys", "image_keys", {"required": False}),
            "params_from",
            "test_ids",
            "train_pids",
            "filter_on_keys",
            "excluded_ids",
            "input_image_keys",
            "input_mask_keys",
            "mask_classes",
            "cat_condition_keys",
            "num_condition_keys",
            "uncondition_cat_idx",
            "uncondition_num_idx",
            "cat_condition",
            "num_condition",
            "guidance_strength",
            "cache_rate",
            "subsample_size",
            "target_spacing",
            "pad_size",
            "crop_size",
            ("config_file", "config_file", {"required": False}),
            "overrides",
            "dev",
            "n_workers",
            "seed",
            "precision",
            "checkpoint",
            "batch_size",
            "learning_rate",
            "diffusion_steps",
            "skip_steps",
            ("n_samples_gen", "n_samples_gen", {"default": None}),
            "overwrite",
            "generated_dir",
            "feature_extractor",
            "cache_dir",
            "distribution_metrics",
            "reconstruction_metrics",
            "compute_memorization",
            "copy_percentile",
            "cmmd_sigma",
            "max_feature_slices",
            ("output_path", "output_path", {"default": None}),
            "metric_path",
        ]
    )

    args = parser.parse_args(arguments)

    if args.params_from is not None:
        param_dict = get_params(args.params_from)
        args = merge_args(args, param_dict, sys.argv[1:])

    _, rng = get_generator_and_rng(args.seed)

    output_file = open(args.metric_path, "w")

    context = load_model_context(args, logger)
    feature_extractor = resolve_feature_extractor(
        args, feature_extractor, logger
    )
    if feature_extractor is None and (
        len(args.distribution_metrics) > 0 or args.compute_memorization
    ):
        logger.warning(
            "No feature extractor available (--feature_extractor); "
            "skipping the distribution metrics"
        )
        args.distribution_metrics = []
        if args.compute_memorization:
            logger.warning(
                "The memorization metrics also require a feature "
                "extractor; skipping them as well"
            )
            args.compute_memorization = False

    if args.checkpoint is not None and args.n_samples_gen is not None:
        outputs = evaluate_unconditional(
            args, context, feature_extractor, rng, logger
        )
    elif args.dataset_json is not None:
        outputs = evaluate_from_dataset(
            args, context, feature_extractor, rng, logger
        )
    elif args.generated_dir is not None:
        if args.checkpoint is not None:
            raise ValueError(
                "--generated_dir cannot be combined with --checkpoint"
            )
        outputs = evaluate_generated_dir(args, feature_extractor, logger)
    else:
        raise Exception(
            "one of dataset_json (with optional --checkpoint), "
            "generated_dir or n_samples_gen should be specified"
        )

    results = finalize_results(args, rng, outputs, feature_extractor, logger)

    write_metrics_rows(output_file, results)
    output_file.close()
    logger.info("Metrics written to %s", args.metric_path)
