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

The results are written to ``--metric_path`` as a JSON file with a
``per_image_metrics`` entry (per-image reconstruction metrics keyed by
image identifier) and a ``global`` entry with the average metrics
(per-channel values and the mean over channels for every metric).
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import monai
import numpy as np
import SimpleITK as sitk
import torch

from adell_mri.entrypoints.assemble_args import Parser
from adell_mri.entrypoints.generative._model_loading import (
    build_gan_from_specs,
    build_generation_network,
    fetch_specifications,
    generate_diffusion_samples,
    generate_gan_samples,
    generate_unconditional_samples,
    get_checkpoint_metadata,
    resolve_inference_dtype,
    save_sitk_image,
)
from adell_mri.entrypoints.generative.autoencoder import build_autoencoder
from adell_mri.entrypoints.generative.generate import resolve_generation_size
from adell_mri.modules.generative_metrics import (
    FeatureAccumulator,
    MedicalFeatureExtractor,
    ReconstructionMetrics,
    compute_cmmd,
    compute_fid,
    compute_kid,
    compute_memorization_metrics,
    compute_spatial_fid,
    to_channelwise_dict,
)
from adell_mri.transform_factory import GenerationTransforms
from adell_mri.utils.dataset import Dataset
from adell_mri.utils.dataset_filters import apply_excluded_ids, ensure_non_empty
from adell_mri.utils.generic_utils import (
    make_json_serializable,
    return_first_not_none,
    safe_collate,
)
from adell_mri.utils.logging import get_progress
from adell_mri.utils.parser import parse_args_with_params_from, parse_ids
from adell_mri.utils.python_logging import get_logger
from adell_mri.utils.torch_utils import (
    ensure_gpu_visibility,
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
    data_dict = apply_excluded_ids(data_dict, args.excluded_ids, logger)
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
    ensure_non_empty(data_dict, "testing", args.dataset_json, args.image_keys)
    datalist = data_dict.to_datalist(args.test_ids)
    logger.info("Evaluation set size=%s", len(datalist))
    return build_loader(args, datalist, transform_arguments, rng, logger)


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

    args = parse_args_with_params_from(parser, arguments)

    _, rng = get_generator_and_rng(args.seed)

    # load the model from the checkpoint (if any)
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
            network = build_autoencoder(specs["network_config"])
            load_checkpoint_to_model(network, ckpt, [], prefer_ema=True)
            logger.info("Loaded autoencoder checkpoint")
            ensure_gpu_visibility(args.dev)
            if "cuda" in args.dev:
                network = network.to(args.dev)
            network = network.eval()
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
    inference_dtype = resolve_inference_dtype(args, logger)
    cat_condition = None
    num_condition = None
    if args.cat_condition is not None:
        cat_condition = [c.split("=") for c in args.cat_condition]
        cat_condition = {k: v for k, v in cat_condition}
    if args.num_condition is not None:
        num_condition = [c.split("=") for c in args.num_condition]
        num_condition = {k: float(v) for k, v in num_condition}

    # resolve the feature extractor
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

    outputs = EvaluationOutputs()

    if args.checkpoint is not None and args.n_samples_gen is not None:
        # unconditional sampling mode
        if model_type not in SAMPLING_MODEL_TYPES:
            raise ValueError(
                "Unconditional sampling is only supported for diffusion, "
                "latent diffusion and GAN checkpoints"
            )
        if model_type == "gan":
            transform_args = specs["transform_args"] or {}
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
            outputs.real_features, outputs.gen_features = make_accumulators(
                args
            )
            real_loader = setup_real_data(
                args, specs["transform_args"], rng, logger
            )
            for data in real_loader:
                outputs.real_features.add(
                    data["image"].to(args.dev), feature_extractor
                )
                outputs.n_real += data["image"].shape[0]
        size = resolve_generation_size(
            model_type,
            latent_shape,
            (
                []
                if model_type == "ldm"
                else [
                    int(i)
                    for i in return_first_not_none(
                        args.crop_size, args.pad_size
                    )
                ]
            ),
        )
        with torch.inference_mode():
            outputs.n_generated = generate_unconditional_samples(
                network,
                size,
                model_type,
                args,
                inference_dtype,
                logger,
                cat_condition,
                num_condition,
                gen_accumulator=outputs.gen_features,
                feature_extractor=feature_extractor,
                save_path=args.output_path,
            )
    elif args.dataset_json is not None:
        # dataset mode: generate/reconstruct for every record
        transform_arguments = (
            specs["transform_args"]
            if specs is not None and specs["transform_args"] is not None
            else build_transform_arguments(args)
        )
        loader = setup_real_data(args, transform_arguments, rng, logger)
        size = None
        compute_reconstruction = (
            args.checkpoint is not None
            and model_type == "ae"
            and len(args.reconstruction_metrics) > 0
        )
        if (
            args.checkpoint is not None
            and model_type != "ae"
            and len(args.reconstruction_metrics) > 0
        ):
            logger.info(
                "Reconstruction metrics are only computed for models that "
                "reconstruct their inputs (autoencoders); skipping for "
                f"model type '{model_type}'"
            )
        progress = get_progress(transient=True)
        progress.start()
        for data in progress.track(loader):
            images = data["image"].to(args.dev)
            if (
                size is None
                and args.checkpoint is not None
                and model_type in DIFFUSION_MODEL_TYPES
            ):
                size = resolve_generation_size(
                    model_type, latent_shape, images.shape[2:]
                )
            if args.distribution_metrics or args.compute_memorization:
                if outputs.real_features is None:
                    (
                        outputs.real_features,
                        outputs.gen_features,
                    ) = make_accumulators(args)
                outputs.real_features.add(images, feature_extractor)
                outputs.n_real += images.shape[0]
            generated = None
            with torch.inference_mode():
                if args.checkpoint is None:
                    generated = None
                elif model_type == "ae":
                    generated = network.reconstruct(images)
                elif model_type == "gan":
                    generated = generate_gan_samples(
                        network,
                        images,
                        args,
                        data,
                        cat_condition,
                        num_condition,
                        args.dev,
                    )
                elif model_type in DIFFUSION_MODEL_TYPES:
                    generated = generate_diffusion_samples(
                        network,
                        images,
                        size,
                        args,
                        data,
                        cat_condition,
                        num_condition,
                        inference_dtype,
                        args.dev,
                    )
            if generated is None:
                continue
            generated = generated.detach().float()
            outputs.n_generated += generated.shape[0]
            if args.distribution_metrics:
                outputs.gen_features.add(generated, feature_extractor)
            if args.output_path is not None and args.checkpoint is not None:
                Path(args.output_path).mkdir(exist_ok=True, parents=True)
                spacing = specs["spacing"] if specs is not None else None
                for image, key in zip(generated, data["key"]):
                    output_image_path = os.path.join(
                        args.output_path, f"{key}_gen.mha"
                    )
                    if os.path.exists(output_image_path) and not args.overwrite:
                        continue
                    save_sitk_image(
                        image.cpu(), output_image_path, spacing=spacing
                    )
            if compute_reconstruction:
                if outputs.reconstruction_metrics is None:
                    outputs.reconstruction_metrics = ReconstructionMetrics(
                        metric_names=args.reconstruction_metrics,
                        spatial_dims=generated.ndim - 2,
                    )
                outputs.reconstruction_metrics.update(
                    generated,
                    images,
                    device=args.dev if "cuda" in args.dev else "cpu",
                    keys=list(data["key"]),
                )
        progress.stop()
    elif args.generated_dir is not None:
        if args.checkpoint is not None:
            raise ValueError(
                "--generated_dir cannot be combined with --checkpoint"
            )
        generated_paths = sorted(
            os.path.join(args.generated_dir, name)
            for name in os.listdir(args.generated_dir)
            if name.endswith("_gen.mha")
        )
        original_paths = [
            (
                gen_path.replace("_gen.mha", "_orig.mha")
                if os.path.exists(gen_path.replace("_gen.mha", "_orig.mha"))
                else None
            )
            for gen_path in generated_paths
        ]
        logger.info(
            "Found %s generated images (%s paired originals)",
            len(generated_paths),
            sum(1 for p in original_paths if p is not None),
        )
        if len(generated_paths) == 0:
            raise Exception(
                f"No generated images found in {args.generated_dir}"
            )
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
            outputs.real_features, outputs.gen_features = make_accumulators(
                args
            )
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
                gen_images,
                torch.stack(real_images, dim=0),
                device=args.dev if "cuda" in args.dev else "cpu",
                keys=[
                    os.path.basename(path).removesuffix("_gen.mha")
                    for path in generated_paths
                ],
            )
    else:
        raise Exception(
            "one of dataset_json (with optional --checkpoint), "
            "generated_dir or n_samples_gen should be specified"
        )

    # aggregate the metric results
    global_metrics: dict[str, Any] = {}
    if (
        args.distribution_metrics
        and outputs.real_features is not None
        and outputs.gen_features is not None
    ):
        n_channels = outputs.real_features.pooled[0].shape[1]
        for channel in range(n_channels):
            real_pooled = outputs.real_features.get_pooled(channel)
            gen_pooled = outputs.gen_features.get_pooled(channel)
            for name in args.distribution_metrics:
                if name == "fid":
                    value = float(compute_fid(real_pooled, gen_pooled))
                elif name == "spatial_fid":
                    value = float(
                        compute_spatial_fid(
                            outputs.real_features.get_maps(channel),
                            outputs.gen_features.get_maps(channel),
                        )
                    )
                elif name == "cmmd":
                    value = float(compute_cmmd(real_pooled, gen_pooled))
                elif name == "kid":
                    value = compute_kid(real_pooled, gen_pooled)[0]
                else:
                    raise ValueError(
                        f"Unsupported distribution metric '{name}'"
                    )
                global_metrics.setdefault(name, []).append(value)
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
            # build the training-set loader and accumulate its features
            data_dict = Dataset(args.dataset_json, rng=rng)
            for k in list(data_dict.keys()):
                data_dict[k] = {**data_dict[k], "key": k}
            train_ids = parse_ids(args.train_pids, output_format="list")
            train_datalist = data_dict.to_datalist(train_ids)
            train_loader = build_loader(
                args,
                train_datalist,
                build_transform_arguments(args),
                rng,
                logger,
            )
            train_accumulator = FeatureAccumulator(store_maps=False)
            for data in train_loader:
                train_accumulator.add(data["image"], feature_extractor)
            train_id_set = set(train_ids)
            evaluation_ids = (
                set(parse_ids(args.test_ids, output_format="list"))
                if args.test_ids is not None
                else None
            )
            if evaluation_ids is None or evaluation_ids.intersection(
                train_id_set
            ):
                logger.warning(
                    "The memorization metrics assume that the evaluation "
                    "set is disjoint from the training set (--test_ids vs "
                    "--train_pids); results may be biased otherwise"
                )
            n_channels = outputs.real_features.pooled[0].shape[1]
            for channel in range(n_channels):
                metrics = compute_memorization_metrics(
                    train_accumulator.get_pooled(channel),
                    outputs.real_features.get_pooled(channel),
                    outputs.gen_features.get_pooled(channel),
                    copy_percentile=args.copy_percentile,
                )
                for name, value in metrics.items():
                    global_metrics.setdefault(name, []).append(value)
    if outputs.reconstruction_metrics is not None:
        for name, values in outputs.reconstruction_metrics.compute().items():
            global_metrics[name] = values

    output = {
        "n_real_samples": outputs.n_real,
        "n_generated_samples": outputs.n_generated,
        "per_image_metrics": {},
        "global": {
            name: to_channelwise_dict(values)
            for name, values in global_metrics.items()
        },
    }
    if outputs.reconstruction_metrics is not None:
        output["per_image_metrics"] = {
            key: {
                name: to_channelwise_dict(values)
                for name, values in image_metrics.items()
            }
            for key, image_metrics in (
                outputs.reconstruction_metrics.compute_per_image().items()
            )
        }

    with open(args.metric_path, "w") as output_file:
        json.dump(make_json_serializable(output), output_file, indent=2)
    logger.info("Metrics written to %s", args.metric_path)
