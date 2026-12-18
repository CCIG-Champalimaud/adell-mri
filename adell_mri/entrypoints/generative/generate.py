import os
from pathlib import Path

import monai
import SimpleITK as sitk
import torch

from adell_mri.entrypoints.assemble_args import Parser
from adell_mri.entrypoints.generative._model_loading import (
    build_gan_from_specs,
    build_generation_network,
    fetch_specifications,
    generate_diffusion_samples,
    generate_gan_samples,
    image_to_sitk_array,
    resolve_inference_dtype,
)
from adell_mri.transform_factory import GenerationTransforms
from adell_mri.utils.dataset import Dataset
from adell_mri.utils.dataset_filters import apply_excluded_ids, ensure_non_empty
from adell_mri.utils.generic_utils import return_first_not_none, safe_collate
from adell_mri.utils.logging import get_progress
from adell_mri.utils.parser import parse_args_with_params_from
from adell_mri.utils.pl_utils import get_devices, resolve_n_devices
from adell_mri.utils.python_logging import get_logger
from adell_mri.utils.torch_utils import get_generator_and_rng


def resolve_generation_size(
    model_type: str | None,
    latent_shape: tuple[int, ...] | None,
    image_shape: list[int] | tuple[int],
) -> list[int]:
    """
    Returns the spatial size expected by the diffusion sampler.

    Args:
        model_type (str | None): type of generative model.
        latent_shape (tuple[int, ...] | None): latent shape from the
            checkpoint. Required for latent diffusion.
        image_shape (list[int] | tuple[int]): spatial shape of the images.

    Returns:
        list[int]: spatial size for the sampler.

    Raises:
        ValueError: if latent diffusion is used without a latent shape.
    """
    if model_type == "ldm":
        if latent_shape is None:
            raise ValueError("The checkpoint does not contain the latent shape")
        return list(latent_shape[1:])
    return list(image_shape)


def main(arguments):
    logger = get_logger(__name__)
    parser = Parser()

    parser.add_argument_by_key(
        [
            ("dataset_json", "dataset_json", {"required": False}),
            "prediction_ids",
            "keep_original",
            "params_from",
            "image_keys",
            "input_image_keys",
            "input_mask_keys",
            "mask_classes",
            "spatial_dims",
            "cat_condition_keys",
            "num_condition_keys",
            "uncondition_cat_idx",
            "uncondition_num_idx",
            "cat_condition",
            "num_condition",
            "filter_on_keys",
            "excluded_ids",
            "cache_rate",
            "subsample_size",
            "pad_size",
            "crop_size",
            ("config_file", "config_file", {"required": False}),
            "overrides",
            "dev",
            "n_workers",
            "precision",
            "seed",
            "checkpoint",
            "batch_size",
            "learning_rate",
            "diffusion_steps",
            "skip_steps",
            "n_samples_gen",
            "guidance_strength",
            "output_path",
            "overwrite",
        ]
    )

    args = parse_args_with_params_from(parser, arguments)

    g, rng = get_generator_and_rng(args.seed)

    ckpt = torch.load(args.checkpoint[0], weights_only=False)

    accelerator, devices, strategy = get_devices(args.dev)
    n_devices = resolve_n_devices(devices)

    specs = fetch_specifications(ckpt)
    spacing = specs["spacing"]
    transform_args = specs["transform_args"]
    model_type = specs["model_type"]
    latent_shape = None
    if model_type == "ldm":
        latent_shape = (
            tuple(specs["latent_shape"])
            if specs["latent_shape"] is not None
            else None
        )

    presence_keys = [*args.image_keys]
    if args.cat_condition_keys is not None:
        presence_keys.extend(args.cat_condition_keys)
    if args.num_condition_keys is not None:
        presence_keys.extend(args.num_condition_keys)

    if model_type == "gan":
        network = build_gan_from_specs(ckpt, specs, args, logger)
    else:
        network = build_generation_network(ckpt, specs, args, logger)

    cat_condition = None
    num_condition = None
    if args.cat_condition is not None:
        cat_condition = [c.split("=") for c in args.cat_condition]
        cat_condition = {k: v for k, v in cat_condition}
    if args.num_condition is not None:
        num_condition = [c.split("=") for c in args.num_condition]
        num_condition = {k: float(v) for k, v in num_condition}

    inference_dtype = resolve_inference_dtype(args, logger)
    network = network.eval()
    network = torch.compile(network)
    network = network.to(dtype=inference_dtype)
    progress = get_progress(transient=True)
    progress.start()
    if args.dataset_json is not None:
        logger.info("Setting up transforms...")
        transforms = GenerationTransforms(**transform_args).transforms()
        transforms.set_random_state(args.seed)
        data_dict = Dataset(args.dataset_json, rng=rng)
        for k in list(data_dict.keys()):
            data_dict[k] = {**data_dict[k], "key": k}
        data_dict = apply_excluded_ids(data_dict, args.excluded_ids, logger)
        data_dict.filter_dictionary(
            filters_presence=presence_keys,
            filters=args.filter_on_keys,
        )
        if args.cat_condition_keys:
            data_dict.apply(str, args.cat_condition_keys)
        if args.subsample_size is not None:
            data_dict.subsample_dataset(args.subsample_size)

        ensure_non_empty(
            data_dict, "prediction", args.dataset_json, args.image_keys
        )
        pred_list = data_dict.to_datalist(args.prediction_ids)

        logger.info("Prediction set size=%s", len(pred_list))

        logger.info("Number of cases: %s", len(pred_list))

        dataset = monai.data.CacheDataset(
            pred_list,
            transforms,
            cache_rate=args.cache_rate,
            num_workers=args.n_workers,
        )
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=args.n_workers,
            pin_memory=True,
            collate_fn=safe_collate,
        )

        Path(args.output_path).mkdir(exist_ok=True, parents=True)
        for data in progress.track(dataloader, description="Generating images"):
            output_paths = [
                os.path.join(args.output_path, f"{k}_gen.mha")
                for k in data["key"]
            ]
            if (
                all(map(os.path.exists, output_paths))
                and args.overwrite is False
            ):
                continue
            images = data["image"].to(args.dev)
            size = resolve_generation_size(
                model_type, latent_shape, images.shape[2:]
            )
            if model_type == "gan":
                outputs = generate_gan_samples(
                    network,
                    images,
                    args,
                    data,
                    cat_condition,
                    num_condition,
                    args.dev,
                )
            else:
                outputs = generate_diffusion_samples(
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
            outputs = outputs.detach().float().cpu()
            for image, output_path, output in zip(
                images, output_paths, outputs
            ):
                output = sitk.GetImageFromArray(image_to_sitk_array(output))
                if spacing is not None:
                    output.SetSpacing(spacing)
                output.SetMetaData("checkpoint", args.checkpoint[0])
                sitk.WriteImage(output, output_path, useCompression=True)
                if args.keep_original:
                    image = sitk.GetImageFromArray(
                        image_to_sitk_array(image.detach().cpu())
                    )
                    if spacing is not None:
                        image.SetSpacing(spacing)
                    image_path = output_path.replace("_gen.mha", "_orig.mha")
                    sitk.WriteImage(image, image_path, useCompression=True)

    elif args.n_samples_gen is not None:
        image_shape = (
            []
            if model_type == "ldm"
            else [
                int(i)
                for i in return_first_not_none(args.crop_size, args.pad_size)
            ]
        )
        size = resolve_generation_size(model_type, latent_shape, image_shape)
        Path(args.output_path).mkdir(exist_ok=True, parents=True)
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
        for i in progress.track(
            range(args.n_samples_gen), description="Generating images"
        ):
            if model_type == "gan":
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
            output = image_to_sitk_array(output.detach().cpu()[0])
            output = sitk.GetImageFromArray(output)
            if spacing is not None:
                output.SetSpacing(spacing)
            output.SetMetaData("checkpoint", args.checkpoint[0])
            output_path = os.path.join(args.output_path, f"{i}.mha")
            sitk.WriteImage(output, output_path, useCompression=True)

    else:
        raise Exception(
            "one of dataset_json, n_samples_gen should be specified"
        )

    progress.stop()
