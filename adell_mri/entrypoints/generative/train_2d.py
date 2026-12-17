import ast
import json
import sys

import monai
import numpy as np
import torch
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import RichProgressBar

from adell_mri.constants import PREFETCH_FACTOR
from adell_mri.entrypoints.assemble_args import Parser
from adell_mri.entrypoints.cli_utils import fail
from adell_mri.modules.config_parsing import parse_config_gan
from adell_mri.modules.diffusion.recipes import DDPM_RECIPE
from adell_mri.transform_factory import GenerationTransforms, get_augmentations
from adell_mri.utils.dicom_dataset import filter_dicom_dict_on_presence
from adell_mri.utils.dicom_loader import DICOMDataset, SliceSampler
from adell_mri.utils.generic_utils import safe_collate
from adell_mri.utils.network_factories import (
    get_gan_network,
    get_generative_network,
)
from adell_mri.utils.optimizer_factory import optimizer_eps_from_precision
from adell_mri.utils.parser import compose, get_params, merge_args
from adell_mri.utils.pl_callbacks import (
    EMACallback,
    LogImageFromDiffusionProcess,
    LogImageFromGAN,
    SpectralNorm,
)
from adell_mri.utils.pl_utils import (
    get_batch_size_and_steps_per_epoch,
    get_ckpt_callback,
    get_devices,
    get_logger,
    log_steps_per_epoch,
)
from adell_mri.utils.python_logging import get_logger as get_python_logger
from adell_mri.utils.torch_utils import (
    conditional_parameter_freezing,
    get_generator_and_rng,
    get_global_rank,
    load_checkpoint_to_model,
)


def get_conditional_specification(d: dict, cond_key: str):
    possible_values = []
    for k in d:
        if cond_key in d[k]:
            v = d[k][cond_key]
            if v not in possible_values:
                possible_values.append(d[k][cond_key])
    return possible_values


def get_mean_and_std(d: dict, regression_keys: list[str]):
    if regression_keys is None:
        return None, None
    values = {k: [] for k in regression_keys}
    for study_uid in d:
        for series_uid in d[study_uid]:
            for instance in d[study_uid][series_uid]:
                for k in values:
                    values[k].append(instance[k])
    means = [np.mean(values[k]) for k in values]
    stds = [np.std(values[k]) for k in values]
    return means, stds


def return_first_not_none(*size_list):
    for size in size_list:
        if size is not None:
            return size


def main(arguments):
    logger = get_python_logger(__name__)
    parser = Parser()

    parser.add_argument_by_key(
        [
            "dataset_json",
            "params_from",
            "image_keys",
            "train_pids",
            "input_image_keys",
            "input_mask_keys",
            "mask_classes",
            "cat_condition_keys",
            "num_condition_keys",
            "augment",
            "augment_args",
            "subsample_size",
            "target_spacing",
            "pad_size",
            "crop_size",
            "config_file",
            "overrides",
            "model_type",
            "warmup_steps",
            "start_decay",
            "dev",
            "n_workers",
            "seed",
            "max_epochs",
            "steps_per_epoch",
            "precision",
            "check_val_every_n_epoch",
            "gradient_clip_val",
            "accumulate_grad_batches",
            "checkpoint_dir",
            "checkpoint_name",
            "checkpoint",
            "resume_from_last",
            "exclude_from_state_dict",
            "freeze_regex",
            "not_freeze_regex",
            "logger_type",
            "project_name",
            "log_model",
            "summary_dir",
            "summary_name",
            "spectral_norm_power_iterations",
            "tracking_uri",
            "monitor",
            "metric_path",
            "n_series_iterations",
            "resume",
            "batch_size",
            "learning_rate",
            "diffusion_steps",
            "ema_decay",
            "ema_start_epoch",
            "ema_warmup_epochs",
            "uncondition_proba",
        ]
    )

    args = parser.parse_args(arguments)

    if args.params_from is not None:
        param_dict = get_params(args.params_from)
        args = merge_args(args, param_dict, sys.argv[1:])

    if args.model_type not in ["diffusion", "gan"]:
        raise ValueError(
            f"--model_type must be one of ['diffusion', 'gan'], got "
            f"'{args.model_type}'"
        )

    g, rng = get_generator_and_rng(args.seed)

    accelerator, devices, strategy = get_devices(args.dev)
    n_devices = len(devices) if isinstance(devices, list) else devices
    n_devices = 1 if isinstance(devices, str) else n_devices

    output_file = open(args.metric_path, "w")

    all_keys = [*args.image_keys]
    all_image_keys = [*args.image_keys]
    if args.input_image_keys is not None:
        all_keys.extend(args.input_image_keys)
        all_image_keys.extend(args.input_image_keys)

    if args.input_mask_keys is not None:
        if args.mask_classes is None or len(args.mask_classes) != len(
            args.input_mask_keys
        ):
            raise ValueError(
                "--mask_classes must have one entry per --input_mask_keys key"
            )
        all_keys.extend(args.input_mask_keys)

    data_dict = json.load(open(args.dataset_json, "r"))
    data_dict = filter_dicom_dict_on_presence(data_dict, all_keys=all_keys)

    categorical_specification = None
    numerical_specification = None
    with_conditioning = False
    if args.cat_condition_keys is not None:
        categorical_specification = [
            get_conditional_specification(data_dict, k)
            for k in args.cat_condition_keys
        ]
        all_keys.extend(args.cat_condition_keys)
        with_conditioning = True
    if args.num_condition_keys is not None:
        numerical_specification = len(args.num_condition_keys)
        all_keys.extend(args.num_condition_keys)
        with_conditioning = True

    means, stds = get_mean_and_std(data_dict, args.num_condition_keys)

    for k in data_dict:
        for kk in data_dict[k]:
            for i in range(len(data_dict[k][kk])):
                data_dict[k][kk][i]["pid"] = k

    if len(data_dict) == 0:
        fail("No data in dataset JSON")

    if args.subsample_size is not None:
        ss = np.random.choice(
            list(data_dict.keys()), args.subsample_size, replace=False
        )
        data_dict = {k: data_dict[k] for k in ss}

    conditioning_channels = 0
    if args.input_image_keys is not None:
        conditioning_channels += len(args.input_image_keys)
    if args.input_mask_keys is not None:
        conditioning_channels += sum(args.mask_classes)
    input_image_key = "cat_conditioning" if conditioning_channels > 0 else None

    scheduler_config = None
    diffusion_steps = None
    recipe = None
    if args.model_type == "gan":
        network_config, gen_config, disc_config = parse_config_gan(
            args.config_file,
            args.image_keys,
            args.input_image_keys,
            input_mask_keys=args.input_mask_keys,
            mask_classes=args.mask_classes,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
        )
    else:
        recipe = DDPM_RECIPE
        network_config = compose(args.config_file, "diffusion", args.overrides)
        network_config["spatial_dims"] = 2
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
        network_config["in_channels"] = (
            len(args.image_keys) + conditioning_channels
        )
        network_config["out_channels"] = len(args.image_keys)

    if recipe is not None:
        (
            scheduler_config,
            diffusion_steps,
            min_snr_gamma,
            latent_std_decay,
        ) = recipe.resolve(network_config, args.diffusion_steps)
        for key in [
            "scheduler",
            "diffusion_steps",
            "min_snr_gamma",
            "latent_std_decay",
        ]:
            network_config.pop(key, None)
        network_config.pop("reconstruction_weight", None)
        network_config["min_snr_gamma"] = min_snr_gamma
        network_config["seed"] = args.seed
        if latent_std_decay is not None:
            network_config["latent_std_decay"] = latent_std_decay

    transform_arguments = {
        "keys": all_image_keys,
        "image_keys": args.image_keys,
        "input_image_keys": args.input_image_keys,
        "input_mask_keys": args.input_mask_keys,
        "mask_classes": args.mask_classes,
        "target_spacing": args.target_spacing,
        "crop_size": args.crop_size,
        "pad_size": args.pad_size,
        "n_dim": 2,
        "cat_keys": args.cat_condition_keys,
        "num_keys": args.num_condition_keys,
    }

    transform_factory = GenerationTransforms(**transform_arguments)

    if args.train_pids is not None:
        train_pids = {pid: "" for pid in args.train_pids}
    else:
        # checking intersections is much much faster in dicts
        train_pids = {pid: "" for pid in data_dict}

    train_list = [
        value for pid, value in data_dict.items() if pid in train_pids
    ]
    train_pids = list(train_pids.keys())

    logger.info("Training set size: %s", len(train_list))

    augmentation_args = {
        "augment": args.augment,
        "image_keys": all_image_keys,
        "t2_keys": all_image_keys,
        "flip_axis": [0],
        "data_range": (-1.0, 1.0),
    } | (
        ast.literal_eval(args.augment_args)
        if args.augment_args is not None
        else {}
    )

    transforms = monai.transforms.Compose(
        transform_factory.transforms(get_augmentations(**augmentation_args))
    )
    transforms.set_random_state(args.seed)

    train_dataset = DICOMDataset(train_list, transforms)
    bs, _, steps_per_epoch = get_batch_size_and_steps_per_epoch(
        network_config["batch_size"],
        n_devices,
        len(train_list),
        steps_per_epoch=args.steps_per_epoch,
        n_samples=len(train_list) * args.n_series_iterations,
        logger_=logger,
    )
    network_config["batch_size"] = bs
    n_samples = steps_per_epoch * bs
    sampler = SliceSampler(
        train_list,
        n_iterations=args.n_series_iterations,
        n_samples=n_samples,
        seed=args.seed + get_global_rank(),
    )
    val_sampler = SliceSampler(
        train_list,
        n_iterations=args.n_series_iterations,
        n_samples=n_samples,
        seed=args.seed + get_global_rank(),
    )

    if isinstance(devices, list):
        n_workers = args.n_workers // len(devices)
    else:
        n_workers = args.n_workers // devices

    def train_loader_call(batch_size):
        return monai.data.ThreadDataLoader(
            train_dataset,
            batch_size=batch_size,
            num_workers=n_workers,
            sampler=sampler,
            collate_fn=safe_collate,
            pin_memory=True,
            persistent_workers=n_workers > 1,
            drop_last=True,
            prefetch_factor=PREFETCH_FACTOR,
        )

    train_loader = train_loader_call(bs)
    val_loader = monai.data.ThreadDataLoader(
        train_dataset,
        batch_size=bs,
        num_workers=n_workers,
        collate_fn=safe_collate,
        sampler=val_sampler,
        drop_last=True,
    )

    agb = args.accumulate_grad_batches
    steps_per_epoch_optim = max(1, int(np.ceil(steps_per_epoch / agb)))
    log_steps_per_epoch(
        logger,
        steps_per_epoch,
        len(train_loader),
        bs,
        n_devices,
        len(train_list),
    )

    if args.model_type == "gan":
        model = get_gan_network(
            network_config=network_config,
            generator_config=gen_config,
            discriminator_config=disc_config,
            training_dataloader_call=train_loader_call,
            categorical_specification=categorical_specification,
            numerical_specification=numerical_specification,
            numerical_moments=(means, stds),
            input_image_key=input_image_key,
            max_epochs=args.max_epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=args.warmup_steps,
            optimizer_eps=optimizer_eps_from_precision(args.precision),
        )
    else:
        model = get_generative_network(
            network_config=network_config,
            scheduler_config=scheduler_config,
            categorical_specification=categorical_specification,
            numerical_specification=numerical_specification,
            train_loader_call=train_loader_call,
            max_epochs=args.max_epochs,
            warmup_steps=args.warmup_steps,
            start_decay=args.start_decay,
            diffusion_steps=diffusion_steps,
            uncondition_proba=args.uncondition_proba,
            concat_condition_key=input_image_key,
            optimizer_eps=optimizer_eps_from_precision(args.precision),
        )

    if args.checkpoint is not None:
        load_checkpoint_to_model(
            model, args.checkpoint[0], args.exclude_from_state_dict
        )

    conditional_parameter_freezing(
        model, args.freeze_regex, args.not_freeze_regex
    )

    callbacks = [RichProgressBar()]

    checkpoint_metadata = {
        "train_pids": train_pids,
        "network_config": network_config,
        "transform_arguments": transform_arguments,
        "categorical_specification": categorical_specification,
        "numerical_specification": numerical_specification,
        "model_type": args.model_type,
    }
    if args.model_type == "gan":
        checkpoint_metadata.update(
            {
                "generator_config": gen_config,
                "discriminator_config": disc_config,
                "numerical_moments": [means, stds],
            }
        )
    if recipe is not None:
        checkpoint_metadata.update(
            recipe.to_metadata(scheduler_config, diffusion_steps)
        )

    ckpt_callback, ckpt_path, status = get_ckpt_callback(
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_name=args.checkpoint_name,
        max_epochs=args.max_epochs,
        resume_from_last=args.resume_from_last,
        val_fold=None,
        monitor=args.monitor,
        metadata=checkpoint_metadata,
    )

    if ckpt_callback is not None:
        callbacks.append(ckpt_callback)

    if args.spectral_norm_power_iterations is not None:
        spectral_norm = SpectralNorm(
            n_power_iterations=args.spectral_norm_power_iterations
        )
        callbacks.append(spectral_norm)

    if args.ema_decay is not None:
        callbacks.append(
            EMACallback(
                decay=args.ema_decay,
                start_steps=int(args.ema_start_epoch * steps_per_epoch_optim),
                warmup_steps=int(
                    args.ema_warmup_epochs * steps_per_epoch_optim
                ),
                use_ema_weights=True,
            )
        )

    ckpt = ckpt_callback is not None
    if status == "finished":
        logger.info("Training has finished")
        sys.exit(0)

    pl_logger = get_logger(
        summary_name=args.summary_name,
        summary_dir=args.summary_dir,
        project_name=args.project_name,
        resume=args.resume,
        log_model=args.log_model,
        logger_type=args.logger_type,
        tracking_uri=args.tracking_uri,
        fold=None,
        tags={
            "train_pids": train_pids,
            "network_config": network_config,
            "transform_arguments": transform_arguments,
            "categorical_specification": categorical_specification,
            "numerical_specification": numerical_specification,
        },
    )

    if pl_logger is not None:
        size = return_first_not_none(args.pad_size, args.crop_size)
        size = [int(x) for x in size]
        if args.model_type == "gan":
            callbacks.append(
                LogImageFromGAN(
                    n_images=5,
                    size=[len(args.image_keys)] + size[:2],
                )
            )
        else:
            callbacks.append(
                LogImageFromDiffusionProcess(
                    n_images=1,
                    size=size[:2],
                )
            )

    precision = args.precision

    trainer = Trainer(
        accelerator=accelerator,
        devices=devices,
        logger=pl_logger,
        callbacks=callbacks,
        strategy=strategy,
        max_epochs=args.max_epochs,
        sync_batchnorm=True if strategy is not None else False,
        enable_checkpointing=ckpt,
        precision=precision,
        check_val_every_n_epoch=args.check_val_every_n_epoch,
        accumulate_grad_batches=args.accumulate_grad_batches,
        gradient_clip_val=args.gradient_clip_val,
        limit_train_batches=steps_per_epoch,
        limit_val_batches=len(val_loader) // n_devices,
        use_distributed_sampler=False,
    )

    torch.cuda.empty_cache()

    trainer.fit(model, val_dataloaders=val_loader, ckpt_path=ckpt_path)

    logger.info("Validating...")
    if ckpt_callback is not None and ckpt_callback.last_model_path:
        load_checkpoint_to_model(
            model,
            ckpt_callback.last_model_path,
            [],
            prefer_ema=True,
        )
    test_metrics = trainer.test(
        model,
        val_loader,
        weights_only=False,
    )[0]
    for k in test_metrics:
        out = test_metrics[k]
        try:
            value = float(out.detach().numpy())
        except Exception:
            value = float(out)
        x = "{},{},{},{}".format(k, 0, 0, value)
        output_file.write(x + "\n")
    x = "{},{},{},{}".format("train_ids", 0, 0, ":".join(train_pids))
    output_file.write(x + "\n")

    # just in case
    torch.cuda.empty_cache()

    output_file.close()
