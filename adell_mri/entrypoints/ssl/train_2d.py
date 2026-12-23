import json
import os
import sys
from copy import deepcopy

import monai
import numpy as np
import torch
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import RichProgressBar
from tqdm import tqdm

from adell_mri.constants import PREFETCH_FACTOR
from adell_mri.entrypoints.assemble_args import Parser
from adell_mri.entrypoints.cli_utils import fail
from adell_mri.entrypoints.ssl._train_common import (
    build_ssl_checkpoint_callback,
    get_ssl_crop_from_mask_args,
    log_ssl_metrics,
    resolve_ssl_n_workers,
    resolve_ssl_schedule,
)
from adell_mri.modules.config_parsing import parse_config_ssl, parse_config_unet
from adell_mri.transform_factory import SSLTransforms, get_augmentations_ssl
from adell_mri.utils.dicom_dataset import (
    filter_dicom_dict_by_size,
    filter_dicom_dict_on_presence,
)
from adell_mri.utils.dicom_loader import DICOMDataset, SliceSampler
from adell_mri.utils.generic_utils import return_first_not_none, safe_collate
from adell_mri.utils.network_factories import (
    get_ema,
    get_ssl_network,
    get_stop_gradients,
)
from adell_mri.utils.optimizer_factory import optimizer_eps_from_precision
from adell_mri.utils.pl_callbacks import SpectralNorm
from adell_mri.utils.pl_utils import (
    get_batch_size_and_steps_per_epoch,
    get_devices,
    get_logger,
    log_steps_per_epoch,
    resolve_n_devices,
)
from adell_mri.utils.python_logging import get_logger as get_python_logger
from adell_mri.utils.samplers import get_train_sampler
from adell_mri.utils.torch_utils import (
    force_cudnn_initialization,
    get_generator_and_rng,
    get_global_rank,
)

torch.backends.cudnn.benchmark = True


def main(arguments):
    logger = get_python_logger(__name__)
    parser = Parser()

    parser.add_argument_by_key(
        [
            "dataset_json",
            "image_keys",
            "adc_keys",
            "jpeg_dataset",
            "num_samples",
            "train_pids",
            "pad_size",
            "crop_size",
            "random_crop_size",
            "scaled_crop_size",
            "different_crop",
            "image_crop_from_mask",
            "target_spacing",
            "subsample_size",
            "precision",
            ("ssl_net_type", "net_type"),
            "batch_size",
            "max_slices",
            "config_file",
            "ssl_method",
            "checkpoint_dir",
            "checkpoint_name",
            "checkpoint",
            "resume_from_last",
            "logger_type",
            "project_name",
            "log_model",
            "summary_dir",
            "summary_name",
            "tracking_uri",
            "resume",
            "metric_path",
            "n_series_iterations",
            "n_transforms",
            "dev",
            "n_workers",
            "seed",
            "max_epochs",
            "check_val_every_n_epoch",
            "accumulate_grad_batches",
            "gradient_clip_val",
            "steps_per_epoch",
            ("warmup_steps", "warmup_epochs"),
            "dropout_param",
            "spectral_norm_power_iterations",
        ]
    )

    args = parser.parse_args(arguments)

    g, rgn = get_generator_and_rng(args.seed)

    n_iterations = args.n_series_iterations
    accelerator, devices, strategy = get_devices(args.dev)

    output_file = open(args.metric_path, "w")

    keys = args.image_keys
    copied_keys = [k + "_copy" for k in keys]
    if args.adc_keys is None:
        adc_image_keys = []
    else:
        adc_image_keys = args.adc_keys
    adc_image_keys = [k for k in adc_image_keys if k in keys]
    non_adc_keys = [k for k in keys if k not in adc_image_keys]
    all_keys = [*keys]

    crop_from_mask_args = get_ssl_crop_from_mask_args(args)
    crop_mask_key = crop_from_mask_args["image_crop_from_mask"]
    presence_keys = [*all_keys, *crop_from_mask_args["presence_keys"]]

    if args.jpeg_dataset is True:
        if crop_mask_key is not None:
            fail("--image_crop_from_mask is not supported with --jpeg_dataset")
        tmp = [x.strip() for x in open(args.dataset_json)]
        data_dict = {k.split(os.sep)[-1]: {args.image_keys[0]: k} for k in tmp}
    else:
        data_dict = json.load(open(args.dataset_json, "r"))
        data_dict = filter_dicom_dict_on_presence(data_dict, presence_keys)
        if args.max_slices is not None:
            data_dict = filter_dicom_dict_by_size(data_dict, args.max_slices)
        for k in tqdm(data_dict, desc="Filtering dataset on file existence"):
            for kk in list(data_dict[k].keys()):
                exists = [False for _ in range(len(data_dict[k][kk]))]
                for i in range(len(data_dict[k][kk])):
                    exists[i] = os.path.exists(data_dict[k][kk][i]["image"])
                    if crop_mask_key is not None:
                        exists[i] = exists[i] and os.path.exists(
                            data_dict[k][kk][i][crop_mask_key]
                        )
                    data_dict[k][kk][i]["pid"] = k
                data_dict[k][kk] = [
                    data_dict[k][kk][i]
                    for i in range(len(data_dict[k][kk]))
                    if exists[i]
                ]
                if len(data_dict[k][kk]) == 0:
                    del data_dict[k][kk]
                    logger.info("Removed %s for %s", kk, k)
                    continue
                elif len(exists) != len(data_dict[k][kk]):
                    logger.info(
                        "Removed %s entries for %s, %s",
                        len(exists) - len(data_dict[k][kk]),
                        k,
                        kk,
                    )

    if len(data_dict) == 0:
        fail("No data in dataset JSON")

    if args.subsample_size is not None:
        ss = np.random.choice(
            list(data_dict.keys()), args.subsample_size, replace=False
        )
        data_dict = {k: data_dict[k] for k in ss}

    if args.net_type == "unet_encoder":
        network_config, _ = parse_config_unet(args.config_file, len(keys), 2)
        network_config_correct = deepcopy(network_config)
        for k in network_config:
            if k in ["loss_fn"]:
                del network_config_correct[k]
    else:
        network_config, network_config_correct = parse_config_ssl(
            args.config_file,
            args.dropout_param,
            n_keys=len(keys),
            is_vit=args.ssl_method in ["ijepa", "dino", "ibot", "mae"],
        )

    if args.batch_size is not None:
        network_config["batch_size"] = args.batch_size
        network_config_correct["batch_size"] = args.batch_size

    if args.random_crop_size is None:
        if args.crop_size is not None:
            roi_size = args.crop_size
        else:
            raise ValueError(
                "Either random_crop_size, pad_size or crop_size must be defined."
            )
    else:
        roi_size = [int(x) for x in args.random_crop_size]

    is_ijepa_or_mae = args.ssl_method in ["ijepa", "mae"]
    transform_args = {
        "all_keys": all_keys,
        "copied_keys": copied_keys,
        "adc_keys": adc_image_keys,
        "non_adc_keys": non_adc_keys,
        "target_spacing": args.target_spacing,
        "crop_size": args.crop_size,
        "pad_size": args.pad_size,
        "in_channels": 1,
        "n_dim": 2,
        "skip_augmentations": is_ijepa_or_mae,
        "jpeg_dataset": args.jpeg_dataset,
        "image_crop_from_mask": crop_mask_key,
    }

    augmentation_args = {
        "all_keys": all_keys,
        "copied_keys": copied_keys if is_ijepa_or_mae is False else [],
        "scaled_crop_size": args.scaled_crop_size,
        "roi_size": roi_size,
        "different_crop": args.different_crop,
        "vicregl": args.ssl_method == "vicregl",
        "n_transforms": args.n_transforms,
        "n_dim": 2,
        "skip_augmentations": is_ijepa_or_mae,
    }

    if args.ssl_method in ["ijepa", "dino", "ibot", "mae"]:
        backbone_key = (
            "backbone_args"
            if "backbone_args" in network_config_correct
            else "encoder_args"
        )
        image_size = return_first_not_none(
            args.scaled_crop_size, args.crop_size
        )
        patch_size = network_config_correct[backbone_key]["patch_size"]
        feature_map_size = [i // pi for i, pi in zip(image_size, patch_size)]
        network_config_correct[backbone_key]["image_size"] = image_size
        if args.ssl_method in ["ijepa", "ibot", "mae"]:
            network_config_correct["feature_map_dimensions"] = feature_map_size

    transforms = SSLTransforms(**transform_args).transforms(
        get_augmentations_ssl(**augmentation_args)
    )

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

    transforms.set_random_state(args.seed)

    n_devices = resolve_n_devices(devices)
    if args.jpeg_dataset is True:
        n_samples_available = len(train_list)
    else:
        n_samples_available = len(train_list) * n_iterations
    if args.num_samples is not None:
        n_samples_available = args.num_samples
    bs, _, steps_per_epoch = get_batch_size_and_steps_per_epoch(
        network_config_correct["batch_size"],
        n_devices,
        len(train_list),
        steps_per_epoch=args.steps_per_epoch,
        n_samples=n_samples_available,
        logger_=logger,
    )
    network_config_correct["batch_size"] = bs
    n_samples = steps_per_epoch * bs

    if args.jpeg_dataset is True:
        train_dataset = monai.data.Dataset(train_list, transforms)
        train_sampler = get_train_sampler(
            train_dataset,
            steps_per_epoch,
            bs,
            n_devices=n_devices,
            seed=args.seed,
            generator=g,
        )
        val_sampler = get_train_sampler(
            train_dataset,
            steps_per_epoch,
            bs,
            n_devices=n_devices,
            seed=args.seed + 1,
            generator=g,
        )
    else:
        train_dataset = DICOMDataset(train_list, transforms)
        train_sampler = SliceSampler(
            train_list,
            n_iterations=n_iterations,
            n_samples=n_samples,
            seed=args.seed + get_global_rank(),
        )
        val_sampler = SliceSampler(
            train_list,
            n_iterations=n_iterations,
            n_samples=n_samples,
            seed=args.seed + get_global_rank(),
        )

    schedule = resolve_ssl_schedule(args, steps_per_epoch)
    steps_per_epoch_optim = schedule["steps_per_epoch_optim"]
    max_epochs = schedule["max_epochs"]
    max_steps = schedule["max_steps"]
    max_steps_optim = schedule["max_steps_optim"]
    warmup_steps = schedule["warmup_steps"]
    check_val_every_n_epoch = schedule["check_val_every_n_epoch"]
    val_check_interval = schedule["val_check_interval"]

    ema = get_ema(args.ssl_method, max_steps_optim)

    n_workers = resolve_ssl_n_workers(args, devices)

    def train_loader_call(batch_size: int, shuffle=True):
        return monai.data.ThreadDataLoader(
            train_dataset,
            batch_size=batch_size,
            num_workers=n_workers,
            sampler=train_sampler,
            collate_fn=safe_collate,
            pin_memory=True,
            persistent_workers=n_workers > 1,
            drop_last=True,
            prefetch_factor=PREFETCH_FACTOR,
        )

    train_loader = train_loader_call(bs, False)
    val_loader = monai.data.ThreadDataLoader(
        train_dataset,
        batch_size=bs,
        num_workers=n_workers,
        collate_fn=safe_collate,
        sampler=val_sampler,
        drop_last=True,
    )
    log_steps_per_epoch(
        logger,
        steps_per_epoch,
        len(train_loader),
        bs,
        n_devices,
        len(train_dataset),
    )

    stop_gradient = get_stop_gradients(args.ssl_method)
    ssl = get_ssl_network(
        train_loader_call=train_loader_call,
        max_epochs=max_epochs,
        max_steps_optim=max_steps_optim,
        warmup_steps=warmup_steps,
        ssl_method=args.ssl_method,
        ema=ema,
        net_type=args.net_type,
        network_config=network_config_correct,
        stop_gradient=stop_gradient,
        optimizer_eps=optimizer_eps_from_precision(args.precision),
    )

    if args.checkpoint is not None:
        state_dict = torch.load(
            args.checkpoint[0], map_location=args.dev, weights_only=False
        )["state_dict"]
        inc = ssl.load_state_dict(state_dict)
        logger.debug("%s", inc)

    callbacks = [RichProgressBar()]

    epochs_ckpt = max_epochs
    ckpt_callback, ckpt_path, status = build_ssl_checkpoint_callback(
        args,
        epochs_ckpt,
        train_pids,
        network_config,
        transform_args,
        ssl,
    )
    if ckpt_callback is not None:
        callbacks.append(ckpt_callback)

    if args.spectral_norm_power_iterations is not None:
        spectral_norm = SpectralNorm(
            n_power_iterations=args.spectral_norm_power_iterations
        )
        callbacks.append(spectral_norm)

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
            "network_config": network_config,
            "transform_arguments": transform_args,
            "augment_arguments": augmentation_args,
        },
    )

    precision = args.precision
    trainer = Trainer(
        accelerator=accelerator,
        devices=devices,
        logger=pl_logger,
        callbacks=callbacks,
        strategy=strategy,
        max_epochs=max_epochs,
        max_steps=max_steps,
        sync_batchnorm=True if strategy is not None else False,
        enable_checkpointing=ckpt,
        val_check_interval=val_check_interval,
        check_val_every_n_epoch=check_val_every_n_epoch,
        precision=precision,
        accumulate_grad_batches=args.accumulate_grad_batches,
        gradient_clip_val=args.gradient_clip_val,
        limit_train_batches=steps_per_epoch,
        limit_val_batches=len(val_loader) // n_devices,
        use_distributed_sampler=False,
    )

    torch.cuda.empty_cache()
    force_cudnn_initialization()

    trainer.fit(ssl, val_dataloaders=val_loader, ckpt_path=ckpt_path)

    logger.info("Validating...")
    test_metrics = trainer.test(
        ssl,
        val_loader,
        weights_only=False,
    )[0]
    log_ssl_metrics(output_file, test_metrics, train_pids)

    # just in case
    torch.cuda.empty_cache()

    output_file.close()
