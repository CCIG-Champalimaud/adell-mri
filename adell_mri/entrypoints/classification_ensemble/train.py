import ast
import sys
from copy import deepcopy

import monai
import numpy as np
import torch
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import EarlyStopping, RichProgressBar
from sklearn.model_selection import StratifiedKFold, train_test_split

from adell_mri.entrypoints.assemble_args import Parser
from adell_mri.modules.classification.pl import GenericEnsemblePL
from adell_mri.modules.config_parsing import (
    parse_config_cat,
    parse_config_ensemble,
    parse_config_unet,
)
from adell_mri.modules.losses import OrdinalSigmoidalLoss
from adell_mri.transform_factory import get_augmentations
from adell_mri.transform_factory.transforms import ClassificationTransforms
from adell_mri.utils.dataset import Dataset
from adell_mri.utils.generic_utils import safe_collate
from adell_mri.utils.logging import CSVLogger
from adell_mri.utils.network_factories import get_classification_network
from adell_mri.utils.optimizer_factory import optimizer_eps_from_precision
from adell_mri.utils.parser import get_params, merge_args, parse_ids
from adell_mri.utils.pl_callbacks import EMACallback, SpectralNorm
from adell_mri.utils.pl_utils import (
    delete_checkpoints,
    get_batch_size_and_steps_per_epoch,
    get_ckpt_callback,
    get_devices,
    get_logger,
    log_steps_per_epoch,
    teardown_everything,
)
from adell_mri.utils.python_logging import get_logger as get_python_logger
from adell_mri.utils.samplers import get_train_sampler
from adell_mri.utils.torch_utils import (
    conditional_parameter_freezing,
    get_class_weights,
    get_generator_and_rng,
    load_checkpoint_to_model,
    set_classification_layer_bias,
)

python_logger = get_python_logger(__name__)


def main(arguments):
    parser = Parser()

    parser.add_argument_by_key(
        [
            "params_from",
            "dataset_json",
            "image_keys",
            "clinical_feature_keys",
            "label_keys",
            "mask_key",
            "image_masking",
            "image_crop_from_mask",
            "t2_keys",
            "adc_keys",
            "filter_on_keys",
            "fill_missing_with_placeholder",
            "fill_conditional",
            "possible_labels",
            "positive_labels",
            "label_groups",
            "cache_rate",
            "target_spacing",
            "resample_to",
            "pad_size",
            "crop_size",
            "subsample_size",
            "subsample_training_data",
            "val_from_train",
            "config_files",
            "ensemble_config_file",
            "branched",
            ("classification_net_types", "net_types"),
            ("classification_objective", "objective"),
            "encoder_checkpoint",
            "lr_encoder",
            "module_paths",
            "dev",
            "n_workers",
            "seed",
            "augment",
            "augment_args",
            "label_smoothing",
            "mixup_alpha",
            "partial_mixup",
            "dropout_param",
            "max_epochs",
            "steps_per_epoch",
            "n_folds",
            "folds",
            "excluded_ids",
            "excluded_ids_from_training_data",
            "checkpoint_dir",
            "checkpoint_name",
            ("checkpoint_ensemble", "checkpoint"),
            "freeze_regex",
            "not_freeze_regex",
            "exclude_from_state_dict",
            "delete_checkpoints",
            "logger_type",
            "project_name",
            "log_model",
            "summary_dir",
            "summary_name",
            "tracking_uri",
            "resume",
            "monitor",
            "metric_path",
            "early_stopping",
            "ema_decay",
            "ema_start_epoch",
            "ema_warmup_epochs",
            "resume_from_last",
            "warmup_steps",
            "start_decay",
            "gradient_clip_val",
            "accumulate_grad_batches",
            "weighted_sampling",
            "class_weights",
            "correct_classification_bias",
            "batch_size",
            "learning_rate",
            "precision",
            "spectral_norm_power_iterations",
        ]
    )

    args = parser.parse_args(arguments)

    if args.params_from is not None:
        param_dict = get_params(args.params_from)
        args = merge_args(args, param_dict, sys.argv[1:])

    g, rng = get_generator_and_rng(args.seed)

    accelerator, devices, strategy = get_devices(args.dev)
    n_devices = len(devices) if isinstance(devices, list) else devices
    n_devices = 1 if isinstance(devices, str) else n_devices

    data_dict = Dataset(args.dataset_json, rng=rng)

    if args.clinical_feature_keys is None:
        clinical_feature_keys = []
    else:
        clinical_feature_keys = args.clinical_feature_keys

    if args.excluded_ids_from_training_data is not None:
        excluded_ids_from_training_data = parse_ids(
            args.excluded_ids_from_training_data, output_format="list"
        )
    else:
        excluded_ids_from_training_data = []

    presence_keys = args.image_keys + [args.label_keys] + clinical_feature_keys
    if args.mask_key is not None:
        presence_keys.append(args.mask_key)
    if args.image_crop_from_mask is not None:
        presence_keys.append(args.image_crop_from_mask)

    data_dict.apply_filters(**vars(args), presence_keys=presence_keys)
    data_dict.filter_dictionary(
        filters=[f"{k}!=nan" for k in clinical_feature_keys]
    )

    all_classes = []
    for k in data_dict:
        C = data_dict[k][args.label_keys]
        if isinstance(C, list):
            C = max(C)
        all_classes.append(str(C))
    label_groups = None
    if args.label_groups is not None:
        n_classes = len(args.label_groups)
        label_groups = [
            label_group.split(",") for label_group in args.label_groups
        ]
    elif args.positive_labels is None:
        n_classes = len(args.possible_labels)
    else:
        n_classes = 2

    if len(data_dict) == 0:
        raise Exception(
            "No data available for training \
                (dataset={}; keys={}; labels={})".format(
                args.dataset_json, args.image_keys, args.label_keys
            )
        )

    keys = args.image_keys
    adc_keys = args.adc_keys if args.adc_keys is not None else []
    t2_keys = args.t2_keys if args.t2_keys is not None else []
    adc_keys = [k for k in adc_keys if k in keys]
    t2_keys = [k for k in t2_keys if k in keys]
    mask_key = args.mask_key
    input_keys = deepcopy(keys)
    if mask_key is not None:
        input_keys.append(mask_key)

    ensemble_config = parse_config_ensemble(
        args.ensemble_config_file, n_classes
    )

    if args.module_paths is not None:
        config_files = None
        module_paths = args.module_paths
        network_configs = None
    else:
        if len(args.config_files) == 1:
            config_files = [args.config_files[0] for _ in args.net_types]
        else:
            config_files = args.config_files
        network_configs = [
            (
                parse_config_unet(config_file, len(keys), n_classes)
                if net_type == "unet"
                else parse_config_cat(config_file)
            )
            for config_file, net_type in zip(config_files, args.net_types)
        ]

    if args.batch_size is not None:
        ensemble_config["batch_size"] = args.batch_size
    if args.learning_rate is not None:
        ensemble_config["learning_rate"] = args.learning_rate
    if "batch_size" not in ensemble_config:
        ensemble_config["batch_size"] = 1

    all_pids = [k for k in data_dict]

    python_logger.info("Setting up transforms...")
    label_mode = "binary" if n_classes == 2 and label_groups is None else "cat"
    transform_arguments = {
        "keys": keys,
        "mask_key": mask_key,
        "image_masking": args.image_masking,
        "image_crop_from_mask": args.image_crop_from_mask,
        "clinical_feature_keys": clinical_feature_keys,
        "adc_keys": adc_keys,
        "target_spacing": args.target_spacing,
        "resample_to": args.resample_to,
        "crop_size": args.crop_size,
        "pad_size": args.pad_size,
        "possible_labels": args.possible_labels,
        "positive_labels": args.positive_labels,
        "label_groups": label_groups,
        "label_key": args.label_keys,
        "label_mode": label_mode,
        "branched": args.branched,
    }
    augment_arguments = {
        "augment": args.augment,
        "t2_keys": t2_keys,
        "image_keys": keys,
        "label_keys": [mask_key] if mask_key is not None else None,
        "data_range": (0.0, 1.0),
    } | (
        ast.literal_eval(args.augment_args)
        if args.augment_args is not None
        else {}
    )

    transform_factory = ClassificationTransforms(**transform_arguments)
    transforms_train = transform_factory.transforms(
        get_augmentations(**augment_arguments)
    )
    transforms_train.set_random_state(args.seed)
    transforms_val = transform_factory.transforms()

    if args.folds is None:
        if args.n_folds > 1:
            fold_generator = StratifiedKFold(
                args.n_folds, shuffle=True, random_state=args.seed
            ).split(all_pids, all_classes)
        else:
            fold_generator = iter(
                [train_test_split(range(len(all_pids)), test_size=0.2)]
            )
    else:
        args.folds = parse_ids(args.folds)
        folds = []
        for fold_idx, val_ids in enumerate(args.folds):
            train_idxs = [i for i, x in enumerate(all_pids) if x not in val_ids]
            val_idxs = [i for i, x in enumerate(all_pids) if x in val_ids]
            if len(train_idxs) == 0:
                python_logger.warning("No train samples in fold %s", fold_idx)
                continue
            if len(val_idxs) == 0:
                python_logger.warning("No val samples in fold %s", fold_idx)
                continue
            else:
                N = len(
                    [
                        i
                        for i in train_idxs
                        if all_pids[i] not in excluded_ids_from_training_data
                    ]
                )
                python_logger.info(
                    "Fold {}: {} train samples; {} val samples".format(
                        fold_idx, N, len(val_idxs)
                    )
                )
            folds.append([train_idxs, val_idxs])
        args.n_folds = len(folds)
        fold_generator = iter(folds)

    csv_logger = CSVLogger(args.metric_path, not args.resume_from_last)
    for val_fold in range(args.n_folds):
        train_idxs, val_idxs = next(fold_generator)
        train_pids = [all_pids[i] for i in train_idxs]

        if args.subsample_training_data is not None:
            train_pids = rng.choice(
                train_pids,
                size=int(len(train_pids) * args.subsample_training_data),
                replace=False,
            )
        if args.excluded_ids_from_training_data is not None:
            train_idxs = [
                idx
                for idx in train_idxs
                if all_pids[idx] not in excluded_ids_from_training_data
            ]

        val_pids = [all_pids[i] for i in val_idxs]
        if args.val_from_train is not None:
            n_train_val = int(len(train_pids) * args.val_from_train)
            train_val_pids = rng.choice(train_pids, n_train_val, replace=False)
            train_pids = [
                pid for pid in train_pids if pid not in train_val_pids
            ]
        else:
            train_val_pids = val_pids
        train_list = [data_dict[pid] for pid in train_pids]
        train_val_list = [data_dict[pid] for pid in train_val_pids]
        val_list = [data_dict[pid] for pid in val_pids]

        python_logger.info("Current fold=%s", val_fold)
        python_logger.info("Train set size=%s", len(train_idxs))
        python_logger.info("Train validation set size=%s", len(train_val_pids))
        python_logger.info("Validation set size=%s", len(val_idxs))

        if len(clinical_feature_keys) > 0:
            clinical_feature_values = [
                [train_sample[k] for train_sample in train_list]
                for k in clinical_feature_keys
            ]
            clinical_feature_values = np.array(
                clinical_feature_values, dtype=np.float32
            )
            clinical_feature_means = np.mean(clinical_feature_values, axis=1)
            clinical_feature_stds = np.std(clinical_feature_values, axis=1)
        else:
            clinical_feature_means = None
            clinical_feature_stds = None

        ckpt_callback, ckpt_path, status = get_ckpt_callback(
            checkpoint_dir=args.checkpoint_dir,
            checkpoint_name=args.checkpoint_name,
            max_epochs=args.max_epochs,
            resume_from_last=args.resume_from_last,
            val_fold=val_fold,
            monitor=args.monitor,
            metadata={
                "train_pids": train_pids,
                "val_pids": val_pids,
                "transform_arguments": transform_arguments,
            },
        )
        ckpt = ckpt_callback is not None
        if status == "finished":
            continue

        train_dataset = monai.data.CacheDataset(
            train_list,
            transforms_train,
            cache_rate=args.cache_rate,
            num_workers=args.n_workers,
        )
        train_dataset_no_aug = monai.data.CacheDataset(
            train_list,
            transforms_val,
            cache_rate=args.cache_rate,
            num_workers=args.n_workers,
        )
        train_dataset_val = monai.data.CacheDataset(
            train_val_list,
            transforms_val,
            cache_rate=args.cache_rate,
            num_workers=args.n_workers,
        )
        validation_dataset = monai.data.Dataset(val_list, transforms_val)

        n_workers = args.n_workers // n_devices
        bs, _, steps_per_epoch = get_batch_size_and_steps_per_epoch(
            ensemble_config["batch_size"],
            n_devices,
            len(train_dataset),
            steps_per_epoch=args.steps_per_epoch,
            logger_=python_logger,
        )
        ensemble_config["batch_size"] = bs

        classes = []
        for p in train_list:
            P = str(p[args.label_keys])
            if isinstance(P, list) or isinstance(P, tuple):
                P = max(P)
            classes.append(P)
        U, C = np.unique(classes, return_counts=True)
        for u, c in zip(U, C):
            python_logger.info("Number of %s cases: %s", u, c)
        if args.weighted_sampling is True:
            weights = {k: 0 for k in args.possible_labels}
            for c in classes:
                if c in weights:
                    weights[c] += 1
            weight_sum = np.sum([weights[c] for c in args.possible_labels])
            weights = {
                k: weight_sum / (1 + weights[k] * len(weights)) for k in weights
            }
            weight_vector = np.array([weights[k] for k in classes])
            weight_vector = np.where(weight_vector < 0.25, 0.25, weight_vector)
            weight_vector = np.where(weight_vector > 4, 4, weight_vector)
            num_samples = steps_per_epoch * bs
            sampler = torch.utils.data.WeightedRandomSampler(
                weight_vector,
                num_samples=num_samples,
                replacement=num_samples > len(weight_vector),
                generator=g,
            )
        else:
            sampler = get_train_sampler(
                train_dataset,
                steps_per_epoch,
                bs,
                n_devices=n_devices,
                seed=args.seed,
                generator=g,
            )

        # PL needs a little hint to detect GPUs.
        torch.ones([1]).to("cuda" if "cuda" in args.dev else "cpu")

        # get class weights if necessary
        class_weights = get_class_weights(
            args.class_weights,
            classes=classes,
            n_classes=n_classes,
            positive_labels=args.positive_labels,
            possible_labels=args.possible_labels,
            label_groups=label_groups,
        )
        if class_weights is not None:
            class_weights = torch.as_tensor(
                np.array(class_weights),
                device=args.dev.split(":")[0],
                dtype=torch.float32,
            )

        python_logger.info(
            "Initializing loss with class_weights: %s", class_weights
        )
        objective = args.objective
        if n_classes == 2:
            ensemble_config["loss_fn"] = torch.nn.BCEWithLogitsLoss(
                class_weights
            )
        elif objective == "ord":
            ensemble_config["loss_fn"] = OrdinalSigmoidalLoss(
                n_classes, class_weights
            )
        else:
            ensemble_config["loss_fn"] = torch.nn.CrossEntropyLoss(
                class_weights
            )

        def train_loader_call(augment: bool = True):
            return monai.data.ThreadDataLoader(
                train_dataset if augment else train_dataset_no_aug,
                batch_size=bs,
                shuffle=False,
                num_workers=n_workers,
                generator=g,
                collate_fn=safe_collate,
                pin_memory=True,
                sampler=sampler,
                persistent_workers=args.n_workers > 0,
                drop_last=True,
                prefetch_factor=8,
            )

        train_loader = train_loader_call()
        log_steps_per_epoch(
            python_logger,
            steps_per_epoch,
            len(train_loader),
            bs,
            n_devices,
            len(train_dataset),
        )
        train_val_loader = monai.data.ThreadDataLoader(
            train_dataset_val,
            batch_size=bs,
            shuffle=False,
            num_workers=n_workers,
            collate_fn=safe_collate,
        )
        validation_loader = monai.data.ThreadDataLoader(
            validation_dataset,
            batch_size=bs,
            shuffle=False,
            num_workers=n_workers,
            collate_fn=safe_collate,
        )

        if network_configs is not None:
            networks = [
                get_classification_network(
                    net_type=net_type,
                    network_config=network_config,
                    dropout_param=args.dropout_param,
                    seed=args.seed,
                    n_classes=n_classes,
                    keys=input_keys,
                    clinical_feature_keys=clinical_feature_keys,
                    train_loader_call=train_loader_call,
                    max_epochs=args.max_epochs,
                    warmup_steps=args.warmup_steps,
                    start_decay=args.start_decay,
                    crop_size=args.crop_size,
                    clinical_feature_means=clinical_feature_means,
                    clinical_feature_stds=clinical_feature_stds,
                    label_smoothing=args.label_smoothing,
                    mixup_alpha=args.mixup_alpha,
                    partial_mixup=args.partial_mixup,
                    optimizer_eps=optimizer_eps_from_precision(args.precision),
                    encoder_checkpoint=(
                        None
                        if args.encoder_checkpoint is None
                        else args.encoder_checkpoint[i]
                    ),
                    objective=objective,
                    lr_encoder=getattr(args, "lr_encoder", None),
                )
                for i, (net_type, network_config) in enumerate(
                    zip(args.net_types, network_configs)
                )
            ]
        else:
            networks = []
            for module_path in module_paths:
                network = torch.jit.load(module_path)
                network.requires_grad = False
                network.eval()
                network = torch.jit.freeze(network)
                networks.append(network)

        if args.checkpoint is not None:
            if len(args.checkpoint) > 1:
                checkpoints = args.checkpoint[val_fold]
            else:
                checkpoints = args.checkpoint
            # here each checkpoint should actually be a list of len(networks)
            # checkpoints or size 1. If checkpoint is empty, this is skipped
            checkpoints = checkpoints.split(",")
            if len(checkpoints) == 1:
                checkpoints = [checkpoints[0] for _ in networks]
            if len(checkpoints) != len(networks):
                raise Exception(
                    "len(checkpoints) should be the same as len(networks)"
                )
            for network, checkpoint in zip(networks, checkpoints):
                load_checkpoint_to_model(
                    network, checkpoint, args.exclude_from_state_dict
                )
                conditional_parameter_freezing(
                    network, args.freeze_regex, args.not_freeze_regex
                )
                if args.correct_classification_bias is True and n_classes == 2:
                    pos = len([x for x in classes if x in args.positive_labels])
                    neg = len(classes) - pos
                    set_classification_layer_bias(pos, neg, network)

        ensemble = GenericEnsemblePL(
            image_keys=(
                args.image_keys if args.branched is False else ["image"]
            ),
            label_key="label",
            networks=networks,
            n_classes=n_classes,
            training_dataloader_call=train_loader_call,
            n_epochs=args.max_epochs,
            warmup_steps=args.warmup_steps,
            start_decay=args.start_decay,
            **ensemble_config,
        )

        # instantiate callbacks and loggers
        callbacks = [RichProgressBar()]
        if args.early_stopping is not None:
            early_stopping = EarlyStopping(
                "val_loss",
                patience=args.early_stopping,
                strict=True,
                mode="min",
            )
            callbacks.append(early_stopping)

        if ckpt_callback is not None:
            callbacks.append(ckpt_callback)

        if args.spectral_norm_power_iterations is not None:
            spectral_norm = SpectralNorm(
                n_power_iterations=args.spectral_norm_power_iterations
            )
            callbacks.append(spectral_norm)

        if args.ema_decay is not None:
            steps_per_epoch_optim = max(
                1, int(np.ceil(steps_per_epoch / args.accumulate_grad_batches))
            )
            callbacks.append(
                EMACallback(
                    decay=args.ema_decay,
                    start_steps=int(
                        args.ema_start_epoch * steps_per_epoch_optim
                    ),
                    warmup_steps=int(
                        args.ema_warmup_epochs * steps_per_epoch_optim
                    ),
                    use_ema_weights=True,
                )
            )

        pl_logger = get_logger(
            summary_name=args.summary_name,
            summary_dir=args.summary_dir,
            project_name=args.project_name,
            resume=args.resume,
            log_model=args.log_model,
            logger_type=args.logger_type,
            tracking_uri=args.tracking_uri,
            fold=val_fold,
            tags={
                "network_config": ensemble_config,
                "augment_arguments": augment_arguments,
                "transform_arguments": transform_arguments,
            },
        )

        trainer = Trainer(
            accelerator=accelerator,
            devices=devices,
            logger=pl_logger,
            callbacks=callbacks,
            max_epochs=args.max_epochs,
            enable_checkpointing=ckpt,
            gradient_clip_val=args.gradient_clip_val,
            strategy=strategy,
            accumulate_grad_batches=args.accumulate_grad_batches,
            check_val_every_n_epoch=1,
            deterministic="warn",
            limit_train_batches=steps_per_epoch,
            use_distributed_sampler=False,
        )

        trainer.fit(
            ensemble, train_loader, train_val_loader, ckpt_path=ckpt_path
        )

        # assessing performance on validation set
        python_logger.info("Validating...")

        ckpt_list = ["last", "best"] if ckpt is True else ["last"]
        for ckpt_key in ckpt_list:
            test_metrics = trainer.test(
                ensemble,
                validation_loader,
                ckpt_path=ckpt_key,
                weights_only=False,
            )
            test_metrics = test_metrics[0]
            for k in test_metrics:
                out = test_metrics[k]
                try:
                    value = float(out.detach().numpy())
                except Exception:
                    value = float(out)
                if n_classes > 2:
                    k = k.split("_")
                    if k[-1].isdigit():
                        k, idx = "_".join(k[:-1]), k[-1]
                    else:
                        k, idx = "_".join(k), 0
                else:
                    idx = 0
                x = {
                    "metric": k,
                    "checkpoint": ckpt_key,
                    "val_fold": val_fold,
                    "idx": idx,
                    "value": value,
                    "n_train": len(train_pids),
                    "n_val": len(val_pids),
                }
                csv_logger.log(x)
                python_logger.debug(str(x))

        if args.delete_checkpoints is True:
            delete_checkpoints(trainer)

        teardown_everything(
            [
                trainer,
                ensemble,
                train_dataset,
                train_dataset_no_aug,
                train_dataset_val,
                validation_dataset,
                train_loader,
                train_val_loader,
                validation_loader,
            ]
        )
        # just for safety
        del (
            trainer,
            ensemble,
            train_dataset,
            train_dataset_no_aug,
            train_dataset_val,
            validation_dataset,
            train_loader,
            train_val_loader,
            validation_loader,
        )
