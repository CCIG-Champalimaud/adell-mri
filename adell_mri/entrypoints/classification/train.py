import ast
import sys
from copy import deepcopy

import monai
import numpy as np
import torch
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import (
    EarlyStopping,
    RichProgressBar,
    StochasticWeightAveraging,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

from adell_mri.constants import PREFETCH_FACTOR
from adell_mri.entrypoints.assemble_args import Parser
from adell_mri.entrypoints.classification._utils import (
    configure_loss_fn,
    create_classification_network,
    create_transform_arguments,
    extract_confounder_info,
    resolve_n_classes_and_labels,
    use_deconfounding,
)
from adell_mri.modules.config_parsing import parse_config_cat, parse_config_unet
from adell_mri.transform_factory import get_augmentations
from adell_mri.transform_factory.transforms import ClassificationTransforms
from adell_mri.utils.dataset import Dataset
from adell_mri.utils.generic_utils import safe_collate
from adell_mri.utils.logging import CSVLogger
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


def main(arguments):
    parser = Parser()
    logger = get_python_logger(__name__)

    parser.add_argument_by_key(
        [
            ("classification_net_type", "net_type"),
            ("classification_objective", "objective"),
            "encoder_checkpoint",
            "lr_encoder",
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
            "cat_confounder_keys",
            "cont_confounder_keys",
            "exclude_surrogate_variables",
            "fill_missing_with_placeholder",
            "fill_conditional",
            "n_features_deconfounder",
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
            "filter_on_keys",
            "val_from_train",
            "config_file",
            "dev",
            "n_workers",
            "seed",
            "augment",
            "augment_args",
            "label_smoothing",
            "mixup_alpha",
            "partial_mixup",
            "max_epochs",
            "steps_per_epoch",
            "n_folds",
            "folds",
            "excluded_ids",
            "excluded_ids_from_training_data",
            "checkpoint_dir",
            "checkpoint_name",
            "checkpoint",
            "delete_checkpoints",
            "freeze_regex",
            "not_freeze_regex",
            "exclude_from_state_dict",
            "resume_from_last",
            "monitor",
            "logger_type",
            "project_name",
            "log_model",
            "summary_dir",
            "summary_name",
            "tracking_uri",
            "metric_path",
            "resume",
            "warmup_steps",
            "start_decay",
            "dropout_param",
            "accumulate_grad_batches",
            "gradient_clip_val",
            "early_stopping",
            "swa",
            "ema_decay",
            "ema_start_epoch",
            "ema_warmup_epochs",
            "learning_rate",
            "batch_size",
            "precision",
            "class_weights",
            "weighted_sampling",
            "correct_classification_bias",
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

    presence_keys = args.image_keys + [args.label_keys]
    if args.mask_key is not None:
        presence_keys.append(args.mask_key)
    if args.image_crop_from_mask is not None:
        presence_keys.append(args.image_crop_from_mask)

    if use_deconfounding(args):
        if args.cat_confounder_keys is not None:
            presence_keys.extend(args.cat_confounder_keys)
        if args.cont_confounder_keys is not None:
            presence_keys.extend(args.cont_confounder_keys)
    else:
        presence_keys.extend(clinical_feature_keys)

    data_dict.apply_filters(**vars(args), presence_keys=presence_keys)
    if not use_deconfounding(args) and len(clinical_feature_keys) > 0:
        data_dict.filter_dictionary(
            filters=[f"{k}!=nan" for k in clinical_feature_keys]
        )

    cat_key, cont_key, cat_vars, cont_vars = extract_confounder_info(
        args, data_dict
    )

    (
        n_classes,
        label_groups,
        positive_labels,
        all_classes,
    ) = resolve_n_classes_and_labels(args, data_dict)

    if len(data_dict) == 0:
        raise Exception(
            "No data available for training "
            "(dataset={}; keys={}; labels={})".format(
                args.dataset_json, args.image_keys, args.label_keys
            )
        )

    keys = args.image_keys
    adc_keys = args.adc_keys if args.adc_keys is not None else []
    t2_keys = args.t2_keys if args.t2_keys is not None else []
    mask_key = args.mask_key
    input_keys = deepcopy(keys)
    if mask_key is not None:
        input_keys.append(mask_key)
    adc_keys = [k for k in adc_keys if k in keys]
    t2_keys = [k for k in t2_keys if k in keys]

    if args.net_type == "unet":
        network_config, _ = parse_config_unet(
            args.config_file, len(input_keys), n_classes
        )
    else:
        network_config = parse_config_cat(args.config_file)

    if args.batch_size is not None:
        network_config["batch_size"] = args.batch_size
    if args.learning_rate is not None:
        network_config["learning_rate"] = args.learning_rate

    if "batch_size" not in network_config:
        network_config["batch_size"] = 1

    all_pids = list(data_dict.keys())

    logger.info("Setting up transforms...")
    transform_arguments = create_transform_arguments(
        args,
        include_label_info=True,
        n_classes=n_classes,
        label_groups=label_groups,
        positive_labels=positive_labels,
        include_confounder_transforms=True,
    )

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
                logger.info("No train samples in fold %s", fold_idx)
                continue
            if len(val_idxs) == 0:
                logger.info("No val samples in fold %s", fold_idx)
                continue
            else:
                N = len(
                    [
                        i
                        for i in train_idxs
                        if all_pids[i] not in excluded_ids_from_training_data
                    ]
                )
                logger.info(
                    "Fold %s: %s train samples; %s val samples",
                    fold_idx,
                    N,
                    len(val_idxs),
                )
            folds.append([train_idxs, val_idxs])
        args.n_folds = len(folds)
        fold_generator = iter(folds)

    csv_logger = CSVLogger(args.metric_path, not args.resume_from_last)
    for val_fold in range(args.n_folds):
        train_idxs, val_idxs = next(fold_generator)
        if args.subsample_training_data is not None:
            train_idxs = rng.choice(
                train_idxs,
                size=int(len(train_idxs) * args.subsample_training_data),
                replace=False,
            )
        if args.excluded_ids_from_training_data is not None:
            train_idxs = [
                idx
                for idx in train_idxs
                if all_pids[idx] not in excluded_ids_from_training_data
            ]

        train_pids = [all_pids[i] for i in train_idxs]
        val_pids = [all_pids[i] for i in val_idxs]
        if args.val_from_train is not None:
            n_train_val = int(len(train_pids) * args.val_from_train)
            train_val_pids = rng.choice(train_pids, n_train_val, replace=False)
            train_pids = [
                pid for pid in train_pids if pid not in train_val_pids
            ]
        else:
            train_val_pids = val_pids
        train_list = data_dict.to_datalist(train_pids)
        train_val_list = data_dict.to_datalist(train_val_pids)
        val_list = data_dict.to_datalist(val_pids)

        logger.info("Current fold=%s", val_fold)
        logger.info("Train set size=%s", len(train_idxs))
        logger.info("Train validation set size=%s", len(train_val_pids))
        logger.info("Validation set size=%s", len(val_idxs))

        if not use_deconfounding(args) and len(clinical_feature_keys) > 0:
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

        ckpt_metadata = {
            "train_pids": train_pids,
            "val_pids": val_pids,
            "transform_arguments": transform_arguments,
        }
        if use_deconfounding(args):
            ckpt_metadata.update(
                {
                    "cat_vars": cat_vars,
                    "cont_vars": cont_vars,
                    "cat_key": cat_key,
                    "cont_key": cont_key,
                }
            )

        ckpt_callback, ckpt_path, status = get_ckpt_callback(
            checkpoint_dir=args.checkpoint_dir,
            checkpoint_name=args.checkpoint_name,
            max_epochs=args.max_epochs,
            resume_from_last=args.resume_from_last,
            val_fold=val_fold,
            monitor=args.monitor,
            metadata=ckpt_metadata,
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
        train_dataset_no_aug = monai.data.Dataset(
            train_list,
            transforms_val,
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
            network_config["batch_size"],
            n_devices,
            len(train_dataset),
            steps_per_epoch=args.steps_per_epoch,
            logger_=logger,
        )
        network_config["batch_size"] = bs

        classes = []
        for p in train_list:
            P = str(p[args.label_keys])
            if isinstance(P, list) or isinstance(P, tuple):
                P = max(P)
            classes.append(P)
        U, C = np.unique(classes, return_counts=True)
        for u, c in zip(U, C):
            logger.info("Number of %s cases: %s", u, c)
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

        torch.ones([1]).to("cuda" if "cuda" in args.dev else "cpu")

        class_weights = get_class_weights(
            args.class_weights,
            classes=classes,
            n_classes=n_classes,
            positive_labels=positive_labels,
            possible_labels=args.possible_labels,
            label_groups=label_groups,
        )
        if class_weights is not None:
            class_weights = torch.as_tensor(
                np.array(class_weights),
                device=args.dev.split(":")[0],
                dtype=torch.float32,
            )

        logger.info("Initializing loss with class_weights: %s", class_weights)
        configure_loss_fn(
            network_config,
            n_classes,
            class_weights,
            objective=args.objective,
        )

        def train_loader_call(augment: bool = True):
            return monai.data.ThreadDataLoader(
                train_dataset if augment else train_dataset_no_aug,  # noqa
                batch_size=bs,
                shuffle=False,
                num_workers=n_workers,
                generator=g,
                collate_fn=safe_collate,
                pin_memory=True,
                sampler=sampler,
                persistent_workers=args.n_workers > 0,
                drop_last=True,
                prefetch_factor=PREFETCH_FACTOR,
            )

        train_loader = train_loader_call()
        log_steps_per_epoch(
            logger,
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

        network = create_classification_network(
            args=args,
            network_config=network_config,
            input_keys=input_keys,
            clinical_feature_keys=clinical_feature_keys,
            n_classes=n_classes,
            cat_vars=cat_vars,
            cont_vars=cont_vars,
            cat_key=cat_key,
            cont_key=cont_key,
            train_loader_call=train_loader_call,
            max_epochs=args.max_epochs,
            warmup_steps=args.warmup_steps,
            start_decay=args.start_decay,
            clinical_feature_means=clinical_feature_means,
            clinical_feature_stds=clinical_feature_stds,
        )

        checkpoint = None
        if args.checkpoint is not None:
            if len(args.checkpoint) > 1:
                checkpoint = args.checkpoint[val_fold]
            else:
                checkpoint = args.checkpoint[0]
        if checkpoint is not None:
            load_checkpoint_to_model(
                network, checkpoint, args.exclude_from_state_dict
            )

        conditional_parameter_freezing(
            network, args.freeze_regex, args.not_freeze_regex
        )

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

        if args.swa is True:
            swa_callback = StochasticWeightAveraging(
                network_config["learning_rate"],
                swa_epoch_start=args.warmup_steps,
            )
            callbacks.append(swa_callback)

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

        if args.spectral_norm_power_iterations is not None:
            spectral_norm = SpectralNorm(
                n_power_iterations=args.spectral_norm_power_iterations
            )
            callbacks.append(spectral_norm)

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
                "network_config": network_config,
                "augment_arguments": augment_arguments,
                "transform_arguments": transform_arguments,
            },
        )

        if args.correct_classification_bias is True and n_classes == 2:
            pos = len([x for x in classes if x in positive_labels])
            neg = len(classes) - pos
            set_classification_layer_bias(pos, neg, network)

        trainer = Trainer(
            accelerator=accelerator,
            devices=devices,
            logger=pl_logger,
            callbacks=callbacks,
            precision=args.precision,
            max_epochs=args.max_epochs,
            enable_checkpointing=ckpt,
            gradient_clip_val=args.gradient_clip_val,
            strategy=strategy,
            accumulate_grad_batches=args.accumulate_grad_batches,
            check_val_every_n_epoch=1,
            limit_train_batches=steps_per_epoch,
            use_distributed_sampler=False,
        )

        trainer.fit(
            network, train_loader, train_val_loader, ckpt_path=ckpt_path
        )

        ckpt_list = ["last", "best"] if ckpt is True else ["last"]
        for ckpt_key in ckpt_list:
            test_metrics = trainer.test(
                network,
                validation_loader,
                ckpt_path=ckpt_key,
                weights_only=False,
            )[0]
            for k in test_metrics:
                out = test_metrics[k]
                if n_classes == 2 or args.objective == "ord":
                    try:
                        value = float(out.detach().numpy())
                    except Exception:
                        value = float(out)
                    x = {
                        "metric": k,
                        "checkpoint": ckpt_key,
                        "val_fold": val_fold,
                        "idx": 0,
                        "value": value,
                        "n_train": len(train_pids),
                        "n_val": len(val_pids),
                    }
                    csv_logger.log(x)
                    logger.info(x)
                else:
                    if isinstance(out, float):
                        out = [out]
                    for i, v in enumerate(out):
                        x = {
                            "metric": k,
                            "checkpoint": ckpt_key,
                            "val_fold": val_fold,
                            "idx": i,
                            "value": v,
                            "n_train": len(train_pids),
                            "n_val": len(val_pids),
                        }
                        csv_logger.log(x)
                        logger.info(x)
            trainer.test_loop._results.clear()

        csv_logger.write()
        logger.info("=" * 80)
        if args.delete_checkpoints is True:
            delete_checkpoints(trainer)

        teardown_everything(
            [
                trainer,
                network,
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
            network,
            train_dataset,
            train_dataset_no_aug,
            train_dataset_val,
            validation_dataset,
            train_loader,
            train_val_loader,
            validation_loader,
        )
