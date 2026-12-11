import sys
from copy import deepcopy

import monai
import numpy as np
import torch
from lightning.pytorch import Trainer

from adell_mri.entrypoints.assemble_args import Parser
from adell_mri.entrypoints.classification._utils import (
    configure_loss_fn,
    create_classification_network,
    create_transform_arguments,
    extract_confounder_info,
    resolve_n_classes_and_labels,
    use_deconfounding,
)
from adell_mri.modules.classification.pl import AveragingEnsemblePL
from adell_mri.modules.config_parsing import parse_config_cat, parse_config_unet
from adell_mri.transform_factory.transforms import ClassificationTransforms
from adell_mri.utils.bootstrap_metrics import bootstrap_metric
from adell_mri.utils.dataset import Dataset
from adell_mri.utils.generic_utils import safe_collate
from adell_mri.utils.parser import get_params, merge_args, parse_ids
from adell_mri.utils.pl_utils import get_devices
from adell_mri.utils.python_logging import get_logger
from adell_mri.utils.torch_utils import (
    get_generator_and_rng,
    load_checkpoint_to_model,
)

logger = get_logger(__name__)


def main(arguments):
    parser = Parser()

    parser.add_argument_by_key(
        [
            ("classification_net_type", "net_type"),
            ("classification_objective", "objective"),
            "encoder_checkpoint",
            "params_from",
            "dataset_json",
            "image_keys",
            "clinical_feature_keys",
            "adc_keys",
            "label_keys",
            "mask_key",
            "cat_confounder_keys",
            "cont_confounder_keys",
            "exclude_surrogate_variables",
            "n_features_deconfounder",
            "image_masking",
            "image_crop_from_mask",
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
            "batch_size",
            "config_file",
            "dev",
            "seed",
            "n_workers",
            "metric_path",
            "test_ids",
            "one_to_one",
            "ensemble",
            ("test_checkpoints", "checkpoints"),
            "exclude_from_state_dict",
        ]
    )

    args = parser.parse_args(arguments)

    if args.params_from is not None:
        param_dict = get_params(args.params_from)
        args = merge_args(args, param_dict, sys.argv[1:])

    _g, rng = get_generator_and_rng(args.seed)

    accelerator, devices, _strategy = get_devices(args.dev)

    output_file = open(args.metric_path, "w")

    if args.clinical_feature_keys is None:
        clinical_feature_keys = []
    else:
        clinical_feature_keys = args.clinical_feature_keys

    data_dict = Dataset(args.dataset_json, rng=rng)

    presence_keys = args.image_keys + [args.label_keys]
    if args.mask_key is not None:
        presence_keys.append(args.mask_key)
    if args.image_crop_from_mask is not None:
        presence_keys.append(args.image_crop_from_mask)
    if args.cat_confounder_keys is not None:
        presence_keys.extend(args.cat_confounder_keys)
    if args.cont_confounder_keys is not None:
        presence_keys.extend(args.cont_confounder_keys)
    if not use_deconfounding(args):
        presence_keys.extend(clinical_feature_keys)

    data_dict.filter_dictionary(
        filters_presence=presence_keys,
        possible_labels=args.possible_labels,
        label_key=args.label_keys,
        filters=args.filter_on_keys,
        fill_conditional=args.fill_conditional,
        fill_missing_with_value=args.fill_missing_with_placeholder,
    )
    data_dict.subsample_dataset(
        subsample_size=args.subsample_size,
        strata_key=args.label_keys,
    )

    n_classes, label_groups, positive_labels, _ = resolve_n_classes_and_labels(
        args, data_dict
    )

    if len(data_dict) == 0:
        raise Exception(
            "No data available for testing "
            "(dataset={}; keys={}; labels={})".format(
                args.dataset_json, args.image_keys, args.label_keys
            )
        )

    keys = args.image_keys
    adc_keys = args.adc_keys if args.adc_keys is not None else []
    mask_key = args.mask_key
    input_keys = deepcopy(keys)
    if mask_key is not None:
        input_keys.append(mask_key)
    adc_keys = [k for k in adc_keys if k in keys]

    cat_key, cont_key, cat_vars, cont_vars = extract_confounder_info(
        args, data_dict
    )

    if args.net_type == "unet":
        network_config, _ = parse_config_unet(
            args.config_file, len(input_keys), n_classes
        )
    else:
        network_config = parse_config_cat(args.config_file)

    if args.batch_size is not None:
        network_config["batch_size"] = args.batch_size

    if "batch_size" not in network_config:
        network_config["batch_size"] = 1

    if network_config["batch_size"] > len(data_dict):
        network_config["batch_size"] = len(data_dict)

    all_pids = [k for k in data_dict]

    logger.info("Setting up transforms...")
    transform_arguments = create_transform_arguments(
        args,
        include_label_info=True,
        n_classes=n_classes,
        label_groups=label_groups,
        positive_labels=positive_labels,
        include_confounder_transforms=True,
    )

    transforms_val = ClassificationTransforms(
        **transform_arguments
    ).transforms()
    transforms_val.set_random_state(args.seed)

    if args.test_ids is not None:
        all_test_ids = parse_ids(args.test_ids)
    else:
        all_test_ids = [all_pids]
    for iteration in range(len(all_test_ids)):
        test_ids = all_test_ids[iteration]
        test_list = [data_dict[pid] for pid in test_ids if pid in data_dict]

        logger.info("Testing fold %d", iteration)
        for u, c in zip(
            *np.unique(
                [x[args.label_keys] for x in test_list],
                return_counts=True,
            )
        ):
            logger.info("Cases(%s) = %s", u, c)

        test_dataset = monai.data.CacheDataset(
            test_list,
            transforms_val,
            num_workers=args.n_workers,
            cache_rate=args.cache_rate,
        )

        torch.ones([1]).to("cuda" if "cuda" in args.dev else "cpu")

        configure_loss_fn(
            network_config,
            n_classes,
            objective=args.objective,
        )

        test_loader = monai.data.ThreadDataLoader(
            test_dataset,
            batch_size=network_config["batch_size"],
            shuffle=False,
            num_workers=args.n_workers,
            collate_fn=safe_collate,
        )

        logger.info("Setting up testing...")
        if args.net_type == "unet":
            act_fn = network_config["activation_fn"]
        else:
            act_fn = "swish"  # noqa
        batch_preprocessing = None  # noqa

        if args.one_to_one is True:
            checkpoint_list = [args.checkpoints[iteration]]
        else:
            checkpoint_list = args.checkpoints
        all_networks = []
        if args.exclude_from_state_dict is None:
            exclude_from_state_dict = []
        else:
            exclude_from_state_dict = args.exclude_from_state_dict
        for checkpoint in checkpoint_list:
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
                train_loader_call=None,
                max_epochs=None,
                warmup_steps=None,
                start_decay=None,
                clinical_feature_means=None,
                clinical_feature_stds=None,
            )
            load_checkpoint_to_model(
                network,
                checkpoint,
                ["loss_fn.weight"] + exclude_from_state_dict,
            )
            all_networks.append(network)

        if args.ensemble is None:
            for network_idx, network in enumerate(all_networks):
                checkpoint = checkpoint_list[network_idx]
                network = network.eval()
                trainer = Trainer(accelerator=accelerator, devices=devices)
                test_metrics = trainer.test(
                    network,
                    test_loader,
                    weights_only=False,
                )[0]
                for k in test_metrics:
                    out = test_metrics[k]
                    if isinstance(out, float) or n_classes <= 2:
                        try:
                            value = float(out.detach().numpy())
                        except Exception:
                            value = float(out)
                        idx = 0
                    else:
                        if n_classes > 2:
                            k_split = k.split("_")
                            if k_split[-1].isdigit():
                                k, idx = (
                                    "_".join(k_split[:-1]),
                                    k_split[-1],
                                )
                            else:
                                k, idx = "_".join(k_split), 0
                        else:
                            idx = 0
                        try:
                            value = float(out.detach().numpy())
                        except Exception:
                            value = float(out)
                    x = "{},{},{},{},{}".format(
                        k, checkpoint, iteration, idx, value
                    )
                    output_file.write(x + "\n")
                    logger.info(x)
                if "T_AUC" in network.test_metrics:
                    mean, (upper, lower) = bootstrap_metric(
                        network.test_metrics["T_AUC"], 100, 0.5
                    )
                    for idx, (m, u, low) in enumerate(zip(mean, upper, lower)):
                        x = "{},{},{},{},{}".format(
                            "T_AUC_mean",
                            checkpoint,
                            iteration,
                            idx,
                            m,
                        )
                        output_file.write(x + "\n")
                        logger.info(x)
                        x = "{},{},{},{},{}".format(
                            "T_AUC_lower",
                            checkpoint,
                            iteration,
                            idx,
                            u,
                        )
                        output_file.write(x + "\n")
                        logger.info(x)
                        x = "{},{},{},{},{}".format(
                            "T_AUC_upper",
                            checkpoint,
                            iteration,
                            idx,
                            low,
                        )
                        output_file.write(x + "\n")
                        logger.info(x)

        else:
            ensemble_network = AveragingEnsemblePL(
                networks=all_networks,
                n_classes=n_classes,
                idx=0,
            )
            ensemble_network = ensemble_network.eval()
            trainer = Trainer(accelerator=accelerator, devices=devices)
            test_metrics = trainer.test(
                ensemble_network,
                test_loader,
                weights_only=False,
            )[0]
            for k in test_metrics:
                out = test_metrics[k]
                try:
                    value = float(out.detach().numpy())
                except Exception:
                    value = float(out)
                if n_classes > 2:
                    k_split = k.split("_")
                    if k_split[-1].isdigit():
                        k, idx = (
                            "_".join(k_split[:-1]),
                            k_split[-1],
                        )
                    else:
                        k, idx = "_".join(k_split), 0
                else:
                    idx = 0
                x = "{},{},{},{},{}".format(
                    k, "ensemble", iteration, idx, value
                )
                output_file.write(x + "\n")
                logger.info(x)
            if "T_AUC" in ensemble_network.test_metrics:
                mean, (upper, lower) = bootstrap_metric(
                    ensemble_network.test_metrics["T_AUC"],
                    samples=10000,
                    sample_size=0.5,
                )
                for idx, (m, u, l) in enumerate(zip(mean, upper, lower)):
                    x = "{},{},{},{},{}".format(
                        "T_AUC_mean", "ensemble", iteration, idx, m
                    )
                    output_file.write(x + "\n")
                    logger.info(x)
                    x = "{},{},{},{},{}".format(
                        "T_AUC_lower",
                        "ensemble",
                        iteration,
                        idx,
                        u,
                    )
                    output_file.write(x + "\n")
                    logger.info(x)
                    x = "{},{},{},{},{}".format(
                        "T_AUC_upper",
                        "ensemble",
                        iteration,
                        idx,
                        l,
                    )
                    output_file.write(x + "\n")
                    logger.info(x)
