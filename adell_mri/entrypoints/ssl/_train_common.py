"""
Shared helpers for the SSL training entrypoints.
"""

from typing import Any

import numpy as np

from adell_mri.utils.network_factories import get_ssl_checkpoint_net_type
from adell_mri.utils.pl_utils import get_ckpt_callback


def resolve_ssl_schedule(args: Any, steps_per_epoch: int) -> dict:
    """
    Resolves the training schedule for SSL training.

    Args:
        args (Any): parsed CLI arguments.
        steps_per_epoch (int): number of steps per epoch.

    Returns:
        dict: schedule entries (``steps_per_epoch_optim``, ``max_epochs``,
            ``max_steps``, ``max_steps_optim``, ``warmup_steps``,
            ``check_val_every_n_epoch`` and ``val_check_interval``).
    """
    steps_per_epoch_optim = max(
        1, int(np.ceil(steps_per_epoch / args.accumulate_grad_batches))
    )
    return {
        "steps_per_epoch_optim": steps_per_epoch_optim,
        "max_epochs": args.max_epochs,
        "max_steps": -1,
        "max_steps_optim": int(args.max_epochs * steps_per_epoch_optim),
        "warmup_steps": int(args.warmup_epochs * steps_per_epoch_optim),
        "check_val_every_n_epoch": args.check_val_every_n_epoch,
        "val_check_interval": None,
    }


def resolve_ssl_n_workers(args: Any, devices: Any) -> int:
    """
    Resolves the number of data loader workers per device.

    Args:
        args (Any): parsed CLI arguments.
        devices (Any): devices as returned by :func:`get_devices`.

    Returns:
        int: number of workers.
    """
    if isinstance(devices, list):
        return args.n_workers // len(devices)
    return args.n_workers // devices


def build_ssl_checkpoint_callback(
    args: Any,
    max_epochs: int,
    train_pids: list[str],
    network_config: dict,
    transform_arguments: dict,
    ssl: Any,
) -> tuple[Any, str | None, str]:
    """
    Builds the checkpoint callback for SSL training.

    Args:
        args (Any): parsed CLI arguments.
        max_epochs (int): maximum number of epochs.
        train_pids (list[str]): training IDs.
        network_config (dict): network configuration.
        transform_arguments (dict): transform arguments.
        ssl (Any): the SSL network (used to infer the checkpoint net
            type).

    Returns:
        tuple[Any, str | None, str]: checkpoint callback, checkpoint path
            and status.
    """
    return get_ckpt_callback(
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_name=args.checkpoint_name,
        max_epochs=max_epochs,
        resume_from_last=args.resume_from_last,
        val_fold=None,
        monitor="val_loss",
        metadata={
            "train_pids": train_pids,
            "network_config": network_config,
            "transform_arguments": transform_arguments,
            "ssl_method": args.ssl_method,
            "net_type": get_ssl_checkpoint_net_type(ssl),
        },
    )


def get_ssl_crop_from_mask_args(args: Any) -> dict:
    """
    Resolves the crop-from-mask arguments for SSL training.

    Mirrors the classification strategy: when ``image_crop_from_mask`` is
    set, the associated mask key must be present in the dataset and is
    passed to :class:`~adell_mri.transform_factory.transforms.SSLTransforms`
    so that images are cropped around the mask during training.

    Args:
        args (Any): parsed CLI arguments.

    Returns:
        dict: with ``image_crop_from_mask`` (the key used by
            ``SSLTransforms``) and ``presence_keys`` (dataset keys which
            must be present, to be appended to the image keys).
    """
    image_crop_from_mask = getattr(args, "image_crop_from_mask", None)
    presence_keys = (
        [image_crop_from_mask] if image_crop_from_mask is not None else []
    )
    return {
        "image_crop_from_mask": image_crop_from_mask,
        "presence_keys": presence_keys,
    }


def log_ssl_metrics(
    output_file: Any, test_metrics: dict, train_pids: list[str]
) -> None:
    """
    Writes the SSL test metrics to the metrics CSV file.

    Args:
        output_file (Any): file object open for writing.
        test_metrics (dict): metrics as returned by ``trainer.test``.
        train_pids (list[str]): training IDs written as a final row.
    """
    for k, out in test_metrics.items():
        try:
            value = float(out.detach().numpy())
        except Exception:
            value = float(out)
        x = f"{k},{0},{0},{value}"
        output_file.write(x + "\n")
    x = "{},{},{},{}".format("train_ids", 0, 0, ":".join(train_pids))
    output_file.write(x + "\n")
