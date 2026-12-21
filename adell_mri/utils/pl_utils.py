"""
Functions that return correctly configured callbacks and objects for PyTorch
Lightning.
"""

import atexit
import gc
import os
from typing import Any, Dict, List, Tuple, Union

import numpy as np
import torch
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks.model_checkpoint import ModelCheckpoint
from lightning.pytorch.loggers import Logger

from adell_mri.utils.pl_callbacks import (
    EMACallback,
    ModelCheckpointWithMetadata,
)
from adell_mri.utils.python_logging import get_logger

logger = get_logger(__name__)

ADELL_PARALLEL_STRATEGY = os.environ.get("ADELL_PARALLEL_STRATEGY", "ddp")
VAL_CHECK_EPOCHS = 5


class GPULock:
    """
    Manages locking and unlocking GPU devices for exclusive use.

    This class allows locking specific GPU devices to prevent multiple
    processes from accessing them concurrently. GPU devices can be locked,
    unlocked, and the first available unlocked GPU can be locked automatically.
    """

    def __init__(self, path: str = ".gpu_lock"):
        """
        Args:
            path (str, optional): path to file containing the GPU lock
                information. Defaults to ".gpu_lock".
        """
        self.path = path

        self.locked_gpus = []
        self.available_devices = [
            str(i) for i in range(torch.cuda.device_count())
        ]
        atexit.register(self.unlock_all)

    def get_locked_gpus(self) -> list[str]:
        """
        Returns locked GPUs

        Returns:
            list[str]: list with locked GPUs.
        """
        if os.path.exists(self.path):
            with open(self.path, "r") as o:
                locked_gpus = [
                    x.strip() for x in o.readlines() if x.strip() != ""
                ]
            return locked_gpus
        else:
            return []

    def lock(self, i: int) -> None:
        """
        Locks a GPU with a given index. Raises an exception if `i` does not
        correspond to any GPU and if `i` corresponds to a GPU which is already
        locked.

        Args:
            i (int): GPU index to lock.
        """
        i = str(i)
        if i not in self.available_devices:
            raise Exception(
                f"GPU {i} not in available devices {self.available_devices}"
            )
        locked_gpus = self.get_locked_gpus()
        if i not in locked_gpus + self.locked_gpus:
            locked_gpus.append(i)
        else:
            raise Exception(f"GPU {i} is already locked")
        with open(self.path, "w") as o:
            o.write("\n".join(locked_gpus))
        self.locked_gpus.append(i)

    def unlock(self, i: int) -> None:
        """
        Unlocks a GPU with a given index.

        Args:
            i (int): GPU index to unlock.
        """
        i = str(i)
        locked_gpus = [x for x in self.get_locked_gpus() if x != i]
        with open(self.path, "w") as o:
            o.write("\n".join(locked_gpus))

    def lock_first_available(self) -> int:
        """
        Identifies an available GPU and locks it. Raises Exception if no GPUs
        are available.

        Returns:
            int: index of locked GPU.
        """
        locked_gpus = self.get_locked_gpus()
        gpu_to_lock = None
        for i in range(torch.cuda.device_count()):
            i = str(i)
            if i not in locked_gpus:
                gpu_to_lock = i
                break
        if gpu_to_lock is None:
            raise Exception("No available GPUs to lock")
        self.lock(gpu_to_lock)
        return gpu_to_lock

    def unlock_all(self) -> None:
        """
        Unlocks all locked GPUs.
        """
        logger.info("Unlocking GPUs %s", self.locked_gpus)
        locked_gpus = self.get_locked_gpus()
        for locked_gpu in locked_gpus:
            self.unlock(locked_gpu)


def delete_checkpoints(trainer: Trainer) -> None:
    """
    Convenience function to delete checkpoints.

    Args:
        trainer (Trainer): a Lightning Trainer object.
    """

    def delete(path: str, verbose: bool = False) -> None:
        if os.path.exists(path):
            os.remove(path)
        elif verbose is True:
            logger.debug(
                "Warning: %s does not exist and has not been deleted", path
            )

    if hasattr(trainer, "checkpoint_callbacks"):
        for ckpt_callback in trainer.checkpoint_callbacks:
            if hasattr(ckpt_callback, "best_model_path"):
                if isinstance(ckpt_callback.best_model_path, (list, tuple)):
                    for bmp in ckpt_callback.best_model_path:
                        delete(bmp)
                else:
                    delete(ckpt_callback.best_model_path)
            if hasattr(ckpt_callback, "last_model_path"):
                delete(ckpt_callback.last_model_path)


def teardown_trainer(trainer: Trainer) -> None:
    """
    Teardown of a Lightning Trainer: finalizes its loggers, clears the
    results of its loops and drops the references it holds to the model
    and the datamodule.

    Args:
        trainer (Trainer): a Lightning Trainer object.
    """
    pl_loggers = getattr(trainer, "loggers", None)
    if pl_loggers is None:
        pl_loggers = []
    elif not isinstance(pl_loggers, (list, tuple)):
        pl_loggers = [pl_loggers]
    for lg in pl_loggers:
        try:
            lg.finalize("success")
        except Exception as e:
            logger.warning("Could not finalize logger %s: %s", lg, e)
    for loop_name in ("fit_loop", "validate_loop", "test_loop", "predict_loop"):
        results = getattr(getattr(trainer, loop_name, None), "_results", None)
        if results is not None:
            try:
                results.clear()
            except Exception as e:
                logger.warning(
                    "Could not clear results of %s: %s", loop_name, e
                )
    for attr in ("model", "datamodule"):
        try:
            if getattr(trainer, attr, None) is not None:
                setattr(trainer, attr, None)
        except Exception as e:
            logger.warning("Could not delete trainer.%s: %s", attr, e)


def teardown_module(module: torch.nn.Module) -> None:
    """
    Teardown of a torch.nn.Module: clears gradients, drops the reference
    to the Lightning Trainer (if any) and moves the module to the CPU so
    that the GPU memory it occupies can be reclaimed.

    Args:
        module (torch.nn.Module): the module to be torn down.
    """
    try:
        module.zero_grad(set_to_none=True)
    except Exception as e:
        logger.warning("Could not clear gradients of %s: %s", module, e)
    if getattr(module, "trainer", None) is not None:
        try:
            module.trainer = None
        except Exception:
            pass
    try:
        module.to("cpu")
    except Exception as e:
        logger.warning("Could not move module %s to the CPU: %s", module, e)


def teardown_dataloader(dataloader: Any) -> None:
    """
    Teardown of a dataloader: shuts down persistent worker processes and
    closes any remaining resources. Also handles wrapped loaders (e.g.,
    MONAI's ThreadDataLoader or Lightning's CombinedLoader).

    Args:
        dataloader (Any): the dataloader to be torn down.
    """
    candidates = [dataloader]
    wrapped_loader = getattr(dataloader, "_loader", None)
    if wrapped_loader is not None:
        candidates.append(wrapped_loader)
    for candidate in candidates:
        iterator = getattr(candidate, "__dict__", {}).get("_iterator", None)
        if iterator is not None:
            shutdown_workers = getattr(iterator, "_shutdown_workers", None)
            if callable(shutdown_workers):
                try:
                    shutdown_workers()
                except Exception as e:
                    logger.warning(
                        "Could not shut down dataloader workers: %s", e
                    )
            try:
                candidate._iterator = None
            except Exception:
                pass
    close = getattr(dataloader, "close", None)
    if callable(close):
        try:
            close()
        except Exception as e:
            logger.warning("Could not close dataloader %s: %s", dataloader, e)


def teardown_everything(
    objects: Union[List[Any], Tuple[Any, ...], Any]
) -> None:
    """
    Convenience function to tear down objects created during a training
    fold, e.g., after each cross-validation fold.

    Performs the necessary teardown for each object in the given list:
    trainers are finalized and their references to heavy objects are
    dropped, modules are cleared of gradients and moved to the CPU,
    dataloader workers are shut down and any remaining resources are
    closed. Afterwards, the garbage collector is run and the CUDA cache
    is emptied.

    Note that the caller is still responsible for deleting its own
    references to the objects (e.g., with `del`) so that their memory can
    be reclaimed by the garbage collector.

    Args:
        objects (Union[List[Any], Tuple[Any, ...], Any]): list of objects
            to be deleted (e.g., Trainers, LightningModules, Datasets,
            DataLoaders, samplers). A single object is also accepted.
    """
    if not isinstance(objects, (list, tuple)):
        objects = [objects]
    for obj in objects:
        if obj is None:
            continue
        try:
            if isinstance(obj, Trainer):
                teardown_trainer(obj)
            elif isinstance(obj, torch.nn.Module):
                teardown_module(obj)
            else:
                teardown_dataloader(obj)
        except Exception as e:
            logger.warning(
                "Could not tear down object of type %s: %s", type(obj), e
            )
    gc.collect()
    if torch.cuda.is_available() is True:
        torch.cuda.empty_cache()


def allocated_memory_per_gpu() -> Dict[int, int]:
    """
    Returns a dictionary with the allocated memory per GPU.

    Returns:
        Dict: dictionary with GPU ids (0,1,2,...) as keys and the amount of
            allocated memory as values.
    """
    output = {}
    for i in range(torch.cuda.device_count()):
        output[i] = torch.cuda.memory_allocated(i)
    return output


def get_emptiest_gpus(n: int = 1) -> List[int]:
    """
    Gets the ids for the n emptiest GPUs.

    Args:
        n (int, optional): number of ids to retrieve. Defaults to 1.

    Returns:
        int:
    """
    mem = allocated_memory_per_gpu()
    least_mem_gpu = sorted(
        allocated_memory_per_gpu().keys(), key=lambda i: mem[i]
    )[:n]
    return least_mem_gpu


def get_step_information(
    max_epochs: int,
    steps_per_epoch: int,
    warmup_epochs: int,
    accumulate_grad_batches: int,
    n_devices: int,
    n_images: int,
    batch_size: int,
) -> Tuple[int, int, int, int, int]:
    """
    Gets step information (maximum number of steps, maximum number of
    optimizer steps, number of warmup steps how often validation checks are run
    and the validation check interval) from the maximum number of epochs, the
    number of steps per epochs, the number of warmup epochs, for how many batches
    gradients are accumulated, how many devices the network is being runned on,
    the total number of images used for training and the batch size.

    This does all the heavy work that is necessary for LR schedulers and for the
    Lightning optimizer.

    If the number of steps per epoch is `None`, then max_steps is -1 as this is
    what is expected by Lightning.

    Args:
        max_epochs (int): maximum number of epochs.
        steps_per_epoch (int): number of steps per epoch.
        warmup_epochs (int): number of warmup steps.
        accumulate_grad_batches (int): number of gradient accumulation steps.
        n_devices (int): number of traing devices.
        n_images (int): number of images (samples) in dataset.
        batch_size (int): batch size.

    Returns:
        max_steps (int) - total number of steps.
        max_step_params (int) - total number of optimizer steps.
        warmup_steps (int) -
        check_val_every_n_epoch (int)
        val_check_interval (int)
    """
    agb = accumulate_grad_batches
    if steps_per_epoch is not None:
        steps_per_epoch = steps_per_epoch
        steps_per_epoch_optim = int(np.ceil(steps_per_epoch / agb))
        max_steps = max_epochs * steps_per_epoch
        max_epochs = -1
        max_steps_optim = max_epochs * steps_per_epoch_optim
        warmup_steps = warmup_epochs * steps_per_epoch_optim
        check_val_every_n_epoch = None
        val_check_interval = VAL_CHECK_EPOCHS * steps_per_epoch
    else:
        bs = batch_size
        steps_per_epoch = n_images // (bs * n_devices)
        steps_per_epoch = int(np.ceil(steps_per_epoch / agb))
        max_steps = -1
        max_steps_optim = max_epochs * steps_per_epoch
        warmup_steps = warmup_epochs * steps_per_epoch
        check_val_every_n_epoch = VAL_CHECK_EPOCHS
        val_check_interval = None

    warmup_steps = int(warmup_steps)
    max_steps_optim = int(max_steps_optim)
    return (
        max_steps,
        max_steps_optim,
        warmup_steps,
        check_val_every_n_epoch,
        val_check_interval,
    )


def get_batch_size_and_steps_per_epoch(
    batch_size: int,
    n_devices: int,
    dataset_size: int,
    steps_per_epoch: int | None = None,
    n_samples: int | None = None,
    logger_: Any = None,
) -> Tuple[int, int, int]:
    """
    Resolves the per-device batch size and the number of training batches per
    epoch.

    The batch size is reduced when it does not fit the dataset (a batch size of
    at least one is always kept). When ``steps_per_epoch`` is not specified, it
    is derived from the number of available samples and the global batch size.

    Args:
        batch_size (int): requested per-device batch size.
        n_devices (int): number of training devices.
        dataset_size (int): number of records in the training dataset.
        steps_per_epoch (int | None, optional): explicit number of batches per
            epoch. Defaults to None.
        n_samples (int | None, optional): number of samples available per
            epoch. Defaults to None (``dataset_size``).
        logger_ (Any, optional): logger used to report batch size changes.
            Defaults to None.

    Returns:
        tuple[int, int, int]: per-device batch size, global batch size and
            number of batches per epoch.
    """
    bs = max(1, int(batch_size))
    real_bs = bs * n_devices
    if dataset_size < real_bs:
        new_bs = max(1, dataset_size // n_devices)
        if logger_ is not None:
            logger_.info(
                "Batch size changed from %s to %s (dataset too small)",
                bs,
                new_bs,
            )
        bs = new_bs
        real_bs = bs * n_devices
    if steps_per_epoch is None or steps_per_epoch <= 0:
        if n_samples is None:
            n_samples = dataset_size
        steps_per_epoch = max(1, int(n_samples) // real_bs)
    return bs, real_bs, int(steps_per_epoch)


def log_steps_per_epoch(
    logger_: Any,
    steps_per_epoch: int,
    train_batches: int,
    batch_size: int,
    n_devices: int,
    dataset_size: int,
) -> None:
    """
    Logs the resolved training schedule.

    Args:
        logger_ (Any): logger.
        steps_per_epoch (int): number of batches per epoch.
        train_batches (int): number of batches in the training loader.
        batch_size (int): per-device batch size.
        n_devices (int): number of training devices.
        dataset_size (int): number of records in the training dataset.
    """
    logger_.info(
        "Training with steps_per_epoch=%s (train batches=%s, "
        "batch_size=%s, devices=%s, samples_per_epoch=%s, train_size=%s)",
        steps_per_epoch,
        train_batches,
        batch_size,
        n_devices,
        steps_per_epoch * batch_size * n_devices,
        dataset_size,
    )


def get_ckpt_callback(
    checkpoint_dir: str,
    checkpoint_name: str,
    max_epochs: int,
    max_steps: int = None,
    resume_from_last: bool = False,
    val_fold: int = None,
    monitor: str = "val_loss",
    n_best_ckpts: int = 1,
    metadata: dict = None,
) -> tuple[ModelCheckpoint, str, str]:
    """
    Gets a checkpoint callback for PyTorch Lightning. The format for
        for the last and 2 best checkpoints, respectively is:
        1. "{name}_fold{fold}_last.ckpt"
        2. "{name}_fold{fold}_best_{epoch}_{monitor:.3f}.ckpt"

        Args:
            checkpoint_dir (str): directory where checkpoints will be stored.
            checkpoint_name (str): root name for checkpoint.
            max_epochs (int): maximum number of training epochs (used to check if
                training has finished when resume_from_last==True).
            max_steps (int, optional): maximum number of training steps (used to
                check if training has finished when resume_from_last==True).
                Defaults to None.
            resume_from_last (bool, optional): whether training should be resumed in
                case a checkpoint is detected. Defaults to True.
            val_fold (int, optional): ID for the validation fold. Defaults to None.
            monitor (str, optional): metric which should be monitored when defining
                the best checkpoints. Defaults to "val_loss".
            n_best_ckpts (int, optional): number of best performing models to be
                saved. Defaults to 1.
            metadata (dict, optional): metadata to store with checkpoint. Defaults
                to None.

        Returns:
            ModelCheckpoint: PyTorch Lightning checkpoint callback.
    """
    ckpt_path = None
    ckpt_callback = None
    status = None

    if (checkpoint_dir is not None) and (checkpoint_name is not None):
        if val_fold is not None:
            ckpt_name = checkpoint_name + "_fold" + str(val_fold)
            ckpt_last = checkpoint_name + "_fold" + str(val_fold)
        else:
            ckpt_name = checkpoint_name
            ckpt_last = checkpoint_name
        ckpt_name = ckpt_name + "_best_{epoch}_{" + monitor + ":.3f}"
        if "loss" in monitor:
            mode = "min"
        else:
            mode = "max"
        ckpt_callback = ModelCheckpointWithMetadata(
            dirpath=checkpoint_dir,
            filename=ckpt_name,
            monitor=monitor,
            save_last=True,
            save_top_k=n_best_ckpts,
            mode=mode,
            metadata=metadata,
            link_best_as_last=False,
        )

        ckpt_last = ckpt_last + "_last"
        ckpt_callback.CHECKPOINT_NAME_LAST = ckpt_last
        ckpt_last_full = os.path.join(checkpoint_dir, ckpt_last + ".ckpt")
        if os.path.exists(ckpt_last_full) and resume_from_last is True:
            ckpt_path = ckpt_last_full
            if max_steps is not None:
                value = max_steps
                key = "step"
            else:
                value = max_epochs
                key = "epoch"
            ckpt_value = torch.load(ckpt_path, weights_only=False)[key]
            if ckpt_value >= (value - 1):
                logger.info("Training has finished for this fold, skipping")
                status = "finished"
            else:
                logger.info(
                    "Resuming training from checkpoint in %s (%s=%s)",
                    ckpt_path,
                    key,
                    ckpt_value,
                )
    return ckpt_callback, ckpt_path, status


def get_pl_logger(
    summary_name: str,
    summary_dir: str,
    project_name: str,
    tracking_uri: str = None,
    resume: str = "allow",
    fold: int = None,
    tags: dict[str, Any] = None,
    log_model: bool = False,
    logger_type: str = "wandb",
) -> Logger:
    """
    Defines a Wandb/MLFlow logger for PyTorch Lightning. Each run is
        configured as "{project_name}/{summary_name}_fold{fold}".

        Args:
            summary_name (str): name of the run.
            summary_dir (str): directory where summaries are stored (not used if
                in MLFlow logging if tracking_uri is specified).
            project_name (str): name of the project for WandB and experiment for
                MLFlow.
            tracking_uri (str, optional): tracking URI for MLFlow logger. Required
                for any logging. Defaults to None.
            resume (str): how the metric registry in Wandb should be resumed.
                Details in https://docs.wandb.ai/guides/track/advanced/resuming.
            fold (int, optional): ID for the validation fold. Defaults to None.
            tags (dict[str, Any], optional): tags which will be stored as a part
                of MLFlow logging.
            log_model (bool, optional): logs models with loggers as artefacts.
                Defaults to False.
            logger_type (str, optional): type of logger. Defaults to wandb (can be
                one of ['wandb', 'mlflow'])

        Returns:
            Logger:
    """
    logger = None
    if (summary_name is not None) and (project_name is not None):
        run_name = summary_name.replace(":", "_")
        if logger_type == "wandb":
            from lightning.pytorch.loggers import WandbLogger

            import wandb

            if fold is not None:
                run_name = run_name + f"_fold{fold}"

            wandb.finish()
            wandb_resume = resume
            if wandb_resume == "none":
                wandb_resume = None
            logger = WandbLogger(
                save_dir=summary_dir,
                project=project_name,
                name=run_name,
                version=run_name,
                reinit="finish_previous",
                resume=wandb_resume,
                log_model=log_model,
                dir=summary_dir,
            )
        elif logger_type == "mlflow":
            from lightning.pytorch.loggers import MLFlowLogger

            if fold is not None:
                run_name = run_name + f"/fold{fold}"

            logger = MLFlowLogger(
                experiment_name=project_name,
                run_name=run_name,
                tracking_uri=tracking_uri,
                tags=tags,
                log_model=log_model,
            )
    return logger


get_logger = get_pl_logger


def coerce_metric_value(out: Any) -> float:
    """
    Coerces a Lightning metric output to a float.

    Args:
        out (Any): metric output (tensor, float or array-like).

    Returns:
        float: the metric value.

    Raises:
        ValueError: if the metric cannot be converted.
    """
    try:
        return float(out.detach().numpy())
    except Exception:
        return float(out)


def decode_classification_metric(
    metric_name: str,
    out: Any,
    n_classes: int,
    objective: str | None = None,
) -> list[tuple[str, int, float]]:
    """
    Decodes a classification metric output into per-index rows.

    Binary classification and ordinal objectives yield a single scalar
    value; multi-class outputs are split into one row per class index.

    Args:
        metric_name (str): metric name.
        out (Any): metric output (tensor or float).
        n_classes (int): number of classes.
        objective (str | None, optional): classification objective
            (``"cat"`` or ``"ord"``). Defaults to None.

    Returns:
        list[tuple[str, int, float]]: ``(metric_name, class_index, value)``
            tuples.
    """
    if n_classes == 2 or objective == "ord":
        return [(metric_name, 0, coerce_metric_value(out))]
    if isinstance(out, float):
        out = [out]
    return [(metric_name, i, v) for i, v in enumerate(out)]


def log_test_metrics(
    csv_logger: Any,
    test_metrics: dict,
    ckpt_key: str,
    val_fold: int | None,
    n_train: int,
    n_val: int,
    decode: Any,
    logger: Any,
    log_method: Any = None,
) -> None:
    """
    Logs test metrics from a Lightning ``trainer.test`` run to a CSV
    logger.

    Args:
        csv_logger (Any): CSV logger with a ``log`` method.
        test_metrics (dict): metrics as returned by ``trainer.test``.
        ckpt_key (str): checkpoint key ("last" or "best").
        val_fold (int | None): validation fold index.
        n_train (int): number of training samples.
        n_val (int): number of validation samples.
        decode (Any): callable mapping ``(metric_name, output)`` to a list
            of ``(metric_name, index, value)`` tuples.
        logger (Any): python logger.
        log_method (Any, optional): callable used to log each row.
            Defaults to None (``logger.info``).
    """
    if log_method is None:
        log_method = logger.info
    for metric_name, out in test_metrics.items():
        for metric, index, value in decode(metric_name, out):
            row = {
                "metric": metric,
                "checkpoint": ckpt_key,
                "val_fold": val_fold,
                "idx": index,
                "value": value,
                "n_train": n_train,
                "n_val": n_val,
            }
            csv_logger.log(row)
            log_method(row)


def get_ema_callback(
    args: Any,
    steps_per_epoch: int,
    accumulate_grad_batches: int = 1,
    use_ceiling: bool = True,
    exclude_prefixes: list[str] | None = None,
) -> EMACallback:
    """
    Builds the exponential moving average callback.

    The number of optimizer steps per epoch is computed from
    ``steps_per_epoch`` and the gradient accumulation factor.

    Args:
        args (Any): parsed CLI arguments (requires ``ema_decay``,
            ``ema_start_epoch`` and ``ema_warmup_epochs``).
        steps_per_epoch (int): number of steps per epoch.
        accumulate_grad_batches (int, optional): gradient accumulation
            factor. Defaults to 1.
        use_ceiling (bool, optional): rounds the optimizer steps per epoch
            up instead of down. Defaults to True.
        exclude_prefixes (list[str] | None, optional): parameter name
            prefixes excluded from the moving average. Defaults to None.

    Returns:
        EMACallback: the configured callback.
    """
    if use_ceiling:
        steps_per_epoch_optim = max(
            1, int(np.ceil(steps_per_epoch / accumulate_grad_batches))
        )
    else:
        steps_per_epoch_optim = max(
            1, steps_per_epoch // accumulate_grad_batches
        )
    return EMACallback(
        decay=args.ema_decay,
        start_steps=int(args.ema_start_epoch * steps_per_epoch_optim),
        warmup_steps=int(args.ema_warmup_epochs * steps_per_epoch_optim),
        use_ema_weights=True,
        exclude_prefixes=exclude_prefixes,
    )


def build_trainer(
    args: Any,
    accelerator: str,
    devices: Any,
    strategy: str | None,
    logger: Logger | None = None,
    callbacks: list | None = None,
    enable_checkpointing: bool = False,
    steps_per_epoch: int | None = None,
    precision: str | None = None,
    check_val_every_n_epoch: int | None = None,
    deterministic: str | None = None,
    extra_kwargs: dict | None = None,
) -> Trainer:
    """
    Builds a Lightning trainer from the common CLI arguments.

    Args:
        args (Any): parsed CLI arguments (requires ``max_epochs``,
            ``gradient_clip_val`` and ``accumulate_grad_batches``).
        accelerator (str): accelerator ("cpu" or "gpu").
        devices (Any): devices as returned by :func:`get_devices`.
        strategy (str | None): parallelization strategy.
        logger (Logger | None, optional): Lightning logger. Defaults to
            None.
        callbacks (list | None, optional): trainer callbacks. Defaults to
            None.
        enable_checkpointing (bool, optional): whether checkpointing is
            enabled. Defaults to False.
        steps_per_epoch (int | None, optional): number of steps per epoch
            (``limit_train_batches``). Defaults to None.
        precision (str | None, optional): floating point precision.
            Defaults to None (Lightning default).
        check_val_every_n_epoch (int | None, optional): validation check
            frequency. Defaults to None (Lightning default).
        deterministic (str | None, optional): deterministic mode.
            Defaults to None (Lightning default).
        extra_kwargs (dict | None, optional): additional trainer keyword
            arguments. Defaults to None.

    Returns:
        Trainer: the configured trainer.
    """
    kwargs = {
        "accelerator": accelerator,
        "devices": devices,
        "logger": logger,
        "callbacks": callbacks if callbacks is not None else [],
        "max_epochs": args.max_epochs,
        "enable_checkpointing": enable_checkpointing,
        "gradient_clip_val": args.gradient_clip_val,
        "strategy": strategy,
        "accumulate_grad_batches": args.accumulate_grad_batches,
        "limit_train_batches": steps_per_epoch,
        "use_distributed_sampler": False,
    }
    if precision is not None:
        kwargs["precision"] = precision
    if check_val_every_n_epoch is not None:
        kwargs["check_val_every_n_epoch"] = check_val_every_n_epoch
    if deterministic is not None:
        kwargs["deterministic"] = deterministic
    if extra_kwargs:
        kwargs.update(extra_kwargs)
    return Trainer(**kwargs)


def resolve_n_devices(
    devices: list[int] | int | str,
) -> int:
    """
    Resolves the number of devices from a ``get_devices`` output.

    Args:
        devices (list[int] | int | str): devices as returned by
            :func:`get_devices` (a list of device IDs, a single device
            index or ``"auto"``).

    Returns:
        int: number of devices (1 for ``"auto"``).
    """
    if isinstance(devices, list):
        return len(devices)
    if isinstance(devices, int):
        return devices
    return 1


def get_devices(
    device_str: str, strategy: str = None
) -> Tuple[str, Union[List[int], int], str]:
    """
    Takes a string with form "{device}:{device_ids}" where device_ids is a
        comma separated list of device IDs (i.e. cuda:0,1).

        Args:
            device_str (str): device string. Can be "cpu" or "cuda" if no
                parallelization is necessary or "cuda:0,1" if training is to be
                distributed across GPUs 0 and 1, for instance.
            strategy (str): parallelization strategy. Defaults to None ("ddp" or
                the environment variable "ADELL_PARALLEL_STRATEGY").

        Returns:
            Tuple[str,Union[List[int],int],str]: a tuple containing the accelerator
                ("cpu" or "gpu") the devices (None or a list of devices as
                specified after the ":" in the device_str) and the parallelization
                strategy ("auto" if len(devices) > 0, None otherwise)
    """
    strategy_out = "auto"
    if ":" in device_str:
        accelerator = "gpu" if "cuda" in device_str else "cpu"
        try:
            devices = [int(i) for i in device_str.split(":")[-1].split(",")]
        except Exception:
            devices = "auto"
        if len(devices) > 1:
            if strategy is None:
                strategy = ADELL_PARALLEL_STRATEGY
            strategy_out = strategy
    else:
        accelerator = "gpu" if "cuda" in device_str else "cpu"
        devices = 1 if accelerator == "cpu" else [0]
    return accelerator, devices, strategy_out


def log_current_lr(
    module,
    key: str = "lr",
    sync_dist: bool = False,
    prog_bar: bool = False,
) -> None:
    """
    Logs the current learning rate taken from the module's active LR
    scheduler (falls back to ``module.learning_rate`` when unavailable).

    Args:
        module (pl.LightningModule): Lightning module with configured
            schedulers.
        key (str, optional): string under which the learning rate is logged.
            Defaults to "lr".
        sync_dist (bool, optional): whether to sync the logged value across
            processes. Defaults to False.
        prog_bar (bool, optional): whether to show the value in the progress
            bar. Defaults to False.
    """
    sch = module.lr_schedulers().state_dict()
    lr = module.learning_rate
    last_lr = sch["_last_lr"][0] if "_last_lr" in sch else lr
    module.log(key, last_lr, sync_dist=sync_dist, prog_bar=prog_bar)
