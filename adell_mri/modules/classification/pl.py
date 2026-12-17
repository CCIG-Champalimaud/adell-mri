"""
PyTorch Lightning modules and utilities for classification tasks.

This module contains PyTorch Lightning implementations of various classification models
and related utilities. It includes support for:

- Binary and multi-class classification
- Ordinal classification
- Multiple instance learning
- Ensemble models
- Vision Transformer (ViT) based classifiers
- Hybrid CNN-Transformer architectures
- Deconfounded classification
- Conformal prediction

The module provides implementations of metrics, loss functions, and training loops
optimized for medical image classification tasks.
"""

import gc
from abc import ABC
from typing import Callable

import lightning.pytorch as pl
import numpy as np
import torch
import torch.nn.functional as F
import torchmetrics
import torchmetrics.classification as tmc
from tqdm import tqdm

from adell_mri.modules.classification.classification import (
    VGG,
    AveragingEnsemble,
    CatNet,
    DeconfoundedNetGeneric,
    EncoderCatNet,
    EncoderOrdNet,
    FactorizedViTClassifier,
    GenericEnsemble,
    HybridClassifier,
    MultipleInstanceClassifier,
    OrdNet,
    SegCatNet,
    TransformableTransformer,
    UNetEncoder,
    ViTClassifier,
    ordinal_prediction_to_class,
)
from adell_mri.modules.conformal_prediction import AdaptivePredictionSets
from adell_mri.modules.layers.gaussian_process import GaussianProcessLayer
from adell_mri.modules.learning_rate import CosineAnnealingWithWarmupLR
from adell_mri.utils.optimizer_factory import OPTIMIZER_EPS_DEFAULT
from adell_mri.utils.pl_utils import log_current_lr
from adell_mri.utils.python_logging import get_logger
from adell_mri.utils.torch_utils import meta_tensors_to_tensors

logger = get_logger(__name__)


def get_ordinal_metric_dict(
    nc: int,
    metric_keys: list[str] = None,
    prefix: str = "",
) -> dict[str, torchmetrics.Metric]:
    """
    Constructs an ordinal metric dictionary.

    Args:
        nc (int): number of classes.
        metric_keys (list[str], optional): keys corresponding to metrics.
            Should be one of ["Pearson","Spearman","MSE","Kappa"]. Defaults to
            None (all keys).
        prefix (str, optional): which prefix should be added to the metric
            key on the output dict. Defaults to "".

    Returns:
        dict[str,torchmetrics.Metric]: dictionary containing the metrics
            specified in metric_keys.
    """
    metric_dict = torch.nn.ModuleDict({})
    md = {
        "Pearson": lambda: torchmetrics.PearsonCorrCoef(),
        "Spearman": lambda: torchmetrics.SpearmanCorrCoef(),
        "MSE": lambda: torchmetrics.MeanSquaredError(),
        "Kappa": lambda: torchmetrics.CohenKappa(
            task="multiclass", num_classes=nc, weights="quadratic"
        ),
    }
    if metric_keys is None:
        metric_keys = list(md.keys())
    for k in metric_keys:
        if k in md:
            metric_dict[prefix + k] = md[k]()
    return metric_dict


def get_metric_dict(
    nc: int,
    metric_keys: list[str] = None,
    prefix: str = "",
    average: str = "macro",
) -> dict[str, torchmetrics.Metric]:
    """
    Constructs a metric dictionary.

    Args:
        nc (int): number of classes.
        metric_keys (list[str], optional): keys corresponding to metrics.
            Should be one of ["Rec","Spe","Pr","F1","AUC"]. Defaults to
            None (all keys).
        prefix (str, optional): which prefix should be added to the metric
            key on the output dict. Defaults to "".
        average (str, optional): how to average values across classes. Defaults
            to "macro".

    Returns:
        dict[str,torchmetrics.Metric]: dictionary containing the metrics
            specified in metric_keys.
    """
    metric_dict = torch.nn.ModuleDict({})
    if nc == 2:
        md = {
            "Rec": lambda: tmc.BinaryRecall(),
            "Spe": lambda: tmc.BinarySpecificity(),
            "Pr": lambda: tmc.BinaryPrecision(),
            "F1": lambda: tmc.BinaryFBetaScore(1.0),
            "AUC": lambda: torchmetrics.AUROC("binary"),
            "CalErr": lambda: torchmetrics.CalibrationError(task="binary"),
        }
    else:
        md = {
            "Rec": lambda: torchmetrics.Recall(
                task="multiclass", num_classes=nc, average=average
            ),
            "Spe": lambda: torchmetrics.Specificity(
                task="multiclass", num_classes=nc, average=average
            ),
            "Pr": lambda: torchmetrics.Precision(
                task="multiclass", num_classes=nc, average=average
            ),
            "F1": lambda: torchmetrics.FBetaScore(
                task="multiclass", num_classes=nc, average=average
            ),
            "AUC": lambda: torchmetrics.AUROC(
                task="multiclass", num_classes=nc
            ),
            "CalErr": lambda: torchmetrics.CalibrationError(
                task="multiclass", num_classes=nc
            ),
        }
    if metric_keys is None:
        metric_keys = list(md.keys())
    for k in metric_keys:
        if k in md:
            metric_dict[prefix + k] = md[k]()
    return metric_dict


class ClassPLABC(pl.LightningModule, ABC):
    """
    Abstract classification class for LightningModules.
    """

    def __init__(self):
        super().__init__()

        self.raise_nan_loss = False
        self.calibrated = False
        self.gaussian_process = False
        self.net_type = "cat"
        self.optimizer_eps = OPTIMIZER_EPS_DEFAULT

    def train(self, mode: bool = True) -> "ClassPLABC":
        """
        Sets the module in training mode, keeping modules flagged with
        ``_adell_frozen_encoder`` in evaluation mode.

        A frozen encoder (``lr_encoder=0``) must not be switched back to
        training mode: stateful layers such as BatchNorm would keep
        updating their running statistics even though the encoder
        parameters receive no gradient updates.

        Args:
            mode (bool): whether the module should be set to train mode.

        Returns:
            ClassPLABC: self.
        """
        super().train(mode)
        if mode is True:
            for module in self.modules():
                if getattr(module, "_adell_frozen_encoder", False):
                    module.eval()
        return self

    def calculate_loss(
        self,
        prediction,
        y,
        additional_params: dict | None = None,
        with_loss_params: bool = False,
    ):
        """
        Calculates loss between prediction and ground truth.

        Args:
            prediction (torch.Tensor): Model predictions
            y (torch.Tensor): Ground truth labels
            additional_params (dict, optional): Additional parameters for the
                loss function. Defaults to None.
            with_loss_params (bool, optional): Whether to use ``self.loss_params``.
                Defaults to False.

        Returns:
            torch.Tensor: Mean loss value
        """
        y = y.to(device=prediction.device)
        if self.n_classes > 2:
            if len(y.shape) > 1:
                y = y.squeeze(1)
            y = y.to(torch.int64)
        else:
            y = y.float()
        params = {}
        if additional_params is not None:
            params.update(additional_params)
        if with_loss_params is True:
            d = y.device
            params.update(
                {k: self.loss_params[k].to(d) for k in self.loss_params}
            )
        loss = self.loss_fn(prediction, y, **params)
        if isinstance(loss, tuple):
            loss = [loss_element.mean() for loss_element in loss]
            loss = tuple(loss)
        else:
            loss = loss.mean()
        return loss

    def on_batch_start(self, batch):
        """
        Moves label to same device as image.
        """
        dev = batch[self.image_key].device
        batch[self.label_key] = batch[self.label_key].to(dev)
        return batch

    def on_train_batch_start(self, batch, batch_idx):
        return self.on_batch_start(batch)

    def on_validation_batch_start(self, batch, batch_idx):
        return self.on_batch_start(batch)

    def on_test_batch_start(self, batch, batch_idx):
        return self.on_batch_start(batch)

    def on_before_batch_transfer(self, batch, dataloader_idx):
        """
        Converts any MetaTensors to regular tensors before batch transfer.

        Args:
            batch: Input batch
            dataloader_idx: Index of dataloader

        Returns:
            dict: Batch with MetaTensors converted to regular tensors
        """
        batch = self.on_batch_start(batch)
        return meta_tensors_to_tensors(batch)

    def training_step(self, batch, batch_idx):
        """
        Performs a single training step.

        Args:
            batch: Input batch containing images and labels
            batch_idx: Index of current batch

        Returns:
            torch.Tensor: Training loss
        """
        x, y = batch[self.image_key], batch[self.label_key]
        if hasattr(self, "training_batch_preproc"):
            if self.training_batch_preproc is not None:
                x, y = self.training_batch_preproc(x, y)
        prediction = self.forward(x)
        prediction = torch.squeeze(prediction, 1)

        loss = self.calculate_loss(prediction, y, with_loss_params=True)

        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        """
        Performs a single validation step.

        Args:
            batch: Input batch containing images and labels
            batch_idx: Index of current batch

        Returns:
            torch.Tensor: Validation loss
        """
        x, y = batch[self.image_key], batch[self.label_key]
        prediction = self.forward(x)
        prediction = torch.squeeze(prediction, 1)

        loss = self.calculate_loss(prediction, y, with_loss_params=True)
        self.log(
            "val_loss",
            loss,
            on_epoch=True,
            on_step=False,
            prog_bar=True,
            batch_size=x.shape[0],
            sync_dist=True,
        )
        self.update_metrics(prediction, y, self.val_metrics)
        return loss

    def test_step(self, batch, batch_idx):
        """
        Performs a single test step.

        Args:
            batch: Input batch containing images and labels
            batch_idx: Index of current batch

        Returns:
            tuple: Test loss and predictions
        """
        x, y = batch[self.image_key], batch[self.label_key]
        prediction = self.forward(x)
        prediction = torch.squeeze(prediction, 1)

        loss = self.calculate_loss(prediction, y)
        self.log(
            "test_loss",
            loss,
            on_epoch=True,
            on_step=False,
            prog_bar=True,
            batch_size=x.shape[0],
            sync_dist=True,
        )
        self.update_metrics(prediction, y, self.test_metrics, log=False)
        return loss, prediction

    def on_train_start(self):
        """
        Called when training begins. Logs hyperparameters.
        """
        logger.info("Training with the following hyperparameters:")
        parameter_dict = {}
        for k, v in self.hparams.items():
            logger.info("%s: %s", k, v)
            if isinstance(v, (list, tuple, torch.Tensor, np.ndarray)):
                if len(v) > 1:
                    for i in range(len(v)):
                        parameter_dict[f"{k}_{i}"] = v[i]
                else:
                    if len(v) > 0:
                        parameter_dict[k] = v[0]
            elif isinstance(v, dict):
                for kk, vv in v.items():
                    parameter_dict[f"{k}_{kk}"] = float(vv)
            elif isinstance(v, (int, float, bool)):
                parameter_dict[k] = v
        parameter_dict = {
            k: float(parameter_dict[k])
            for k in parameter_dict
            if isinstance(parameter_dict[k], (int, float, bool))
        }
        self.log_dict(parameter_dict, sync_dist=True)

    def on_train_epoch_end(self):
        """
        Called at end of training epoch. Updates learning rate.
        """
        log_current_lr(self, sync_dist=True, prog_bar=True)
        gc.collect()

    def classification_probabilities(
        self, logits: torch.Tensor
    ) -> torch.Tensor:
        """
        Converts classification logits to probabilities.

        Args:
            logits (torch.Tensor): Classification logits produced by the GP
                classification head.

        Returns:
            torch.Tensor: Binary, multiclass, or ordinal probabilities.
        """
        if self.net_type == "ord":
            n_dims = [1 for _ in range(len(logits.shape))]
            n_dims[-1] = self.n_classes - 1
            logits = logits.repeat(*n_dims)
            logits = logits + (
                self.network.ordinal_bias * self.network.ordinal_bias_scale
            )
            return torch.sigmoid(logits)
        if self.n_classes == 2:
            return torch.sigmoid(logits)
        return torch.softmax(logits, dim=1)

    def calculate_pred_for_ordinal(self, proba: torch.Tensor) -> torch.Tensor:
        """
        Calculates a soft prediction for ordinal predictions while leaving
        multiclass/binary identical. The soft prediction is given as the number
        of classes where ``proba > 0.5`` with the addition of the following
        probability.

        Args:
            proba (torch.Tensor): probability tensor (calculated using
                ``self.classification_probabilities``).

        Returns:
            torch.Tensor: soft prediction for ordinal predictions, ``proba``
                otherwise.
        """
        if self.net_type == "ord":
            num_crossed = torch.cumsum(proba > 0.5, -1)[..., -1]
            next_index = num_crossed.to(proba.device)
            next_index = next_index.long().clamp(max=proba.shape[-1] - 1)
            next_proba = torch.gather(
                proba, -1, next_index.unsqueeze(-1)
            ).squeeze(-1)
            return num_crossed.to(proba.dtype) + next_proba
        return proba

    def on_train_end(self):
        """
        Called when training ends. Updates Gaussian process if enabled.
        """
        if hasattr(self, "gaussian_process") and self.gaussian_process:
            self.eval()
            self.gaussian_process_head.reset_inv_cov()
            with (
                torch.no_grad(),
                tqdm(
                    self.training_dataloader_call(False), mininterval=2.5
                ) as pbar,
            ):
                pbar.set_description("Fitting GP covariance")
                for batch_idx, batch in enumerate(pbar):
                    batch = self.transfer_batch_to_device(batch, self.device, 0)
                    x = batch[self.image_key]
                    features = self.network.forward_features(x)
                    logits, phi = self.gaussian_process_head.forward_with_phi(
                        features
                    )
                    probabilities = self.classification_probabilities(logits)
                    self.gaussian_process_head.update_inv_cov_from_phi(
                        phi, probabilities
                    )
            self.gaussian_process_head.get_cov()

    def calibrate(self, dataloader):
        """
        Calibrates model predictions using adaptive prediction sets.

        Args:
            dataloader: DataLoader containing calibration data
        """
        self.calibration = AdaptivePredictionSets(0.2)
        with tqdm(dataloader) as pbar:
            pbar.set_description("Calibrating adaptive prediction sets")
            for batch in pbar:
                x, y = batch[self.image_key], batch[self.label_key]
                prediction = self.forward(x)
                if self.n_classes == 2:
                    prediction = F.sigmoid(prediction)
                else:
                    prediction = F.softmax(prediction, -1)
                self.calibration.update(y, prediction)
            self.calibration.calculate()
        self.calibrated = True

    def on_test_epoch_end(self):
        """
        Called at end of test epoch. Logs test metrics.
        """
        self.log_metrics_end_epoch(self.test_metrics)

    def predict_step(self, batch, batch_idx, dataloader_idx=0, *args, **kwargs):
        """
        Performs prediction on a batch.

        Args:
            batch: Input batch containing images.
            batch_idx: Index of current batch.
            dataloader_idx: Index of current dataloader.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            torch.Tensor: Model predictions
        """
        return_features = kwargs.get("return_features", False)
        if self.gaussian_process and return_features is False:
            return self.predict_step_gp(batch, batch_idx, *args, **kwargs)

        x = batch[self.image_key]
        prediction = self.forward(x, *args, **kwargs)
        if return_features:
            return {"features": prediction}
        return {"prediction": prediction}

    def predict_step_gp(self, batch, batch_idx, n_samples=100, *args, **kwargs):
        """
        Performs prediction with GP uncertainty estimation.
        Dedicated method for models with fitted Gaussian process layers.

        Args:
            batch: Input batch containing images
            batch_idx: Index of current batch
            n_samples (int): Number of GP samples for uncertainty estimation
                (default: 100)

        Returns:
            dict: Dictionary containing predictions and uncertainty estimates:
                - predictions: Original model predictions
                - gp_mean: GP posterior mean
                - gp_samples: Monte Carlo samples from GP posterior
                - predictive_mean: Mean of GP samples
                - predictive_std: Standard deviation of GP samples
                - epistemic_uncertainty: Model uncertainty from GP covariance
                - predictive_std_pred: Per-sample std across GP samples of each
                    individual probability (one value per class for
                    multiclass/binary and one value per ordinal threshold for
                    ordinal predictions).
                - epistemic_uncertainty_pred: Per-sample epistemic std of each
                    individual probability (same shape as predictive_std_pred).
                - ordinal_class_std: Std across GP samples of the ordinal soft
                    class prediction. Single scalar per sample (only set for
                    ordinal models, None otherwise).
                - ordinal_class_epistemic_uncertainty: Epistemic std of the
                    ordinal soft class prediction. Single scalar per sample
                    (only set for ordinal models, None otherwise).

        Raises:
            RuntimeError: If GP is not enabled or not fitted
        """
        if not (hasattr(self, "gaussian_process") and self.gaussian_process):
            raise RuntimeError("Gaussian process is not enabled for this model")

        if not (
            hasattr(self.network, "gaussian_process_head")
            and hasattr(self.network.gaussian_process_head, "cov")
        ):
            print(hasattr(self.network, "gaussian_process_head"))
            print(hasattr(self.network.gaussian_process_head, "cov"))
            raise RuntimeError(
                "Gaussian process is not fitted. Call on_fit_end() first."
            )

        x = batch[self.image_key]
        prediction = self.forward(x, *args, **kwargs)

        features = (
            self.network.forward_features(x)
            if hasattr(self.network, "forward_features")
            else x
        )

        gp_mean, gp_cov = self.gaussian_process_head.get_parameters(features)
        gp_samples = self.gaussian_process_head.rsample(features, n_samples)

        predictive_mean = gp_samples.mean(dim=0)
        # predictive_std is also the total uncertainty
        predictive_std = gp_samples.std(dim=0)

        epistemic_uncertainty = torch.diagonal(gp_cov, dim1=-2, dim2=-1)

        prob_samples = self.classification_probabilities(gp_samples)
        # per-sample std of each individual (class/threshold) probability
        predictive_std_pred = prob_samples.std(dim=0)

        gp_mean_samples_dist = torch.distributions.MultivariateNormal(
            gp_mean, gp_cov
        )
        gp_mean_samples = gp_mean_samples_dist.rsample([n_samples])
        gp_mean_proba = self.classification_probabilities(gp_mean_samples)
        # per-sample epistemic std of each individual probability
        epistemic_uncertainty_pred = gp_mean_proba.std(dim=0)

        # only included for ordinal models
        ordinal_class_std = None
        ordinal_class_epistemic_uncertainty = None
        if self.net_type == "ord":
            ordinal_class_std = self.calculate_pred_for_ordinal(
                prob_samples
            ).std(dim=0)
            ordinal_class_epistemic_uncertainty = (
                self.calculate_pred_for_ordinal(gp_mean_proba).std(dim=0)
            )

        return {
            "prediction": prediction,
            "gp_mean": gp_mean,
            "gp_samples": gp_samples,
            "predictive_mean": predictive_mean,
            "predictive_std": predictive_std,
            "epistemic_uncertainty": epistemic_uncertainty,
            "predictive_std_pred": predictive_std_pred,
            "epistemic_uncertainty_pred": epistemic_uncertainty_pred,
            "ordinal_class_std": ordinal_class_std,
            "ordinal_class_epistemic_uncertainty": (
                ordinal_class_epistemic_uncertainty
            ),
        }

    def predict_calibrated_step(self, batch, batch_idx, *args, **kwargs):
        """
        Performs prediction on a batch using the calibrated model. Model must
        be calibrated.

        Args:
            batch: Input batch containing images
            batch_idx: Index of current batch
            *args: Additional positional arguments
            **kwargs: Additional keyword arguments

        Returns:
            torch.Tensor: Model predictions
        """
        prediction = self.predict_step(batch)
        if self.calibrated is True:
            prediction = self.calibration(prediction)
        else:
            raise RuntimeError(
                "Model needs to be calibrated before calibrated prediction"
            )
        return prediction

    def train_dataloader(self) -> torch.utils.data.DataLoader:
        return self.training_dataloader_call()

    def configure_optimizers(self) -> dict:
        """
        Configures the optimizer for the model. If weight decay is a list,
        decouples body and head weight decay.

        Returns:
            dict: A dictionary containing the optimizer, learning rate scheduler,
                and the name of the metric to monitor for early stopping.
        """
        gaussian_process_param_ids = set()
        for _, module in self.named_modules():
            if isinstance(module, GaussianProcessLayer):
                for _, p in module.named_parameters(recurse=True):
                    if p.requires_grad:
                        gaussian_process_param_ids.add(id(p))

        lr_encoder = getattr(self, "lr_encoder", None)
        encoder_params = []
        encoder_param_ids = set()
        if lr_encoder is not None:
            for n, p in self.named_parameters():
                if lr_encoder == 0.0:
                    continue
                if p.requires_grad and (
                    "encoder" in n or "feature_extraction" in n
                ):
                    encoder_params.append(p)
                    encoder_param_ids.add(id(p))

        no_decay_params = []
        reduced_decay_params = []
        normal_decay_params = []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if id(p) in encoder_param_ids:
                continue
            if id(p) in gaussian_process_param_ids:
                no_decay_params.append(p)
            elif "ordinal_bias" in n:
                reduced_decay_params.append(p)
            else:
                normal_decay_params.append(p)

        if isinstance(self.weight_decay, (list, tuple)):
            # decouples body and head weight decay (but still respects no_decay)
            wd_body, wd_head = self.weight_decay
            head_decay = []
            body_decay = []
            for n, p in self.named_parameters():
                if not p.requires_grad:
                    continue
                if id(p) in encoder_param_ids:
                    continue
                if p in no_decay_params or p in reduced_decay_params:
                    continue
                if "classification" in n:
                    head_decay.append(p)
                else:
                    body_decay.append(p)
            parameters = [
                {"params": no_decay_params, "weight_decay": 0},
                {
                    "params": reduced_decay_params,
                    "weight_decay": wd_body / 100,
                },
                {"params": head_decay, "weight_decay": wd_head},
                {"params": body_decay, "weight_decay": wd_body},
            ]
            base_wd = wd_body / 100
        else:
            wd = float(self.weight_decay)
            parameters = [
                {"params": no_decay_params, "weight_decay": 0},
                {"params": reduced_decay_params, "weight_decay": wd / 100},
                {"params": normal_decay_params, "weight_decay": wd},
            ]
            base_wd = wd / 100

        if len(encoder_params) > 0:
            parameters = [
                {"params": encoder_params, "lr": lr_encoder},
                *parameters,
            ]

        optimizer = torch.optim.AdamW(
            parameters,
            lr=self.learning_rate,
            weight_decay=base_wd,
            eps=self.optimizer_eps,
        )
        lr_schedulers = CosineAnnealingWithWarmupLR(
            optimizer,
            T_max=self.n_epochs,
            start_decay=self.start_decay,
            n_warmup_steps=self.warmup_steps,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": lr_schedulers,
            "monitor": "val_loss",
        }

    def setup_metrics(self):
        """
        Sets up the metrics for the model.
        """
        self.train_metrics = get_metric_dict(self.n_classes, [], prefix="")
        self.val_metrics = get_metric_dict(self.n_classes, None, prefix="V_")
        self.test_metrics = get_metric_dict(
            self.n_classes, None, prefix="T_", average="none"
        )

    def update_metrics(self, prediction, y, metrics, log=True):
        """
        Updates the metrics for the model based on the prediction and ground
        truth labels.

        Args:
            prediction (torch.Tensor): The model's prediction output.
            y (torch.Tensor): The ground truth labels.
            metrics (dict): A dictionary of metric functions to be updated.
            log (bool, optional): Whether to log the metrics. Defaults to True.

        Returns:
            None
        """
        if self.n_classes > 2:
            prediction = torch.softmax(prediction, 1)
        else:
            prediction = torch.sigmoid(prediction)
        if len(y.shape) > 1:
            y.squeeze(1)
        for k in metrics:
            metrics[k](prediction, y)
            if log is True:
                self.log(
                    k,
                    metrics[k],
                    on_epoch=True,
                    on_step=False,
                    prog_bar=True,
                    sync_dist=True,
                )

    def log_metrics_end_epoch(self, metrics):
        """
        Logs the metrics at the end of each epoch.

        Args:
            metrics (dict): A dictionary of metric functions to be logged.

        Returns:
            None
        """
        for k in metrics:
            metric = metrics[k].compute()
            if len(metric.shape) == 0:
                metric = metric.reshape(1)
            if len(metric) > 1:
                for i in range(len(metric)):
                    self.log(
                        f"{k}_{i}",
                        metric[i],
                        on_epoch=True,
                        on_step=False,
                        prog_bar=True,
                        sync_dist=True,
                    )
            else:
                self.log(
                    k,
                    metric,
                    on_epoch=True,
                    on_step=False,
                    prog_bar=True,
                    sync_dist=True,
                )


class ClassNetPL(ClassPLABC):
    """
    Classification network implementation for Pytorch Lightning. Can be
    parametrised as a categorical or ordinal network, depending on the
    specification in net_type.
    """

    def __init__(
        self,
        net_type: str = "cat",
        image_key: str = "image",
        label_key: str = "label",
        learning_rate: float = 0.001,
        batch_size: int = 4,
        weight_decay: float = 0.0,
        training_dataloader_call: Callable = None,
        loss_fn: Callable = F.binary_cross_entropy,
        loss_params: dict = {},
        n_epochs: int = 100,
        warmup_steps: int = 0,
        start_decay: int = None,
        training_batch_preproc: Callable = None,
        optimizer_eps: float = OPTIMIZER_EPS_DEFAULT,
        lr_encoder: float = None,
        *args,
        **kwargs,
    ) -> torch.nn.Module:
        """
        Args:
            image_key (str): key corresponding to the key from the train
                dataloader.
            label_key (str): key corresponding to the label key from the train
                dataloader.
            learning_rate (float, optional): learning rate. Defaults to 0.001.
                batch_size (int, optional): batch size. Defaults to 4.
            weight_decay (float, optional): weight decay for optimizer. Defaults
                to 0.005.
            training_dataloader_call (Callable, optional): call for the
                training dataloader. Defaults to None.
            loss_fn (Callable, optional): loss function. Defaults to
                F.binary_cross_entropy
            loss_params (dict, optional): classification loss parameters.
                Defaults to {}.
            n_epochs (int, optional): number of epochs. Defaults to 100.
            warmup_steps (int, optional): number of warmup steps. Defaults
                to 0.
            start_decay (int, optional): number of steps after which decay
                begins. Defaults to None (decay starts after warmup).
            training_batch_preproc (Callable): function to be applied to the
                entire batch before feeding it to the model during training.
                Can contain transformations such as mixup, which require access
                to the entire training batch.
            optimizer_eps (float, optional): epsilon term used by the optimizer
                for numerical stability. Defaults to the AdamW default (1e-8).
            args: arguments for classification network class.
            kwargs: keyword arguments for classification network class.

        Returns:
            pl.LightningModule: a classification network module.
        """

        super().__init__()

        self.net_type = net_type[:3]
        self.image_key = image_key
        self.label_key = label_key
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.training_dataloader_call = training_dataloader_call
        self.loss_fn = loss_fn
        self.loss_params = loss_params
        self.n_epochs = n_epochs
        self.warmup_steps = warmup_steps
        self.start_decay = start_decay
        self.training_batch_preproc = training_batch_preproc
        self.optimizer_eps = optimizer_eps
        self.lr_encoder = lr_encoder
        self.args = args
        self.kwargs = kwargs

        self.save_hyperparameters(
            ignore=[
                "training_dataloader_call",
                "training_batch_preproc",
                "loss_fn",
                "encoder",
            ]
        )
        self.setup_network()
        self.setup_metrics()

        if hasattr(self.network, "forward_features"):
            self.forward_features = self.network.forward_features

    def setup_network(self):
        if self.net_type == "cat":
            self.network = CatNet(*self.args, **self.kwargs)
        elif self.net_type == "vgg":
            self.network = VGG(*self.args, **self.kwargs)
        else:
            raise Exception(
                "net_type '{}' not valid, has to be one of \
                ['cat', 'vgg']".format(
                    self.net_type
                )
            )
        self.forward = self.network.forward
        self.n_classes = self.network.n_classes
        if (
            hasattr(self.network, "gaussian_process")
            and self.network.gaussian_process
        ):
            self.gaussian_process = True

    @property
    def gaussian_process_head(self):
        if self.gaussian_process:
            return self.network.gaussian_process_head
        else:
            raise ValueError(
                "Model was not initialised with Gaussian process head"
            )

    def update_metrics(self, prediction, y, metrics, log=True):
        """
        Update the metrics for the given batch.

        Args:
            prediction (torch.Tensor): The predicted values.
            y (torch.Tensor): The true labels.
            metrics (dict): A dictionary of metrics to update.
            log (bool, optional): Whether to log the metrics. Defaults to True.
        """
        if self.n_classes > 2:
            prediction = torch.softmax(prediction, 1)
        else:
            prediction = torch.sigmoid(prediction)
        if len(y.shape) > 1:
            y = y.squeeze(1)
        for k in metrics:
            metrics[k](prediction, y)
            if log is True:
                self.log(
                    k,
                    metrics[k],
                    on_epoch=True,
                    on_step=False,
                    prog_bar=True,
                    sync_dist=True,
                )


class OrdNetPL(ClassPLABC):
    """
    Ordinal classification network implementation for Pytorch Lightning.
    """

    def __init__(
        self,
        image_key: str = "image",
        label_key: str = "label",
        learning_rate: float = 0.001,
        batch_size: int = 4,
        weight_decay: float = 0.0,
        training_dataloader_call: Callable = None,
        loss_fn: Callable = F.binary_cross_entropy,
        loss_params: dict = {},
        n_epochs: int = 100,
        warmup_steps: int = 0,
        start_decay: int = None,
        training_batch_preproc: Callable = None,
        optimizer_eps: float = OPTIMIZER_EPS_DEFAULT,
        lr_encoder: float = None,
        *args,
        **kwargs,
    ) -> torch.nn.Module:
        """
        Args:
            image_key (str): key corresponding to the key from the train
                dataloader.
            label_key (str): key corresponding to the label key from the train
                dataloader.
            learning_rate (float, optional): learning rate. Defaults to 0.001.
                batch_size (int, optional): batch size. Defaults to 4.
            weight_decay (float, optional): weight decay for optimizer. Defaults
                to 0.005.
            training_dataloader_call (Callable, optional): call for the
                training dataloader. Defaults to None.
            loss_fn (Callable, optional): loss function. Defaults to
                F.binary_cross_entropy
            loss_params (dict, optional): classification loss parameters.
                Defaults to {}.
            n_epochs (int, optional): number of epochs. Defaults to 100.
            warmup_steps (int, optional): number of warmup steps. Defaults
                to 0.
            start_decay (int, optional): number of steps after which decay
                begins. Defaults to None (decay starts after warmup).
            training_batch_preproc (Callable): function to be applied to the
                entire batch before feeding it to the model during training.
                Can contain transformations such as mixup, which require access
                to the entire training batch.
            optimizer_eps (float, optional): epsilon term used by the optimizer
                for numerical stability. Defaults to the AdamW default (1e-8).
            args: arguments for classification network class.
            kwargs: keyword arguments for classification network class.

        Returns:
            pl.LightningModule: a classification network module.
        """

        super().__init__()

        self.net_type = "ord"
        self.image_key = image_key
        self.label_key = label_key
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.training_dataloader_call = training_dataloader_call
        self.loss_fn = loss_fn
        self.loss_params = loss_params
        self.n_epochs = n_epochs
        self.warmup_steps = warmup_steps
        self.start_decay = start_decay
        self.training_batch_preproc = training_batch_preproc
        self.optimizer_eps = optimizer_eps
        self.lr_encoder = lr_encoder
        self.args = args
        self.kwargs = kwargs

        self.save_hyperparameters(
            ignore=[
                "training_dataloader_call",
                "training_batch_preproc",
                "loss_fn",
                "encoder",
            ]
        )
        self.setup_network()
        self.setup_metrics()

        if hasattr(self.network, "forward_features"):
            self.forward_features = self.network.forward_features

    def setup_network(self):
        self.network = OrdNet(*self.args, **self.kwargs)
        self.forward = self.network.forward
        self.n_classes = self.network.n_classes
        if (
            hasattr(self.network, "gaussian_process")
            and self.network.gaussian_process
        ):
            self.gaussian_process = True
            self.gaussian_process_head = self.network.gaussian_process_head

    def setup_metrics(self):
        self.train_metrics = get_ordinal_metric_dict(self.n_classes, prefix="")
        self.val_metrics = get_ordinal_metric_dict(self.n_classes, prefix="V_")
        self.test_metrics = get_ordinal_metric_dict(self.n_classes, prefix="T_")

    def update_metrics(self, prediction, y, metrics, log=True):
        """
        Update the metrics for the given batch.

        Args:
            prediction (torch.Tensor): The predicted values.
            y (torch.Tensor): The true labels.
            metrics (dict): A dictionary of metrics to update.
            log (bool, optional): Whether to log the metrics. Defaults to True.
        """
        prediction = torch.sigmoid(prediction)
        prediction = ordinal_prediction_to_class(prediction).float()
        y = y.float()
        if len(y.shape) > 1:
            y = y.squeeze(1)
        for k in metrics:
            metrics[k](prediction, y)
            if log is True:
                self.log(
                    k,
                    metrics[k],
                    on_epoch=True,
                    on_step=False,
                    prog_bar=True,
                    sync_dist=True,
                )

    def training_step(self, batch, batch_idx):
        """
        Performs a single training step.

        Args:
            batch: Input batch containing images and labels
            batch_idx: Index of current batch

        Returns:
            torch.Tensor: Training loss
        """
        x, y = batch[self.image_key], batch[self.label_key]
        if hasattr(self, "training_batch_preproc"):
            if self.training_batch_preproc is not None:
                x, y = self.training_batch_preproc(x, y)
        prediction, pre_bias = self.forward(x, return_pre_bias=True)
        prediction = torch.squeeze(prediction, 1)

        loss, roc_loss = self.calculate_loss(
            prediction,
            y,
            additional_params={"pre_bias": pre_bias},
            with_loss_params=True,
        )

        self.log("train_loss", loss.detach(), prog_bar=True)
        self.log("train_roc_loss", roc_loss.detach(), prog_bar=True)
        return loss + roc_loss

    def validation_step(self, batch, batch_idx):
        """
        Performs a single validation step.

        Args:
            batch: Input batch containing images and labels
            batch_idx: Index of current batch

        Returns:
            torch.Tensor: Validation loss
        """
        x, y = batch[self.image_key], batch[self.label_key]
        prediction, pre_bias = self.forward(x, return_pre_bias=True)
        prediction = torch.squeeze(prediction, 1)

        loss, roc_loss = self.calculate_loss(
            prediction,
            y,
            additional_params={"pre_bias": pre_bias},
            with_loss_params=True,
        )
        self.log(
            "val_loss",
            loss,
            on_epoch=True,
            on_step=False,
            prog_bar=True,
            batch_size=x.shape[0],
            sync_dist=True,
        )
        self.log(
            "val_roc_loss",
            roc_loss,
            on_epoch=True,
            on_step=False,
            prog_bar=True,
            batch_size=x.shape[0],
            sync_dist=True,
        )
        self.update_metrics(prediction, y, self.val_metrics)
        return loss + roc_loss

    def test_step(self, batch, batch_idx):
        """
        Performs a single test step.

        Args:
            batch: Input batch containing images and labels
            batch_idx: Index of current batch

        Returns:
            tuple: Test loss and predictions
        """
        x, y = batch[self.image_key], batch[self.label_key]
        prediction, pre_bias = self.forward(x, return_pre_bias=True)
        prediction = torch.squeeze(prediction, 1)

        loss, roc_loss = self.calculate_loss(
            prediction,
            y,
            additional_params={"pre_bias": pre_bias},
            with_loss_params=True,
        )
        self.log(
            "test_loss",
            loss,
            on_epoch=True,
            on_step=False,
            prog_bar=True,
            batch_size=x.shape[0],
            sync_dist=True,
        )
        self.log(
            "test_roc_loss",
            roc_loss,
            on_epoch=True,
            on_step=False,
            prog_bar=True,
            batch_size=x.shape[0],
            sync_dist=True,
        )
        self.update_metrics(prediction, y, self.test_metrics, log=False)
        return loss + roc_loss, prediction


class CatNetEncoderPL(ClassNetPL):
    """
    Categorical classification network that uses a pretrained encoder as
    feature extractor.
    """

    def setup_network(self):
        """Builds the encoder-based categorical network."""
        self.network = EncoderCatNet(*self.args, **self.kwargs)
        self.forward = self.network.forward
        self.n_classes = self.network.n_classes
        if (
            hasattr(self.network, "gaussian_process")
            and self.network.gaussian_process
        ):
            self.gaussian_process = True


class OrdNetEncoderPL(OrdNetPL):
    """
    Ordinal classification network that uses a pretrained encoder as
    feature extractor.
    """

    def setup_network(self):
        """Builds the encoder-based ordinal network."""
        self.network = EncoderOrdNet(*self.args, **self.kwargs)
        self.forward = self.network.forward
        self.n_classes = self.network.n_classes
        if (
            hasattr(self.network, "gaussian_process")
            and self.network.gaussian_process
        ):
            self.gaussian_process = True
            self.gaussian_process_head = self.network.gaussian_process_head


class SegCatNetPL(SegCatNet, pl.LightningModule):
    """
    PL module for SegCatNet.
    """

    def __init__(
        self,
        image_key: str = "image",
        label_key: str = "label",
        skip_conditioning_key: str = None,
        feature_conditioning_key: str = None,
        learning_rate: float = 0.001,
        batch_size: int = 4,
        weight_decay: float = 0.0,
        training_dataloader_call: Callable = None,
        loss_fn: Callable = F.binary_cross_entropy_with_logits,
        loss_params: dict = {},
        n_epochs: int = 100,
        *args,
        **kwargs,
    ):
        """
        Args:
            image_key (str): key corresponding to the key from the train
                dataloader.
            label_key (str): key corresponding to the label key from the train
                dataloader.
            skip_conditioning_key (str, optional): key for the skip
                conditioning element of the batch.
            feature_conditioning_key (str, optional): key for the feature
                conditioning elements in the batch.
            learning_rate (float, optional): learning rate. Defaults to 0.001.
                batch_size (int, optional): batch size. Defaults to 4.
            weight_decay (float, optional): weight decay for optimizer. Defaults
                to 0.005.
            training_dataloader_call (Callable, optional): call for the
                training dataloader. Defaults to None.
            loss_fn (Callable, optional): loss function. Defaults to
                F.binary_cross_entropy
            loss_params (dict, optional): classification loss parameters.
                Defaults to {}.
            n_epochs (int, optional): number of epochs. Defaults to 100.
            args: arguments for classification network class.
            kwargs: keyword arguments for classification network class.

        Returns:
            pl.LightningModule: a classification network module.
        """

        super().__init__(*args, **kwargs)

        self.image_key = image_key
        self.label_key = label_key
        self.skip_conditioning_key = skip_conditioning_key
        self.feature_conditioning_key = feature_conditioning_key
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.trainig_dataloader_call = training_dataloader_call
        self.loss_fn = loss_fn
        self.loss_params = loss_params
        self.n_epochs = n_epochs

        self.setup_metrics()

    def calculate_loss(self, prediction, y):
        y = y.type(torch.float32)
        if len(y.shape) > 1:
            y = y.squeeze(1)
        prediction = prediction.type(torch.float32)
        if len(prediction.shape) > 1:
            prediction = prediction.squeeze(1)
        if "weight" in self.loss_params:
            weights = torch.ones_like(y)
            if len(self.loss_params["weight"]) == 1:
                weights[y == 1] = self.loss_params["weight"]
            else:
                weights = self.loss_params["weight"][y]
            loss_params = {"weight": weights}
        else:
            loss_params = {}
        loss = self.loss_fn(prediction, y, **loss_params)
        return loss.mean()

    def update_metrics(self, metrics, pred, y, **kwargs):
        y = y.long()
        if self.n_classes == 2:
            pred = torch.sigmoid(pred)
        else:
            pred = F.softmax(pred, -1)
        for k in metrics:
            metrics[k](pred, y)
            self.log(k, metrics[k], **kwargs)

    def loss_wrapper(self, x, y, x_cond, x_fc):
        try:
            y = torch.round(y)
        except Exception:
            y = torch.round(y.float())
        prediction = self.forward(
            x, X_skip_layer=x_cond, X_feature_conditioning=x_fc
        )
        prediction = torch.squeeze(prediction, 1)
        if len(y.shape) > 1:
            y = torch.squeeze(y, 1)
        batch_size = int(prediction.shape[0])
        if batch_size == 1:
            y = torch.unsqueeze(y, 0)

        loss = self.calculate_loss(prediction, y)
        return prediction, loss

    def training_step(self, batch, batch_idx):
        x, y = batch[self.image_key], batch[self.label_key]
        if self.skip_conditioning_key is not None:
            x_cond = batch[self.skip_conditioning_key]
        else:
            x_cond = None
        if self.feature_conditioning_key is not None:
            x_fc = batch[self.feature_conditioning_key]
        else:
            x_fc = None

        pred_final, loss = self.loss_wrapper(x, y, x_cond, x_fc)

        self.log("train_loss", loss.detach())
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch[self.image_key], batch[self.label_key]
        if self.skip_conditioning_key is not None:
            x_cond = batch[self.skip_conditioning_key]
        else:
            x_cond = None
        if self.feature_conditioning_key is not None:
            x_fc = batch[self.feature_conditioning_key]
        else:
            x_fc = None

        pred_final, loss = self.loss_wrapper(x, y, x_cond, x_fc)

        try:
            y = torch.round(y).int()
        except Exception:
            pass
        self.update_metrics(
            self.val_metrics, pred_final, y, on_epoch=True, prog_bar=True
        )
        return loss

    def test_step(self, batch, batch_idx):
        x, y = batch[self.image_key], batch[self.label_key]
        if self.skip_conditioning_key is not None:
            x_cond = batch[self.skip_conditioning_key]
        else:
            x_cond = None
        if self.feature_conditioning_key is not None:
            x_fc = batch[self.feature_conditioning_key]
        else:
            x_fc = None

        pred_final, loss = self.loss_wrapper(x, y, x_cond, x_fc)

        try:
            y = torch.round(y).int()
        except Exception:
            pass
        self.update_metrics(
            self.test_metrics,
            pred_final,
            y,
            on_epoch=True,
            on_step=False,
            prog_bar=True,
        )
        return loss

    def setup_metrics(self):
        if self.n_classes == 2:
            C_1, C_2, A, M, ign_idx = 2, None, None, "micro", None
        else:
            c = self.n_classes
            C_1, C_2, A, M, ign_idx = [c, c, "samplewise", "macro", None]
        self.train_metrics = torch.nn.ModuleDict({})
        self.val_metrics = torch.nn.ModuleDict({})
        self.test_metrics = torch.nn.ModuleDict({})
        md = {
            "Pr": torchmetrics.Precision,
            "F1": torchmetrics.FBetaScore,
            "Re": torchmetrics.Recall,
            "AUC": torchmetrics.AUROC,
        }
        for k in md:
            if k == "IoU":
                m, C = "macro", C_1
            else:
                m, C = M, C_2

            if k in ["F1"]:
                self.train_metrics[k] = md[k](
                    num_classes=C,
                    mdmc_average=A,
                    average=m,
                    ignore_index=ign_idx,
                ).to(self.device)
                self.val_metrics["V_" + k] = md[k](
                    num_classes=C,
                    mdmc_average=A,
                    average=m,
                    ignore_index=ign_idx,
                ).to(self.device)
            self.test_metrics["T_" + k] = md[k](
                num_classes=C,
                mdmc_average=A,
                average=m,
                ignore_index=ign_idx,
            ).to(self.device)

    def predict_step(self, batch, batch_idx, dataloader_idx=0, *args, **kwargs):
        x = batch[self.image_key]
        x_cond = (
            batch[self.skip_conditioning_key]
            if self.skip_conditioning_key is not None
            else None
        )
        x_fc = (
            batch[self.feature_conditioning_key]
            if self.feature_conditioning_key is not None
            else None
        )
        prediction = self.forward(
            x,
            *args,
            X_skip_layer=x_cond,
            X_feature_conditioning=x_fc,
            **kwargs,
        )
        prediction = torch.squeeze(prediction, 1)
        return {"prediction": prediction}


class UNetEncoderPL(UNetEncoder, ClassPLABC):
    """
    U-Net encoder-based classification network implementation for Pytorch
    Lightning.
    """

    def __init__(
        self,
        image_key: str = "image",
        label_key: str = "label",
        learning_rate: float = 0.001,
        batch_size: int = 4,
        weight_decay: float = 0.0,
        training_dataloader_call: Callable = None,
        loss_fn: Callable = F.binary_cross_entropy,
        loss_params: dict = {},
        n_epochs: int = 100,
        warmup_steps: int = 0,
        start_decay: int = None,
        training_batch_preproc: Callable = None,
        optimizer_eps: float = OPTIMIZER_EPS_DEFAULT,
        *args,
        **kwargs,
    ) -> torch.nn.Module:
        """
        Args:
            image_key (str): key corresponding to the key from the train
                dataloader.
            label_key (str): key corresponding to the label key from the train
                dataloader.
            learning_rate (float, optional): learning rate. Defaults to 0.001.
                batch_size (int, optional): batch size. Defaults to 4.
            weight_decay (float, optional): weight decay for optimizer. Defaults
                to 0.005.
            training_dataloader_call (Callable, optional): call for the
                training dataloader. Defaults to None.
            loss_fn (Callable, optional): loss function. Defaults to
                F.binary_cross_entropy
            loss_params (dict, optional): classification loss parameters.
                Defaults to {}.
            n_epochs (int, optional): number of epochs. Defaults to 100.
            warmup_steps (int, optional): number of warmup steps. Defaults
                to 0.
            start_decay (int, optional): number of steps after which decay
                begins. Defaults to None (decay starts after warmup).
            training_batch_preproc (Callable): function to be applied to the
                entire batch before feeding it to the model during training.
                Can contain transformations such as mixup, which require access
                to the entire training batch.
            optimizer_eps (float, optional): epsilon term used by the optimizer
                for numerical stability. Defaults to the AdamW default (1e-8).
            args: arguments for classification network class.
            kwargs: keyword arguments for classification network class.

        Returns:
            pl.LightningModule: a classification network module.
        """

        super().__init__(*args, **kwargs)

        self.image_key = image_key
        self.label_key = label_key
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.training_dataloader_call = training_dataloader_call
        self.loss_fn = loss_fn
        self.loss_params = loss_params
        self.n_epochs = n_epochs
        self.warmup_steps = warmup_steps
        self.start_decay = start_decay
        self.training_batch_preproc = training_batch_preproc
        self.optimizer_eps = optimizer_eps
        self.args = args
        self.kwargs = kwargs

        self.save_hyperparameters(
            ignore=[
                "training_dataloader_call",
                "training_batch_preproc",
                "loss_fn",
                "encoder",
            ]
        )
        self.setup_metrics()


class _EnsemblePLBase(ClassPLABC):
    """
    Shared step implementations for ensemble-based classification
    LightningModules.
    """

    def training_step(self, batch, batch_idx):
        x, y = [batch[k] for k in self.image_keys], batch[self.label_key]
        prediction = self.forward(x)
        prediction = torch.squeeze(prediction, 1)

        loss = self.calculate_loss(prediction, y)

        self.log("train_loss", loss.detach())
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = [batch[k] for k in self.image_keys], batch[self.label_key]
        prediction = self.forward(x)
        prediction = torch.squeeze(prediction, 1)

        loss = self.calculate_loss(prediction, y)
        self.log(
            "val_loss",
            loss,
            on_epoch=True,
            on_step=False,
            prog_bar=True,
            batch_size=x[0].shape[0],
        )
        self.update_metrics(prediction, y, self.val_metrics)
        return loss

    def test_step(self, batch, batch_idx):
        x, y = [batch[k] for k in self.image_keys], batch[self.label_key]
        prediction = self.forward(x)
        prediction = torch.squeeze(prediction, 1)

        loss = self.calculate_loss(prediction, y)

        self.update_metrics(prediction, y, self.test_metrics, log=False)
        return loss

    def predict_step(
        self, batch, batch_idx, dataloader_idx: int = 0, *args, **kwargs
    ):
        x = [batch[k] for k in self.image_keys]
        prediction = self.forward(x, *args, **kwargs)
        prediction = torch.squeeze(prediction, 1)

        return {"prediction": prediction}

    def train_dataloader(self) -> torch.utils.data.DataLoader:
        return self.training_dataloader_call()

    def on_train_epoch_end(self):
        log_current_lr(self)


class GenericEnsemblePL(GenericEnsemble, _EnsemblePLBase):
    """
    Ensemble classification network for PL.
    """

    def __init__(
        self,
        image_keys: list[str] = ["image"],
        label_key: str = "label",
        learning_rate: float = 0.001,
        batch_size: int = 4,
        weight_decay: float = 0.0,
        training_dataloader_call: Callable = None,
        loss_fn: Callable = F.binary_cross_entropy,
        loss_params: dict = {},
        n_epochs: int = 100,
        warmup_steps: int = 0,
        start_decay: int = None,
        *args,
        **kwargs,
    ) -> torch.nn.Module:
        """
        Args:
            image_keys (str): key corresponding to the key from the train
                dataloader.
            label_key (str): key corresponding to the label key from the train
                dataloader.
            learning_rate (float, optional): learning rate. Defaults to 0.001.
                batch_size (int, optional): batch size. Defaults to 4.
            weight_decay (float, optional): weight decay for optimizer. Defaults
                to 0.005.
            training_dataloader_call (Callable, optional): call for the
                training dataloader. Defaults to None.
            loss_fn (Callable, optional): loss function. Defaults to
                F.binary_cross_entropy
            loss_params (dict, optional): classification loss parameters.
                Defaults to {}.
            n_epochs (int, optional): number of epochs. Defaults to 100.
            warmup_steps (int, optional): number of warmup steps. Defaults
                to 0.
            start_decay (int, optional): number of steps after which decay
                begins. Defaults to None (decay starts after warmup).
            args: arguments for classification network class.
            kwargs: keyword arguments for classification network class.

        Returns:
            pl.LightningModule: a classification network module.
        """

        super().__init__(*args, **kwargs)

        self.image_keys = image_keys
        self.label_key = label_key
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.training_dataloader_call = training_dataloader_call
        self.loss_fn = loss_fn
        self.loss_params = loss_params
        self.n_epochs = n_epochs
        self.warmup_steps = warmup_steps
        self.start_decay = start_decay
        self.args = args
        self.kwargs = kwargs

        self.save_hyperparameters(
            ignore=[
                "training_dataloader_call",
                "training_batch_preproc",
                "loss_fn",
                "encoder",
            ]
        )
        self.setup_metrics()


class AveragingEnsemblePL(AveragingEnsemble, _EnsemblePLBase):
    """
    Ensemble average classification network for PL.
    """

    def __init__(
        self,
        image_keys: list[str] = ["image"],
        label_key: str = "label",
        learning_rate: float = 0.001,
        batch_size: int = 4,
        weight_decay: float = 0.0,
        training_dataloader_call: Callable = None,
        loss_fn: Callable = F.binary_cross_entropy,
        loss_params: dict = {},
        n_epochs: int = 100,
        warmup_steps: int = 0,
        start_decay: int = None,
        *args,
        **kwargs,
    ) -> torch.nn.Module:
        """
        Args:
            image_keys (str): key corresponding to the key from the train
                dataloader.
            label_key (str): key corresponding to the label key from the train
                dataloader.
            learning_rate (float, optional): learning rate. Defaults to 0.001.
                batch_size (int, optional): batch size. Defaults to 4.
            weight_decay (float, optional): weight decay for optimizer. Defaults
                to 0.005.
            training_dataloader_call (Callable, optional): call for the
                training dataloader. Defaults to None.
            loss_fn (Callable, optional): loss function. Defaults to
                F.binary_cross_entropy
            loss_params (dict, optional): classification loss parameters.
                Defaults to {}.
            n_epochs (int, optional): number of epochs. Defaults to 100.
            warmup_steps (int, optional): number of warmup steps. Defaults
                to 0.
            start_decay (int, optional): number of steps after which decay
                begins. Defaults to None (decay starts after warmup).
            args: arguments for classification network class.
            kwargs: keyword arguments for classification network class.

        Returns:
            pl.LightningModule: a classification network module.
        """

        super().__init__(*args, **kwargs)

        self.image_keys = image_keys
        self.label_key = label_key
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.training_dataloader_call = training_dataloader_call
        self.loss_fn = loss_fn
        self.loss_params = loss_params
        self.n_epochs = n_epochs
        self.warmup_steps = warmup_steps
        self.start_decay = start_decay
        self.args = args
        self.kwargs = kwargs

        self.save_hyperparameters(
            ignore=[
                "networks",
                "training_dataloader_call",
                "training_batch_preproc",
                "loss_fn",
            ]
        )
        self.setup_metrics()

    def predict_step(self, batch, batch_idx, dataloader_idx=0, *args, **kwargs):
        x = [batch[k] for k in self.image_keys]
        prediction = self.forward(x, *args, **kwargs)
        prediction = torch.squeeze(prediction, 1)
        return {"prediction": prediction}


class ViTClassifierPL(ViTClassifier, ClassPLABC):
    """
    ViT classification network implementation for Pytorch
    Lightning.
    """

    def __init__(
        self,
        image_key: str = "image",
        label_key: str = "label",
        learning_rate: float = 0.001,
        batch_size: int = 4,
        weight_decay: float = 0.0,
        training_dataloader_call: Callable = None,
        loss_fn: Callable = F.binary_cross_entropy,
        loss_params: dict = {},
        n_epochs: int = 100,
        warmup_steps: int = 0,
        start_decay: int = None,
        training_batch_preproc: Callable = None,
        optimizer_eps: float = OPTIMIZER_EPS_DEFAULT,
        *args,
        **kwargs,
    ) -> torch.nn.Module:
        """
        Args:
            image_key (str): key corresponding to the key from the train
                dataloader.
            label_key (str): key corresponding to the label key from the train
                dataloader.
            learning_rate (float, optional): learning rate. Defaults to 0.001.
                batch_size (int, optional): batch size. Defaults to 4.
            weight_decay (float, optional): weight decay for optimizer. Defaults
                to 0.005.
            training_dataloader_call (Callable, optional): call for the
                training dataloader. Defaults to None.
            loss_fn (Callable, optional): loss function. Defaults to
                F.binary_cross_entropy
            loss_params (dict, optional): classification loss parameters.
                Defaults to {}.
            n_epochs (int, optional): number of epochs. Defaults to 100.
            warmup_steps (int, optional): number of warmup steps. Defaults
                to 0.
            start_decay (int, optional): number of steps after which decay
                begins. Defaults to None (decay starts after warmup).
            training_batch_preproc (Callable): function to be applied to the
                entire batch before feeding it to the model during training.
                Can contain transformations such as mixup, which require access
                to the entire training batch.
            optimizer_eps (float, optional): epsilon term used by the optimizer
                for numerical stability. Defaults to the AdamW default (1e-8).
            args: arguments for classification network class.
            kwargs: keyword arguments for classification network class.

        Returns:
            pl.LightningModule: a classification network module.
        """

        super().__init__(*args, **kwargs)

        self.image_key = image_key
        self.label_key = label_key
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.training_dataloader_call = training_dataloader_call
        self.loss_fn = loss_fn
        self.loss_params = loss_params
        self.n_epochs = n_epochs
        self.warmup_steps = warmup_steps
        self.start_decay = start_decay
        self.optimizer_eps = optimizer_eps
        self.training_batch_preproc = training_batch_preproc
        self.args = args
        self.kwargs = kwargs

        self.save_hyperparameters(
            ignore=[
                "training_dataloader_call",
                "training_batch_preproc",
                "loss_fn",
                "encoder",
            ]
        )
        self.setup_metrics()


class FactorizedViTClassifierPL(FactorizedViTClassifier, ClassPLABC):
    """
    ViT classification network implementation for Pytorch
    Lightning.
    """

    def __init__(
        self,
        image_key: str = "image",
        label_key: str = "label",
        learning_rate: float = 0.001,
        batch_size: int = 4,
        weight_decay: float = 0.0,
        training_dataloader_call: Callable = None,
        loss_fn: Callable = F.binary_cross_entropy,
        loss_params: dict = {},
        n_epochs: int = 100,
        warmup_steps: int = 0,
        start_decay: int = None,
        training_batch_preproc: Callable = None,
        optimizer_eps: float = OPTIMIZER_EPS_DEFAULT,
        *args,
        **kwargs,
    ) -> torch.nn.Module:
        """
        Args:
            image_key (str): key corresponding to the key from the train
                dataloader.
            label_key (str): key corresponding to the label key from the train
                dataloader.
            learning_rate (float, optional): learning rate. Defaults to 0.001.
                batch_size (int, optional): batch size. Defaults to 4.
            weight_decay (float, optional): weight decay for optimizer. Defaults
                to 0.005.
            training_dataloader_call (Callable, optional): call for the
                training dataloader. Defaults to None.
            loss_fn (Callable, optional): loss function. Defaults to
                F.binary_cross_entropy
            loss_params (dict, optional): classification loss parameters.
                Defaults to {}.
            n_epochs (int, optional): number of epochs. Defaults to 100.
            warmup_steps (int, optional): number of warmup steps. Defaults
                to 0.
            start_decay (int, optional): number of steps after which decay
                begins. Defaults to None (decay starts after warmup).
            training_batch_preproc (Callable): function to be applied to the
                entire batch before feeding it to the model during training.
                Can contain transformations such as mixup, which require access
                to the entire training batch.
            optimizer_eps (float, optional): epsilon term used by the optimizer
                for numerical stability. Defaults to the AdamW default (1e-8).
            args: arguments for classification network class.
            kwargs: keyword arguments for classification network class.

        Returns:
            pl.LightningModule: a classification network module.
        """

        super().__init__(*args, **kwargs)

        self.image_key = image_key
        self.label_key = label_key
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.training_dataloader_call = training_dataloader_call
        self.loss_fn = loss_fn
        self.loss_params = loss_params
        self.n_epochs = n_epochs
        self.warmup_steps = warmup_steps
        self.optimizer_eps = optimizer_eps
        self.start_decay = start_decay
        self.training_batch_preproc = training_batch_preproc
        self.args = args
        self.kwargs = kwargs

        self.save_hyperparameters(
            ignore=[
                "training_dataloader_call",
                "training_batch_preproc",
                "loss_fn",
                "encoder",
            ]
        )
        self.setup_metrics()


class TransformableTransformerPL(TransformableTransformer, ClassPLABC):
    """
    PL module for the TransformableTransformer.
    """

    def __init__(
        self,
        image_key: str = "image",
        label_key: str = "label",
        learning_rate: float = 0.001,
        batch_size: int = 4,
        weight_decay: float = 0.0,
        training_dataloader_call: Callable = None,
        loss_fn: Callable = F.binary_cross_entropy,
        loss_params: dict = {},
        n_epochs: int = 100,
        warmup_steps: int = 0,
        start_decay: int = None,
        training_batch_preproc: Callable = None,
        *args,
        **kwargs,
    ) -> torch.nn.Module:
        """
        Args:
            image_key (str): key corresponding to the key from the train
                dataloader.
            label_key (str): key corresponding to the label key from the train
                dataloader.
            learning_rate (float, optional): learning rate. Defaults to 0.001.
                batch_size (int, optional): batch size. Defaults to 4.
            weight_decay (float, optional): weight decay for optimizer. Defaults
                to 0.005.
            training_dataloader_call (Callable, optional): call for the
                training dataloader. Defaults to None.
            loss_fn (Callable, optional): loss function. Defaults to
                F.binary_cross_entropy
            loss_params (dict, optional): classification loss parameters.
                Defaults to {}.
            n_epochs (int, optional): number of epochs. Defaults to 100.
            warmup_steps (int, optional): number of warmup steps. Defaults
                to 0.
            start_decay (int, optional): number of steps after which decay
                begins. Defaults to None (decay starts after warmup).
            training_batch_preproc (Callable): function to be applied to the
                entire batch before feeding it to the model during training.
                Can contain transformations such as mixup, which require access
                to the entire training batch.
            args: arguments for classification network class.
            kwargs: keyword arguments for classification network class.

        Returns:
            pl.LightningModule: a classification network module.
        """

        super().__init__(*args, **kwargs)

        self.image_key = image_key
        self.label_key = label_key
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.training_dataloader_call = training_dataloader_call
        self.loss_fn = loss_fn
        self.loss_params = loss_params
        self.n_epochs = n_epochs
        self.warmup_steps = warmup_steps
        self.start_decay = start_decay
        self.training_batch_preproc = training_batch_preproc
        self.args = args
        self.kwargs = kwargs

        self.save_hyperparameters(
            ignore=[
                "module",
                "loss_fn",
                "training_dataloader_call",
                "training_batch_preproc",
            ]
        )
        self.setup_metrics()

    def predict_step(self, batch, batch_idx, dataloader_idx=0, *args, **kwargs):
        x = batch[self.image_key]
        output = self.forward(x, *args, **kwargs)
        if kwargs.get("return_attention", False):
            prediction, attention = output
            return {"prediction": prediction, "attention": attention}
        return {"prediction": output}


class MultipleInstanceClassifierPL(MultipleInstanceClassifier, ClassPLABC):
    """
    PL module for the MultipleInstanceClassifier.
    """

    def __init__(
        self,
        image_key: str = "image",
        label_key: str = "label",
        learning_rate: float = 0.001,
        batch_size: int = 4,
        weight_decay: float = 0.0,
        training_dataloader_call: Callable = None,
        loss_fn: Callable = F.binary_cross_entropy,
        loss_params: dict = {},
        n_epochs: int = 100,
        warmup_steps: int = 0,
        start_decay: int = None,
        training_batch_preproc: Callable = None,
        *args,
        **kwargs,
    ) -> torch.nn.Module:
        """
        Args:
            image_key (str): key corresponding to the key from the train
                dataloader.
            label_key (str): key corresponding to the label key from the train
                dataloader.
            learning_rate (float, optional): learning rate. Defaults to 0.001.
                batch_size (int, optional): batch size. Defaults to 4.
            weight_decay (float, optional): weight decay for optimizer. Defaults
                to 0.005.
            training_dataloader_call (Callable, optional): call for the
                training dataloader. Defaults to None.
            loss_fn (Callable, optional): loss function. Defaults to
                F.binary_cross_entropy
            loss_params (dict, optional): classification loss parameters.
                Defaults to {}.
            n_epochs (int, optional): number of epochs. Defaults to 100.
            warmup_steps (int, optional): number of warmup steps. Defaults
                to 0.
            start_decay (int, optional): number of steps after which decay
                begins. Defaults to None (decay starts after warmup).
            training_batch_preproc (Callable): function to be applied to the
                entire batch before feeding it to the model during training.
                Can contain transformations such as mixup, which require access
                to the entire training batch.
            args: arguments for classification network class.
            kwargs: keyword arguments for classification network class.

        Returns:
            pl.LightningModule: a classification network module.
        """

        super().__init__(*args, **kwargs)

        self.image_key = image_key
        self.label_key = label_key
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.training_dataloader_call = training_dataloader_call
        self.loss_fn = loss_fn
        self.loss_params = loss_params
        self.n_epochs = n_epochs
        self.warmup_steps = warmup_steps
        self.start_decay = start_decay
        self.training_batch_preproc = training_batch_preproc
        self.args = args
        self.kwargs = kwargs

        self.save_hyperparameters(
            ignore=[
                "module",
                "loss_fn",
                "training_dataloader_call",
                "training_batch_preproc",
            ]
        )
        self.setup_metrics()

    def predict_step(self, batch, batch_idx, dataloader_idx=0, *args, **kwargs):
        x = batch[self.image_key]
        output = self.forward(x, *args, **kwargs)
        if kwargs.get("return_attention", False):
            prediction, attention = output
            return {"prediction": prediction, "attention": attention}
        return {"prediction": output}


class HybridClassifierPL(HybridClassifier, ClassPLABC):
    """
    PL module for the HybridClassifier.
    """

    def __init__(
        self,
        image_key: str = "image",
        label_key: str = "label",
        tab_key: str = "tabular",
        learning_rate: float = 0.001,
        batch_size: int = 4,
        weight_decay: float = 0.0,
        training_dataloader_call: Callable = None,
        loss_fn: Callable = F.binary_cross_entropy,
        loss_params: dict = {},
        n_epochs: int = 100,
        warmup_steps: int = 0,
        start_decay: int = None,
        training_batch_preproc: Callable = None,
        optimizer_eps: float = OPTIMIZER_EPS_DEFAULT,
        *args,
        **kwargs,
    ) -> torch.nn.Module:
        """
        Args:
            image_key (str): key corresponding to the key from the train
                dataloader.
            label_key (str): key corresponding to the label key from the train
                dataloader.
            tab_key (str): key corresponding to the tabular data key in the
                train dataloader.
            learning_rate (float, optional): learning rate. Defaults to 0.001.
                batch_size (int, optional): batch size. Defaults to 4.
            weight_decay (float, optional): weight decay for optimizer. Defaults
                to 0.005.
            training_dataloader_call (Callable, optional): call for the
                training dataloader. Defaults to None.
            loss_fn (Callable, optional): loss function. Defaults to
                F.binary_cross_entropy
            loss_params (dict, optional): classification loss parameters.
                Defaults to {}.
            n_epochs (int, optional): number of epochs. Defaults to 100.
            warmup_steps (int, optional): number of warmup steps. Defaults
                to 0.
            start_decay (int, optional): number of steps after which decay
                begins. Defaults to None (decay starts after warmup).
            training_batch_preproc (Callable): function to be applied to the
                entire batch before feeding it to the model during training.
                Can contain transformations such as mixup, which require access
                to the entire training batch.
            optimizer_eps (float, optional): epsilon term used by the optimizer
                for numerical stability. Defaults to the AdamW default (1e-8).
            args: arguments for classification network class.
            kwargs: keyword arguments for classification network class.

        Returns:
            pl.LightningModule: a classification network module.
        """

        super().__init__(*args, **kwargs)

        self.image_key = image_key
        self.label_key = label_key
        self.tab_key = tab_key
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.training_dataloader_call = training_dataloader_call
        self.loss_fn = loss_fn
        self.loss_params = loss_params
        self.n_epochs = n_epochs
        self.optimizer_eps = optimizer_eps
        self.warmup_steps = warmup_steps
        self.start_decay = start_decay
        self.training_batch_preproc = training_batch_preproc
        self.args = args
        self.kwargs = kwargs

        self.save_hyperparameters(
            ignore=[
                "args",
                "kwargs",
                "loss_fn",
                "convolutional_module",
                "tabular_module",
                "training_dataloader_call",
                "training_batch_preproc",
            ]
        )
        self.setup_metrics()

    def training_step(self, batch, batch_idx):
        x_conv, y = batch[self.image_key], batch[self.label_key]
        x_tab = batch[self.tab_key]
        prediction = self.forward(x_conv, x_tab)
        prediction = torch.squeeze(prediction, 1)

        loss = self.calculate_loss(prediction, y, with_loss_params=True)

        self.log("train_loss", loss.detach())
        return loss

    def validation_step(self, batch, batch_idx):
        x_conv, y = batch[self.image_key], batch[self.label_key]
        x_tab = batch[self.tab_key]
        prediction = self.forward(x_conv, x_tab)
        prediction = torch.squeeze(prediction, 1)

        loss = self.calculate_loss(prediction, y, with_loss_params=True)
        self.log(
            "val_loss",
            loss,
            on_epoch=True,
            on_step=False,
            prog_bar=True,
            batch_size=x_conv.shape[0],
            sync_dist=True,
        )
        self.update_metrics(prediction, y, self.val_metrics)
        return loss

    def test_step(self, batch, batch_idx):
        x_conv, y = batch[self.image_key], batch[self.label_key]
        x_tab = batch[self.tab_key]
        prediction = self.forward(x_conv, x_tab)
        prediction = torch.squeeze(prediction, 1)

        loss = self.calculate_loss(prediction, y)
        self.log(
            "test_loss",
            loss,
            on_epoch=True,
            on_step=False,
            prog_bar=True,
            batch_size=x_conv.shape[0],
            sync_dist=True,
        )
        self.update_metrics(prediction, y, self.test_metrics)
        return loss

    def predict_step(self, batch, batch_idx, dataloader_idx=0, *args, **kwargs):
        """
        Performs prediction on a batch.

        Args:
            batch: Input batch containing images.
            batch_idx: Index of current batch.
            dataloader_idx: Index of current dataloader.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            torch.Tensor: Model predictions
        """
        x = batch[self.image_key]
        x_tab = batch[self.tab_key]
        prediction = self.forward(x, x_tab, *args, **kwargs)
        return {"prediction": prediction}


class DeconfoundedNetPL(DeconfoundedNetGeneric, ClassPLABC):
    """
    Feature deconfounder net for PyTorch Lightning.
    """

    def __init__(
        self,
        image_key: str = "image",
        label_key: str = "label",
        embedder: torch.nn.Module = None,
        cat_confounder_key: str = None,
        cont_confounder_key: str = None,
        learning_rate: float = 0.001,
        batch_size: int = 4,
        weight_decay: float = 0.0,
        training_dataloader_call: Callable = None,
        loss_fn: Callable = F.binary_cross_entropy,
        loss_params: dict = {},
        n_epochs: int = 100,
        warmup_steps: int = 0,
        start_decay: int = None,
        training_batch_preproc: Callable = None,
        optimizer_eps: float = OPTIMIZER_EPS_DEFAULT,
        lr_encoder: float = None,
        *args,
        **kwargs,
    ) -> torch.nn.Module:
        """
        Args:
            image_key (str): key corresponding to the key from the train
                dataloader.
            label_key (str): key corresponding to the label key from the train
                dataloader.
            embedder (torch.nn.Module, optional): embedder for categorical
                confounders. Defaults to None but necessary if
                cat_confounder_key is specified.
            cat_confounder_key (str, optional): key for categorical confounder.
                Defaults to None.
            cont_confounder_key (str, optional): key for continuous confounder.
                Defaults to None.
            learning_rate (float, optional): learning rate. Defaults to 0.001.
                batch_size (int, optional): batch size. Defaults to 4.
            weight_decay (float, optional): weight decay for optimizer. Defaults
                to 0.005.
            training_dataloader_call (Callable, optional): call for the
                training dataloader. Defaults to None.
            loss_fn (Callable, optional): loss function. Defaults to
                F.binary_cross_entropy
            loss_params (dict, optional): classification loss parameters.
                Defaults to {}.
            n_epochs (int, optional): number of epochs. Defaults to 100.
            warmup_steps (int, optional): number of warmup steps. Defaults
                to 0.
            start_decay (int, optional): number of steps after which decay
                begins. Defaults to None (decay starts after warmup).
            training_batch_preproc (Callable): function to be applied to the
                entire batch before feeding it to the model during training.
                Can contain transformations such as mixup, which require access
                to the entire training batch.
            optimizer_eps (float, optional): epsilon term used by the optimizer
                for numerical stability. Defaults to the AdamW default (1e-8).
            args: arguments for classification network class.
            kwargs: keyword arguments for classification network class.

        Returns:
            pl.LightningModule: a classification network module.
        """

        super().__init__(*args, **kwargs)

        self.image_key = image_key
        self.label_key = label_key
        self.embedder = embedder
        self.cat_confounder_key = cat_confounder_key
        self.cont_confounder_key = cont_confounder_key
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.training_dataloader_call = training_dataloader_call
        self.loss_fn = loss_fn
        self.loss_params = loss_params
        self.optimizer_eps = optimizer_eps
        self.lr_encoder = lr_encoder
        self.n_epochs = n_epochs
        self.warmup_steps = warmup_steps
        self.start_decay = start_decay
        self.training_batch_preproc = training_batch_preproc
        self.args = args
        self.kwargs = kwargs

        self.loss_str = ["loss", "cat_loss", "cont_loss", "feat_loss"]

        self.conf_mult = 1.0

        self.save_hyperparameters(
            ignore=[
                "loss_fn",
                "training_dataloader_call",
                "training_batch_preproc",
            ]
        )
        self.setup_metrics()

    def loss_cat_confounder(
        self, pred: torch.Tensor, y: torch.Tensor
    ) -> torch.Tensor:
        y = self.embedder(y)
        d = pred[0].device
        return (
            sum(
                [
                    F.cross_entropy(p, y_.to(d)) / len(pred)
                    for p, y_ in zip(pred, y)
                ]
            )
            * self.conf_mult
        )

    def loss_cont_confounder(
        self, pred: torch.Tensor, y: torch.Tensor
    ) -> torch.Tensor:
        return F.mse_loss(pred, y.to(pred)) * self.conf_mult

    def correlation_loss(self, features: torch.Tensor) -> torch.Tensor:
        conf_f = features[:, : self.n_features_deconfounder, None]
        deconf_f = features[:, None, self.n_features_deconfounder :]
        conf_f_norm = conf_f - conf_f.mean(0, keepdim=True)
        deconf_f_norm = deconf_f - deconf_f.mean(0, keepdim=True)
        n = (conf_f_norm * deconf_f_norm).sum(0)
        d = torch.multiply(
            # applying sqrt separately prevents overflows with low precision
            conf_f_norm.square().sum(0).sqrt(),
            deconf_f_norm.square().sum(0).sqrt(),
        ).clamp(min=1e-8)
        return torch.clamp(n / d, -1.0, 1.0).square().mean()

    def cosine_loss(self, features: torch.Tensor) -> torch.Tensor:
        conf_f = features[:, : self.n_features_deconfounder, None]
        deconf_f = features[:, None, self.n_features_deconfounder :]
        loss = F.cosine_similarity(conf_f, deconf_f)
        return loss.mean()

    def loss_features(self, features: torch.Tensor) -> torch.Tensor:
        if self.n_features_deconfounder > 0:
            return self.correlation_loss(features)

    def step(self, batch: dict[str, torch.Tensor], with_loss_params: bool):
        x, y = batch[self.image_key], batch[self.label_key]
        if hasattr(self, "training_batch_preproc"):
            if self.training_batch_preproc is not None:
                x, y = self.training_batch_preproc(x, y)
        prediction = self.forward(x)
        classification = prediction[0]
        confounder_classification = prediction[1]
        confounder_regression = prediction[2]
        features = prediction[3]
        cat_conf_loss = None
        cont_conf_loss = None
        feature_loss = None
        if self.cat_confounder_key is not None:
            y_cat_confounder = batch[self.cat_confounder_key]
            cat_conf_loss = self.loss_cat_confounder(
                confounder_classification, y_cat_confounder
            )
        if self.cont_confounder_key is not None:
            y_cont_confounder = batch[self.cont_confounder_key]
            cont_conf_loss = self.loss_cont_confounder(
                confounder_regression, y_cont_confounder
            )
        if self.cat_confounder_key or self.cont_confounder_key:
            feature_loss = self.loss_features(features)
        classification_loss = self.calculate_loss(
            classification.squeeze(1), y, with_loss_params=with_loss_params
        )
        return (
            classification_loss,
            cat_conf_loss,
            cont_conf_loss,
            feature_loss,
            classification,
            y,
        )

    def log_losses(self, losses: list[torch.Tensor], prefix: str):
        for loss_val, s in zip(losses, self.loss_str):
            if loss_val is not None:
                self.log(f"{prefix}_{s}", loss_val.detach(), prog_bar=True)

    def training_step(
        self, batch: dict[str, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        output = self.step(batch, with_loss_params=True)
        losses, _ = output[:4], output[4:]
        losses = [
            loss_val.mean() if loss_val is not None else None
            for loss_val in losses
        ]
        self.log_losses(losses, "tr")
        return sum([loss_val for loss_val in losses if loss_val is not None])

    def validation_step(
        self, batch: dict[str, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        output = self.step(batch, with_loss_params=False)
        losses, pred_y = output[:4], output[4:]
        losses = [
            loss_val.mean() if loss_val is not None else None
            for loss_val in losses
        ]
        self.log_losses(losses, "val")
        self.update_metrics(
            pred_y[0],
            pred_y[1],
            self.val_metrics,
            on_epoch=True,
            prog_bar=True,
        )
        return sum([loss_val for loss_val in losses if loss_val is not None])

    def test_step(
        self, batch: dict[str, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        output = self.step(batch, with_loss_params=False)
        losses, pred_y = output[:4], output[4:]
        losses = [
            loss_val.mean() if loss_val is not None else None
            for loss_val in losses
        ]
        self.log_losses(losses, "test")
        self.update_metrics(
            pred_y[0],
            pred_y[1],
            self.test_metrics,
            log=False,
            on_epoch=True,
            prog_bar=True,
        )
        return sum([loss_val for loss_val in losses if loss_val is not None])

    def update_metrics(
        self,
        prediction: torch.Tensor,
        y: torch.Tensor,
        metrics: dict[str, torch.nn.Module],
        log: bool = True,
        **kwargs,
    ):
        y = y.long()
        if self.n_classes == 2:
            prediction = torch.sigmoid(prediction).squeeze(1)
        else:
            prediction = F.softmax(prediction, -1)
        for k in metrics:
            metrics[k](prediction, y)
            if log is True:
                self.log(k, metrics[k], **kwargs)

    def configure_optimizers(self) -> dict:
        lr_encoder = getattr(self, "lr_encoder", None)
        params_encoder = []
        params_confounder = []
        params_classifier = []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if lr_encoder is not None and (
                "encoder" in n or "feature_extraction" in n
            ):
                params_encoder.append(p)
            elif "confound" in n:
                params_confounder.append(p)
            else:
                params_classifier.append(p)
        parameters = [
            {
                "params": params_confounder,
                "weight_decay": 0,
            },
            {
                "params": params_classifier,
                "weight_decay": self.weight_decay,
            },
        ]
        if len(params_encoder) > 0:
            parameters = [
                {"params": params_encoder, "lr": lr_encoder},
                *parameters,
            ]
        optimizer = torch.optim.AdamW(
            parameters,
            lr=self.learning_rate,
            eps=self.optimizer_eps,
        )
        lr_schedulers = CosineAnnealingWithWarmupLR(
            optimizer,
            T_max=self.n_epochs,
            start_decay=self.start_decay,
            n_warmup_steps=self.warmup_steps,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": lr_schedulers,
            "monitor": "val_loss",
        }

    def predict_step(self, batch, batch_idx, dataloader_idx=0, *args, **kwargs):
        x = batch[self.image_key]
        prediction = self.forward(x, *args, **kwargs)
        if kwargs.get("return_features", False):
            return {"features": prediction}
        classification = prediction[0]
        classification = torch.squeeze(classification, 1)
        return {"prediction": classification}
