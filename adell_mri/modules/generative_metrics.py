"""
Distribution, reconstruction and memorization metrics for generative models.

The distribution metrics (FID, spatial FID, CMMD and KID) are computed on
features extracted with medical imaging backbones instead of the ImageNet
Inception network or CLIP. The supported backbones are the RadImageNet and
MedicalNet networks wrapped by :class:`monai.losses.PerceptualLoss` (see
``monai/losses/perceptual.py`` for details on the implementations).

Since CLIP has no good medical counterpart, CMMD follows the recipe of
Jayasumana et al. (2024) -- an unbiased Gaussian RBF kernel MMD estimator
averaged over batches -- but uses the medical embeddings instead of CLIP
embeddings. The kernel bandwidth defaults to the median heuristic on the
real feature set (the CLIP-specific bandwidth of 10 does not transfer to
other embedding spaces).

All metrics are computed on a per-channel basis: multi-channel images are
passed through the backbone one channel at a time (mirroring the per-channel
processing in ``MedicalNetPerceptualSimilarity``), and every metric is
reported for each channel separately.

Images are expected to be normalized to ``[-1, 1]`` (the convention of
``GenerationTransforms``); the feature extractor rescales them internally.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from monai.losses import PerceptualLoss
from monai.losses.perceptual import (
    HF_MONAI_MODELS,
    MedicalNetPerceptualSimilarity,
    RadImageNetPerceptualSimilarity,
    medicalnet_intensity_normalisation,
    subtract_mean,
)
from monai.metrics.regression import (
    MSEMetric,
    MultiScaleSSIMMetric,
    PSNRMetric,
    SSIMMetric,
)
from scipy import linalg
from scipy.spatial import cKDTree

DATA_RANGE = 2.0
SUPPORTED_DISTRIBUTION_METRICS = ["fid", "spatial_fid", "cmmd", "kid"]
SUPPORTED_RECONSTRUCTION_METRICS = [
    "mse",
    "psnr",
    "ssim",
    "ms_ssim",
    "lpips",
]


def _covariance(features: torch.Tensor) -> torch.Tensor:
    """
    Estimates the covariance matrix of a set of feature vectors.

    Mirrors :func:`monai.metrics.fid._cov` (rowvar=False).

    Args:
        features (torch.Tensor): feature vectors ``[N, D]``.

    Returns:
        torch.Tensor: covariance matrix ``[D, D]``.
    """
    features = features.double()
    if features.dim() < 2:
        features = features.view(1, -1)
    factor = 1.0 / (features.shape[0] - 1)
    features = features - features.mean(dim=0, keepdim=True)
    return factor * features.t().matmul(features)


def _matrix_sqrtm(matrix: torch.Tensor) -> torch.Tensor:
    """
    Computes the square root of a matrix.

    Uses :func:`scipy.linalg.sqrtm` (the ``disp`` argument used by
    :func:`monai.metrics.fid` was removed in scipy 1.18).

    Args:
        matrix (torch.Tensor): input matrix.

    Returns:
        torch.Tensor: matrix square root.
    """
    result = linalg.sqrtm(matrix.detach().cpu().numpy().astype(np.float64))
    return torch.from_numpy(result)


def compute_frechet_distance(
    mu_x: torch.Tensor,
    sigma_x: torch.Tensor,
    mu_y: torch.Tensor,
    sigma_y: torch.Tensor,
    epsilon: float = 1.0e-6,
) -> torch.Tensor:
    """
    Computes the Frechet distance between two Gaussian distributions.

    Mirrors :func:`monai.metrics.fid.compute_frechet_distance`.

    Args:
        mu_x (torch.Tensor): mean of the first distribution.
        sigma_x (torch.Tensor): covariance of the first distribution.
        mu_y (torch.Tensor): mean of the second distribution.
        sigma_y (torch.Tensor): covariance of the second distribution.
        epsilon (float, optional): offset added to the covariance diagonal
            when the product is singular. Defaults to 1e-6.

    Returns:
        torch.Tensor: Frechet distance.

    Raises:
        ValueError: if the imaginary component of the matrix square root
            is too large.
    """
    diff = mu_x - mu_y
    covmean = _matrix_sqrtm(sigma_x.mm(sigma_y))
    if not torch.isfinite(covmean).all():
        offset = (
            torch.eye(sigma_x.shape[0], device=mu_x.device, dtype=mu_x.dtype)
            * epsilon
        )
        covmean = _matrix_sqrtm((sigma_x + offset).mm(sigma_y + offset))
    if torch.is_complex(covmean):
        if not torch.allclose(
            torch.diagonal(covmean).imag,
            torch.tensor(0, dtype=torch.double),
            atol=1.0e-3,
        ):
            raise ValueError(
                f"Imaginary component {torch.max(torch.abs(covmean.imag))} "
                "too high."
            )
        covmean = covmean.real
    return (
        diff.dot(diff)
        + torch.trace(sigma_x)
        + torch.trace(sigma_y)
        - (2 * torch.trace(covmean))
    )


def compute_frechet_feature_distance(
    real_feats: torch.Tensor, gen_feats: torch.Tensor
) -> torch.Tensor:
    """
    Computes the Frechet distance between two sets of feature vectors.

    Args:
        real_feats (torch.Tensor): real feature vectors ``[N, D]``.
        gen_feats (torch.Tensor): generated feature vectors ``[N, D]``.

    Returns:
        torch.Tensor: Frechet distance.

    Raises:
        ValueError: if the features do not have shape ``[N, D]``.
    """
    real_feats = real_feats.double()
    gen_feats = gen_feats.double()
    if real_feats.ndimension() > 2 or gen_feats.ndimension() > 2:
        raise ValueError(
            "Features should have (number images, number features) shape"
        )
    if real_feats.shape[0] < 2 or gen_feats.shape[0] < 2:
        raise ValueError(
            "The Frechet distance requires at least two samples per set "
            "(the covariance is undefined for a single sample)"
        )
    return compute_frechet_distance(
        gen_feats.mean(dim=0),
        _covariance(gen_feats),
        real_feats.mean(dim=0),
        _covariance(real_feats),
    )


class MedicalFeatureExtractor(torch.nn.Module):
    """
    Feature extractor for generative evaluation with medical backbones.

    Wraps the RadImageNet and MedicalNet networks from
    ``Project-MONAI/perceptual-models`` (downloaded through torch.hub, the
    same networks used by ``monai.losses.PerceptualLoss``) and exposes their
    raw outputs: pooled feature vectors (for FID/CMMD/KID) and feature maps
    (for spatial FID).

    Every input channel is processed independently, so multi-channel images
    yield one feature set per channel. The RadImageNet backbone is 2D: 3D
    volumes are converted to 2.5D slice representations with
    ``slice_stride`` and at most ``max_slices`` slices.

    Args:
        net_name (str): backbone name. One of ``radimagenet_resnet50``,
            ``medicalnet_resnet10_23datasets`` or
            ``medicalnet_resnet50_23datasets``.
        cache_dir (str, optional): cache directory for the pretrained
            weights (passed to torch.hub). Defaults to None (torch.hub
            default).
        input_range (tuple[float, float]): range of the input intensities.
            Inputs are rescaled to ``[0, 1]`` before the RadImageNet
            preprocessing (BGR conversion and mean subtraction). Defaults to
            ``(-1.0, 1.0)``.
        slice_stride (int, optional): stride used when sampling slices from
            3D volumes with the 2D RadImageNet backbone. Defaults to 1.
        max_slices (int, optional): maximum number of slices sampled from 3D
            volumes with the 2D RadImageNet backbone (evenly spaced).
            Defaults to None (all slices with ``slice_stride``).

    Raises:
        ValueError: if an unsupported backbone name is provided.
    """

    def __init__(
        self,
        net_name: str = "radimagenet_resnet50",
        cache_dir: str | None = None,
        input_range: tuple[float, float] = (-1.0, 1.0),
        slice_stride: int = 1,
        max_slices: int | None = None,
    ) -> None:
        super().__init__()
        if net_name not in HF_MONAI_MODELS:
            raise ValueError(
                f"Unsupported feature extractor '{net_name}'. Must be one "
                f"of: {', '.join(HF_MONAI_MODELS)}."
            )
        if "radimagenet" in net_name:
            self.network_type = "radimagenet"
            wrapper = RadImageNetPerceptualSimilarity(
                net=net_name, verbose=False, cache_dir=cache_dir
            )
        else:
            self.network_type = "medicalnet"
            wrapper = MedicalNetPerceptualSimilarity(
                net=net_name, verbose=False, cache_dir=cache_dir
            )
        self.backbone = wrapper.model
        self.input_range = tuple(input_range)
        self.slice_stride = slice_stride
        self.max_slices = max_slices
        for parameter in self.parameters():
            parameter.requires_grad = False
        self.eval()

    def rescale_to_unit(self, images: torch.Tensor) -> torch.Tensor:
        """
        Rescales images from ``input_range`` to ``[0, 1]``.

        Args:
            images (torch.Tensor): input images.

        Returns:
            torch.Tensor: images in ``[0, 1]``.
        """
        low, high = self.input_range
        images = (images - low) / (high - low)
        return images.clamp(0.0, 1.0)

    def get_slice_indices(self, n_slices: int) -> list[int]:
        """
        Returns the slice indices used for 2.5D feature extraction.

        Args:
            n_slices (int): number of slices in the volume.

        Returns:
            list[int]: slice indices.
        """
        indices = list(range(0, n_slices, self.slice_stride))
        if self.max_slices is not None and len(indices) > self.max_slices:
            positions = np.round(
                np.linspace(0, len(indices) - 1, self.max_slices)
            ).astype(int)
            indices = [indices[position] for position in sorted(set(positions))]
        return indices

    def _radimagenet_2d_maps(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extracts 2D feature maps from a single-channel 2D batch.

        Replicates the channel to 3 channels, reorders from RGB to BGR and
        subtracts the channel means used during RadImageNet training (the
        preprocessing of ``RadImageNetPerceptualSimilarity``).

        Args:
            images (torch.Tensor): images with shape ``[B, 1, H, W]`` in
                ``input_range``.

        Returns:
            torch.Tensor: feature maps with shape ``[B, F, H', W']``.
        """
        images = self.rescale_to_unit(images).repeat(1, 3, 1, 1)
        images = images[:, [2, 1, 0], ...]
        images = subtract_mean(images.clone())
        return self.backbone(images)

    @torch.no_grad()
    def extract_feature_maps(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extracts per-channel feature maps.

        Args:
            images (torch.Tensor): images with shape ``[B, C, H, W]`` (2D)
                or ``[B, C, D, H, W]`` (3D) in ``input_range``.

        Returns:
            torch.Tensor: feature maps with shape ``[B, C, F, H', W']`` for
                2D inputs, ``[B, C, F, S, H', W']`` for 3D inputs with the
                2D RadImageNet backbone (``S`` is the number of sampled
                slices) and ``[B, C, F, D', H', W']`` for 3D inputs with the
                MedicalNet backbone.

        Raises:
            ValueError: if the MedicalNet backbone is used with 2D input or
                the RadImageNet backbone with unsupported shapes.
        """
        if images.ndim == 4:
            if self.network_type == "medicalnet":
                raise ValueError("MedicalNet backbones support 3D images only")
            maps = [
                self._radimagenet_2d_maps(images[:, c : c + 1])
                for c in range(images.shape[1])
            ]
            return torch.stack(maps, dim=1)
        if images.ndim == 5:
            if self.network_type == "radimagenet":
                slice_maps = []
                for s in self.get_slice_indices(images.shape[2]):
                    maps = torch.stack(
                        [
                            self._radimagenet_2d_maps(images[:, c : c + 1, s])
                            for c in range(images.shape[1])
                        ],
                        dim=1,
                    )
                    slice_maps.append(maps)
                return torch.stack(slice_maps, dim=3)
            normalized = medicalnet_intensity_normalisation(images)
            maps = [
                self.backbone(normalized[:, c : c + 1])
                for c in range(images.shape[1])
            ]
            return torch.stack(maps, dim=1)
        raise ValueError(
            f"Expected 4D or 5D images, got shape {list(images.shape)}"
        )

    @torch.no_grad()
    def extract_pooled(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extracts per-channel pooled (global average pooled) features.

        Args:
            images (torch.Tensor): images with shape ``[B, C, H, W]`` (2D)
                or ``[B, C, D, H, W]`` (3D) in ``input_range``.

        Returns:
            torch.Tensor: pooled features with shape ``[B, C, F]``.
        """
        maps = self.extract_feature_maps(images)
        spatial_dims = tuple(range(3, maps.ndim))
        return maps.mean(dim=spatial_dims)


def flatten_spatial_maps(maps: torch.Tensor) -> torch.Tensor:
    """
    Flattens feature maps into per-position feature vectors.

    Args:
        maps (torch.Tensor): feature maps with shape ``[N, F, *spatial]``.

    Returns:
        torch.Tensor: feature vectors with shape
            ``[N * prod(spatial), F]``.
    """
    spatial_dims = tuple(range(2, maps.ndim))
    permutation = (0,) + spatial_dims + (1,)
    maps = maps.permute(*permutation)
    return maps.reshape(-1, maps.shape[-1])


def compute_fid(
    real_feats: torch.Tensor, gen_feats: torch.Tensor
) -> torch.Tensor:
    """
    Computes the Frechet Inception Distance for a single channel.

    Computes the Frechet distance between the Gaussian fits of the pooled
    feature vector distributions (the same computation as
    :func:`monai.metrics.fid.get_fid_score`).

    Args:
        real_feats (torch.Tensor): real feature vectors ``[N, F]``.
        gen_feats (torch.Tensor): generated feature vectors ``[N, F]``.

    Returns:
        torch.Tensor: FID value.
    """
    return compute_frechet_feature_distance(real_feats, gen_feats)


def compute_spatial_fid(
    real_maps: torch.Tensor,
    gen_maps: torch.Tensor,
) -> torch.Tensor:
    """
    Computes the spatial FID for a single channel.

    The Frechet distance is computed on the distribution of per-position
    features: the feature maps are flattened over batch and spatial
    positions into ``[N * prod(spatial), F]`` vectors. Generated feature
    maps are resized to the real feature map resolution if necessary.

    Args:
        real_maps (torch.Tensor): real feature maps ``[N, F, *spatial]``.
        gen_maps (torch.Tensor): generated feature maps ``[N, F, *spatial]``.

    Returns:
        torch.Tensor: spatial FID value.
    """
    if real_maps.shape[2:] != gen_maps.shape[2:]:
        gen_maps = torch.nn.functional.interpolate(
            gen_maps,
            size=real_maps.shape[2:],
            mode=("trilinear" if real_maps.ndim > 4 else "bilinear"),
            align_corners=False,
        )
    real_positions = flatten_spatial_maps(real_maps)
    gen_positions = flatten_spatial_maps(gen_maps)
    return compute_frechet_feature_distance(real_positions, gen_positions)


def _unbiased_rbf_mmd2(
    x: torch.Tensor, y: torch.Tensor, sigma: float
) -> torch.Tensor:
    """
    Computes the unbiased Gaussian RBF kernel MMD^2 estimate between two
    sample batches.

    Args:
        x (torch.Tensor): first sample ``[M, D]``.
        y (torch.Tensor): second sample ``[N, D]``.
        sigma (float): kernel bandwidth.

    Returns:
        torch.Tensor: unbiased MMD^2 estimate.
    """

    def rbf_gram(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        distances = torch.cdist(a, b, p=2) ** 2
        return torch.exp(-distances / (2 * sigma**2))

    m, n = x.shape[0], y.shape[0]
    k_xx = rbf_gram(x, x)
    k_yy = rbf_gram(y, y)
    k_xy = rbf_gram(x, y)
    term_x = (k_xx.sum() - torch.diagonal(k_xx).sum()) / (m * (m - 1))
    term_y = (k_yy.sum() - torch.diagonal(k_yy).sum()) / (n * (n - 1))
    term_xy = k_xy.sum() / (m * n)
    return term_x + term_y - 2 * term_xy


def compute_cmmd(
    real_feats: torch.Tensor,
    gen_feats: torch.Tensor,
    sigma: float | None = None,
    batch_size: int = 32,
    n_batches: int = 100,
    seed: int = 0,
) -> float:
    """
    Computes the CLIP Maximum Mean Discrepancy (CMMD) with medical features.

    Follows the recipe of Jayasumana et al. (2024): an unbiased Gaussian RBF
    kernel MMD^2 estimator computed on random batches and averaged over
    batches. Features are standardized with the statistics of the real set
    before the kernel is evaluated. ``sigma`` defaults to the median
    heuristic on real pairwise distances (the CLIP-specific bandwidth of 10
    does not transfer to other embedding spaces).

    Args:
        real_feats (torch.Tensor): real feature vectors ``[N, D]``.
        gen_feats (torch.Tensor): generated feature vectors ``[N, D]``.
        sigma (float, optional): kernel bandwidth. Defaults to None (median
            heuristic on the real set).
        batch_size (int, optional): batch size for the estimator.
            Defaults to 32.
        n_batches (int, optional): number of batches to average over.
            Defaults to 100.
        seed (int, optional): random seed. Defaults to 0.

    Returns:
        float: CMMD value.

    Raises:
        ValueError: if either feature set has fewer than two samples.
    """
    if real_feats.shape[0] < 2 or gen_feats.shape[0] < 2:
        raise ValueError("CMMD requires at least two samples per set")
    real_feats = real_feats.double()
    gen_feats = gen_feats.double()
    mean = real_feats.mean(dim=0, keepdim=True)
    std = real_feats.std(dim=0, keepdim=True).clamp(min=1.0e-8)
    real_feats = (real_feats - mean) / std
    gen_feats = (gen_feats - mean) / std
    if sigma is None:
        n_reference = min(real_feats.shape[0], 1000)
        reference = real_feats[
            torch.randperm(real_feats.shape[0])[:n_reference]
        ]
        distances = torch.cdist(reference, reference, p=2)
        distances = distances[~torch.eye(distances.shape[0], dtype=torch.bool)]
        sigma = distances.median().item()
    batch_size = min(batch_size, real_feats.shape[0], gen_feats.shape[0])
    generator = torch.Generator().manual_seed(seed)
    mmds = []
    for _ in range(n_batches):
        real_idx = torch.randperm(real_feats.shape[0], generator=generator)[
            :batch_size
        ]
        gen_idx = torch.randperm(gen_feats.shape[0], generator=generator)[
            :batch_size
        ]
        mmds.append(
            _unbiased_rbf_mmd2(
                real_feats[real_idx], gen_feats[gen_idx], sigma
            ).item()
        )
    return float(np.mean(mmds))


def _polynomial_kernel_mmd3(
    x: torch.Tensor, y: torch.Tensor, dimension: int
) -> torch.Tensor:
    """
    Computes the unbiased polynomial kernel MMD^3 estimate (used by KID).

    Args:
        x (torch.Tensor): first sample ``[M, D]``.
        y (torch.Tensor): second sample ``[N, D]``.
        dimension (int): feature dimension used to scale the kernel.

    Returns:
        torch.Tensor: unbiased MMD^3 estimate.
    """

    def kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (a @ b.t() / dimension + 1.0) ** 3

    m, n = x.shape[0], y.shape[0]
    k_xx = kernel(x, x)
    k_yy = kernel(y, y)
    k_xy = kernel(x, y)
    term_x = (k_xx.sum() - torch.diagonal(k_xx).sum()) / (m * (m - 1))
    term_y = (k_yy.sum() - torch.diagonal(k_yy).sum()) / (n * (n - 1))
    term_xy = k_xy.mean()
    return term_x + term_y - 2 * term_xy


def compute_kid(
    real_feats: torch.Tensor,
    gen_feats: torch.Tensor,
    n_subsets: int = 100,
    subset_size: int | None = None,
    seed: int = 0,
) -> tuple[float, float]:
    """
    Computes the Kernel Inception Distance (KID) with medical features.

    The KID uses the same polynomial-kernel MMD estimator as the original
    formulation but on medical embeddings. Unlike the FID, it is unbiased
    and sensible even with a small number of samples.

    Args:
        real_feats (torch.Tensor): real feature vectors ``[N, D]``.
        gen_feats (torch.Tensor): generated feature vectors ``[N, D]``.
        n_subsets (int, optional): number of random subsets to average
            over. Defaults to 100.
        subset_size (int, optional): size of each subset. Defaults to None
            (uses ``min(N_real, N_gen, 1000)``).
        seed (int, optional): random seed. Defaults to 0.

    Returns:
        tuple[float, float]: mean and standard deviation of the KID over
            subsets.

    Raises:
        ValueError: if either feature set is empty.
    """
    if real_feats.shape[0] < 2 or gen_feats.shape[0] < 2:
        raise ValueError("KID requires at least two samples per set")
    real_feats = real_feats.double()
    gen_feats = gen_feats.double()
    dimension = real_feats.shape[1]
    if subset_size is None:
        subset_size = min(
            real_feats.shape[0], gen_feats.shape[0], 1000, dimension + 2
        )
    generator = torch.Generator().manual_seed(seed)
    kids = []
    for _ in range(n_subsets):
        real_idx = torch.randperm(real_feats.shape[0], generator=generator)
        gen_idx = torch.randperm(gen_feats.shape[0], generator=generator)
        kids.append(
            _polynomial_kernel_mmd3(
                real_feats[real_idx[:subset_size]],
                gen_feats[gen_idx[:subset_size]],
                dimension,
            ).item()
        )
    return float(np.mean(kids)), float(np.std(kids))


def compute_memorization_metrics(
    train_feats: torch.Tensor,
    heldout_feats: torch.Tensor,
    gen_feats: torch.Tensor,
    copy_percentile: float = 5.0,
) -> dict[str, float]:
    """
    Estimates whether a generative model recapitulates training samples.

    For every generated sample the distances to the nearest training
    sample and to the nearest held-out (unseen) real sample are computed in
    feature space. Generated samples that are much closer to specific
    training samples than unrelated real data are to each other indicate
    memorization.

    Returns:
        - ``memorization_ratio_median``: median over generated samples of
          ``d_heldout / d_train``. Values close to 1 indicate genuine
          generation (generated samples are as close to the training data
          as unrelated real data is); values much larger than 1 indicate
          memorization (generated samples sit almost exactly on top of
          specific training samples).
        - ``memorization_ratio_iqr``: interquartile range of the same
          ratios.
        - ``copy_fraction``: fraction of generated samples whose distance
          to the training set is below the ``copy_percentile``-th
          percentile of held-out nearest-neighbour distances (i.e. closer
          to training samples than real samples ever get to each other).
        - ``train_coverage``: fraction of training samples that have a
          generated sample within the distance of their nearest
          leave-one-out real neighbour (distinguishes interpolating the
          whole manifold from memorizing a subset).

    Args:
        train_feats (torch.Tensor): training feature vectors ``[N, D]``.
        heldout_feats (torch.Tensor): held-out real feature vectors
            ``[N, D]``.
        gen_feats (torch.Tensor): generated feature vectors ``[N, D]``.
        copy_percentile (float, optional): percentile of held-out
            nearest-neighbour distances used as the copy threshold.
            Defaults to 5.0.

    Returns:
        dict[str, float]: memorization metrics.

    Raises:
        ValueError: if any feature set is empty.
    """
    if (
        train_feats.shape[0] < 2
        or heldout_feats.shape[0] < 1
        or gen_feats.shape[0] < 1
    ):
        raise ValueError(
            "Memorization metrics require at least two training samples, "
            "one held-out sample and one generated sample"
        )
    train_feats = train_feats.double().numpy()
    heldout_feats = heldout_feats.double().numpy()
    gen_feats = gen_feats.double().numpy()
    d_train = cKDTree(train_feats).query(gen_feats, k=1)[0]
    d_heldout = cKDTree(heldout_feats).query(gen_feats, k=1)[0]
    eps = 1.0e-6
    ratios = d_heldout / np.maximum(d_train, eps)
    threshold = np.percentile(d_heldout, copy_percentile)
    copy_fraction = float(np.mean(d_train <= threshold))
    tree = cKDTree(train_feats)
    d_train_loo = tree.query(train_feats, k=2)[0][:, 1]
    d_gen_to_train = cKDTree(gen_feats).query(train_feats, k=1)[0]
    train_coverage = float(np.mean(d_gen_to_train < d_train_loo))
    return {
        "memorization_ratio_median": float(np.median(ratios)),
        "memorization_ratio_iqr": float(
            np.percentile(ratios, 75) - np.percentile(ratios, 25)
        ),
        "copy_fraction": copy_fraction,
        "train_coverage": train_coverage,
    }


def write_metrics_rows(
    output_file: Any, results: dict[str, Any], prefix: str = ""
) -> None:
    """
    Writes metric rows to the metrics CSV file.

    Every metric is written once per channel (``{name}_ch{c}``) and once
    as an average over channels (``{name}_mean``).

    Args:
        output_file (Any): file object open for writing.
        results (dict[str, Any]): mapping from metric name to a list of
            per-channel values (or a scalar).
        prefix (str, optional): prefix for the metric names. Defaults to
            "".
    """
    for name, values in results.items():
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().item()
        if isinstance(values, (int, float)):
            output_file.write(f"{prefix}{name},{values}\n")
            continue
        for channel, value in enumerate(values):
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().item()
            output_file.write(f"{prefix}{name}_ch{channel},{value}\n")
        finite_values = [
            v.detach().cpu().item() if isinstance(v, torch.Tensor) else v
            for v in values
            if v is not None
        ]
        if len(finite_values) > 0:
            output_file.write(f"{prefix}{name}_mean,{np.mean(finite_values)}\n")


def to_channelwise_dict(values: Any) -> dict[str, float | None]:
    """
    Converts a per-channel metric list to a JSON-friendly dictionary.

    Args:
        values (Any): list of per-channel values (or a scalar).

    Returns:
        dict[str, float | None]: dictionary with ``ch{c}`` entries for
        every channel and a ``mean`` entry with the average over the
        channels with a value (None if no value is available).
    """
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().item()
    if isinstance(values, (int, float)):
        values = [values]
    output: dict[str, float | None] = {}
    for channel, value in enumerate(values):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().item()
        output[f"ch{channel}"] = None if value is None else float(value)
    finite_values = [value for value in values if value is not None]
    output["mean"] = (
        float(np.mean(finite_values)) if len(finite_values) > 0 else None
    )
    return output


class FeatureAccumulator:
    """
    Accumulates per-channel features (pooled and, optionally, feature
    maps) across batches.
    """

    def __init__(self, store_maps: bool = False) -> None:
        """
        Args:
            store_maps (bool, optional): whether to store feature maps for
                the spatial FID. Defaults to False.
        """
        self.pooled: list[torch.Tensor] = []
        self.maps: list[torch.Tensor] | None = [] if store_maps else None

    def add(self, images: torch.Tensor, extractor: torch.nn.Module) -> None:
        """
        Extracts and accumulates features for a batch of images.

        The feature maps are computed once and pooled for the pooled
        features (a second backbone pass would double the feature
        extraction cost). Images are moved to the device of the
        extractor.

        Args:
            images (torch.Tensor): images ``[B, C, *spatial]``.
            extractor (torch.nn.Module): feature extractor.
        """
        try:
            device = next(extractor.parameters()).device
        except StopIteration:
            # extractors without parameters (e.g. mock extractors)
            device = next(extractor.buffers(), torch.empty(0)).device
        maps = extractor.extract_feature_maps(images.to(device))
        spatial_dims = tuple(range(3, maps.ndim))
        self.pooled.append(maps.mean(dim=spatial_dims).cpu())
        if self.maps is not None:
            self.maps.append(maps.cpu())
        del maps

    def get_pooled(self, channel: int) -> torch.Tensor:
        """
        Returns the pooled features of a channel.

        Args:
            channel (int): channel index.

        Returns:
            torch.Tensor: pooled features ``[N, F]``.
        """
        return torch.cat([p[:, channel] for p in self.pooled], dim=0)

    def get_maps(self, channel: int) -> torch.Tensor:
        """
        Returns the feature maps of a channel.

        Args:
            channel (int): channel index.

        Returns:
            torch.Tensor: feature maps ``[N, F, *spatial]``.

        Raises:
            ValueError: if feature maps were not stored.
        """
        if self.maps is None:
            raise ValueError("Feature maps were not stored")
        return torch.cat([m[:, channel] for m in self.maps], dim=0)

    def count(self) -> int:
        """
        Returns the number of accumulated images.

        Returns:
            int: number of images.
        """
        return sum(p.shape[0] for p in self.pooled)


class ReconstructionMetrics:
    """
    Per-channel reconstruction metrics for paired images.

    Computes MSE, PSNR, SSIM, MS-SSIM and LPIPS between reconstructions
    and their reference images. Metrics are computed per image and per
    channel: every sample passed to ``update`` contributes one value per
    metric/channel, which is stored for per-image reporting
    (:meth:`compute_per_image`) and averaged globally (:meth:`compute`).
    Images are expected in ``[-1, 1]``
    (``data_range=2.0``, the convention of ``GenerationTransforms``).

    MSE, PSNR, SSIM and MS-SSIM use the implementations of
    ``monai.metrics.regression``. LPIPS uses
    :class:`monai.losses.PerceptualLoss`; if the LPIPS weights cannot be
    downloaded the metric is disabled and reported as NaN.

    Args:
        metric_names (list[str]): metrics to compute. Any subset of
            ``["mse", "psnr", "ssim", "ms_ssim", "lpips"]``.
        spatial_dims (int): spatial dimensions of the data (2 or 3).
        ms_ssim_kwargs (dict, optional): additional keyword arguments for
            :class:`monai.metrics.MultiScaleSSIMMetric` (e.g. smaller
            ``kernel_size`` or ``weights`` for small images). Defaults to
            None (monai defaults).
        lpips_kwargs (dict, optional): additional keyword arguments for
            :class:`monai.losses.PerceptualLoss`. Defaults to None.

    Raises:
        ValueError: if an unsupported metric name is provided.
    """

    def __init__(
        self,
        metric_names: list[str]
        | tuple[str, ...] = (
            "mse",
            "psnr",
            "ssim",
            "ms_ssim",
            "lpips",
        ),
        spatial_dims: int = 3,
        ms_ssim_kwargs: dict | None = None,
        lpips_kwargs: dict | None = None,
    ) -> None:
        for name in metric_names:
            if name not in SUPPORTED_RECONSTRUCTION_METRICS:
                raise ValueError(
                    f"Unsupported reconstruction metric '{name}'. Must be "
                    f"one of: {', '.join(SUPPORTED_RECONSTRUCTION_METRICS)}."
                )
        self.metric_names = list(metric_names)
        self.spatial_dims = spatial_dims
        self.ms_ssim_kwargs = ms_ssim_kwargs or {}
        self.lpips_kwargs = lpips_kwargs or {}
        # Metrics are instantiated per channel on first use (the number of
        # channels is only known when the first batch arrives).
        self._metrics: dict[tuple[str, int], torch.nn.Module] = {}
        self._lpips: PerceptualLoss | None | str = (
            "pending" if "lpips" in self.metric_names else None
        )
        # per-sample metric values: {name: {channel: [value, ...]}}
        self._per_sample: dict[str, dict[int, list[float]]] = {}
        # per-image metric values: {key: {name: [per-channel values]}}
        self._per_image: dict[str, dict[str, list[float | None]]] = {}
        self._n_seen = 0

    def _get_metric(self, name: str, channel: int) -> torch.nn.Module:
        """
        Returns (and lazily instantiates) the metric for a channel.

        The metric operates on the device of the input tensors.

        Args:
            name (str): metric name.
            channel (int): channel index.

        Returns:
            torch.nn.Module: the metric instance.
        """
        key = (name, channel)
        if key not in self._metrics:
            if name == "mse":
                metric = MSEMetric(reduction="mean")
            elif name == "psnr":
                metric = PSNRMetric(max_val=DATA_RANGE, reduction="mean")
            elif name == "ssim":
                metric = SSIMMetric(
                    spatial_dims=self.spatial_dims,
                    data_range=DATA_RANGE,
                    kernel_sigma=1.5,
                    reduction="mean",
                )
            elif name == "ms_ssim":
                metric = MultiScaleSSIMMetric(
                    spatial_dims=self.spatial_dims,
                    data_range=DATA_RANGE,
                    reduction="mean",
                    **self.ms_ssim_kwargs,
                )
            else:
                raise ValueError(f"Unsupported metric '{name}'")
            self._metrics[key] = metric
        return self._metrics[key]

    def _get_lpips(self, device: str = "cpu") -> PerceptualLoss | None:
        """
        Instantiates (once) the LPIPS perceptual loss.

        Args:
            device (str, optional): device where the loss is placed.
                Defaults to "cpu".

        Returns:
            PerceptualLoss | None: the loss, or None if it could not be
                instantiated.
        """
        if self._lpips == "pending":
            try:
                self._lpips = PerceptualLoss(
                    spatial_dims=self.spatial_dims,
                    network_type="alex",
                    is_fake_3d=True,
                    fake_3d_ratio=0.5,
                    **self.lpips_kwargs,
                ).to(device)
            except Exception:
                self._lpips = None
        return self._lpips

    def update(
        self,
        y_pred: torch.Tensor,
        y: torch.Tensor,
        device: str = "cpu",
        keys: list[str] | None = None,
    ) -> None:
        """
        Computes and stores the metrics for every image of a batch.

        One value per metric/channel/image is stored, so the metrics can
        be reported per image (``compute_per_image``) and globally
        (``compute``). The metrics are computed on ``device`` (use the
        GPU when available: LPIPS and SSIM are expensive on CPU).

        Args:
            y_pred (torch.Tensor): reconstructions ``[B, C, *spatial]``.
            y (torch.Tensor): reference images ``[B, C, *spatial]``.
            device (str, optional): device used for the metric
                computation. Defaults to "cpu".
            keys (list[str], optional): image identifiers (one per
                batch element, e.g. the dataset record keys). Defaults
                to None (uses sequential ``sample_{i}`` identifiers).

        Raises:
            ValueError: if the shapes do not match or the number of keys
                does not match the batch size.
        """
        if y_pred.shape != y.shape:
            raise ValueError(
                f"Shape mismatch: {list(y_pred.shape)} vs {list(y.shape)}"
            )
        if y_pred.ndim - 2 != self.spatial_dims:
            raise ValueError(
                f"Expected {self.spatial_dims} spatial dimensions, got "
                f"{y_pred.ndim - 2}"
            )
        y_pred = y_pred.detach()
        y = y.detach()
        if device != "cpu":
            y_pred = y_pred.to(device)
            y = y.to(device)
        batch_size = y_pred.shape[0]
        n_channels = y.shape[1]
        if keys is None:
            keys = [
                f"sample_{i}"
                for i in range(self._n_seen, self._n_seen + batch_size)
            ]
        keys = [str(key) for key in keys]
        if len(keys) != batch_size:
            raise ValueError(f"Expected {batch_size} keys, got {len(keys)}")
        self._n_seen += batch_size
        for sample in range(batch_size):
            sample_pred = y_pred[sample : sample + 1]
            sample_ref = y[sample : sample + 1]
            image_metrics: dict[str, list[float | None]] = {}
            for name in self.metric_names:
                channel_values: list[float | None] = []
                if name == "lpips":
                    lpips = self._get_lpips(device)
                    if lpips is not None:
                        lpips = lpips.to(device)
                    for channel in range(n_channels):
                        if lpips is None:
                            channel_values.append(None)
                            continue
                        value = lpips(
                            sample_pred[:, channel : channel + 1],
                            sample_ref[:, channel : channel + 1],
                        )
                        channel_values.append(float(value.mean()))
                else:
                    for channel in range(n_channels):
                        metric = self._get_metric(name, channel)
                        metric(
                            sample_pred[:, channel : channel + 1],
                            sample_ref[:, channel : channel + 1],
                        )
                        value = float(metric.aggregate())
                        metric.reset()
                        channel_values.append(value)
                image_metrics[name] = channel_values
                per_sample = self._per_sample.setdefault(name, {})
                for channel, value in enumerate(channel_values):
                    if value is not None:
                        per_sample.setdefault(channel, []).append(value)
            self._per_image[keys[sample]] = image_metrics

    def compute(self) -> dict[str, list[float | None]]:
        """
        Aggregates the accumulated metrics (average over all images).

        Returns:
            dict[str, list[float | None]]: mapping from metric name to the
                list of per-channel values. LPIPS entries are None if the
                metric could not be instantiated.
        """
        results: dict[str, list[float | None]] = {}
        for name in self.metric_names:
            per_sample = self._per_sample.get(name, {})
            channels = sorted(per_sample)
            values = [float(np.mean(per_sample[c])) for c in channels]
            results[name] = values or [None]
        return results

    def compute_per_image(
        self,
    ) -> dict[str, dict[str, list[float | None]]]:
        """
        Returns the per-image metrics.

        Returns:
            dict[str, dict[str, list[float | None]]]: mapping from image
                key to a mapping from metric name to the list of
                per-channel values.
        """
        return {
            key: {name: list(values) for name, values in image_metrics.items()}
            for key, image_metrics in self._per_image.items()
        }
