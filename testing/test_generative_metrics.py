import os
import sys

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from adell_mri.modules.generative_metrics import (
    FeatureAccumulator,
    MedicalFeatureExtractor,
    ReconstructionMetrics,
    compute_cmmd,
    compute_fid,
    compute_kid,
    compute_memorization_metrics,
    compute_spatial_fid,
    flatten_spatial_maps,
)

FEATURE_DIM = 8


class MockFeatureExtractor(torch.nn.Module):
    """
    Deterministic stand-in for :class:`MedicalFeatureExtractor` used in
    tests. Each input channel is pooled to a small spatial grid and
    expanded to ``feature_dim`` pseudo-feature channels with fixed
    scalings, mimicking the per-channel interface of the real extractor.
    """

    def __init__(
        self,
        feature_dim: int = FEATURE_DIM,
        grid_size: int = 2,
        input_range: tuple[float, float] = (-1.0, 1.0),
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.grid_size = grid_size
        self.input_range = input_range
        self.register_buffer("weights", torch.linspace(0.5, 2.0, feature_dim))

    def extract_feature_maps(self, images: torch.Tensor) -> torch.Tensor:
        spatial_dims = images.ndim - 2
        pool = (
            F.adaptive_avg_pool2d
            if spatial_dims == 2
            else F.adaptive_avg_pool3d
        )
        maps = pool(images, [self.grid_size] * spatial_dims)
        weights_shape = [1, self.feature_dim] + [1] * (spatial_dims + 1)
        weights = self.weights.view(*weights_shape)
        # [B, F, C, *grid] -> [B, C, F, *grid]
        maps = (maps.unsqueeze(1) * weights).permute(
            0, 2, 1, *range(3, 3 + spatial_dims)
        )
        return maps.contiguous()

    def extract_pooled(self, images: torch.Tensor) -> torch.Tensor:
        maps = self.extract_feature_maps(images)
        return maps.flatten(3).mean(-1)


def make_features(
    n: int, dimension: int, seed: int, shift: float = 0.0
) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    features = rng.normal(0.0, 1.0, size=(n, dimension))
    if shift != 0.0:
        features = features + shift
    return torch.from_numpy(features).double()


@pytest.mark.parametrize("dimension", [16, 64])
def test_fid_identical_distributions_is_small(dimension):
    features = make_features(50, dimension, seed=0)
    assert abs(float(compute_fid(features, features))) < 1.0e-6


def test_fid_increases_with_distribution_shift():
    rng = np.random.default_rng(0)
    features = torch.from_numpy(rng.normal(0, 1, size=(50, 16))).double()
    fid_same = float(compute_fid(features, features + 0.1))
    fid_far = float(compute_fid(features, features + 5.0))
    assert fid_same < fid_far
    assert fid_same > 0.0


def test_spatial_fid_identical_maps_is_small():
    maps = torch.rand(10, 4, 3, 3, generator=torch.Generator().manual_seed(0))
    assert abs(float(compute_spatial_fid(maps, maps))) < 1.0e-6


def test_spatial_fid_detects_distribution_shift():
    gen = torch.Generator().manual_seed(0)
    maps = torch.rand(10, 4, 3, 3, generator=gen)
    shifted = maps + 1.0
    assert float(compute_spatial_fid(maps, shifted)) > 1.0e-3


def test_spatial_fid_resizes_mismatched_maps():
    gen = torch.Generator().manual_seed(0)
    real_maps = torch.rand(10, 4, 3, 3, generator=gen)
    gen_maps = torch.rand(10, 4, 4, 4, generator=gen)
    value = float(compute_spatial_fid(real_maps, gen_maps))
    assert np.isfinite(value)


def test_flatten_spatial_maps():
    maps = torch.rand(4, 8, 3, 2)
    flattened = flatten_spatial_maps(maps)
    assert flattened.shape == (4 * 3 * 2, 8)


def test_cmmd_identical_distributions_is_small():
    # disjoint samples from the same distribution (the estimator has a
    # finite-set overlap bias when both batches contain the same points)
    real = make_features(60, 32, seed=0)
    gen = make_features(60, 32, seed=1)
    value = compute_cmmd(real, gen, n_batches=100)
    assert abs(value) < 0.01


def test_cmmd_increases_with_distribution_shift():
    real = make_features(60, 32, seed=0)
    shifted = make_features(60, 32, seed=1, shift=3.0)
    same = abs(compute_cmmd(real, make_features(60, 32, seed=2), n_batches=20))
    assert compute_cmmd(real, shifted, n_batches=20) > max(0.1, 10 * same)


def test_cmmd_requires_two_samples():
    features = make_features(1, 8, seed=0)
    with pytest.raises(ValueError):
        compute_cmmd(features, features)


def test_kid_identical_distributions_is_small():
    real = make_features(80, 32, seed=0)
    gen = make_features(80, 32, seed=1)
    mean, _ = compute_kid(real, gen, n_subsets=100)
    assert abs(mean) < 0.01


def test_kid_increases_with_distribution_shift():
    real = make_features(80, 32, seed=0)
    shifted = make_features(80, 32, seed=1, shift=3.0)
    mean, _ = compute_kid(real, shifted, n_subsets=20)
    assert mean > 0.01


def test_kid_returns_finite_mean_and_std():
    real = make_features(40, 16, seed=0)
    gen = make_features(40, 16, seed=1)
    mean, std = compute_kid(real, gen, n_subsets=10)
    assert np.isfinite(mean)
    assert std >= 0.0


def test_memorization_metrics_detect_copies():
    train = make_features(100, 16, seed=0)
    heldout = make_features(50, 16, seed=1)
    # generated samples are exact copies of training samples
    generated = train[:20]
    metrics = compute_memorization_metrics(train, heldout, generated)
    assert metrics["copy_fraction"] > 0.9
    # exact copies sit on top of training samples (d_train -> 0) while the
    # distance to held-out data stays typical, so the ratio explodes
    assert metrics["memorization_ratio_median"] > 100.0


def test_memorization_metrics_detect_novel_samples():
    train = make_features(200, 16, seed=0)
    heldout = make_features(100, 16, seed=1)
    # generated samples follow the same broad distribution
    generated = make_features(100, 16, seed=2)
    metrics = compute_memorization_metrics(train, heldout, generated)
    assert metrics["memorization_ratio_median"] > 0.25
    assert metrics["copy_fraction"] < 0.25
    assert metrics["train_coverage"] >= 0.0


def test_memorization_metrics_keys():
    train = make_features(50, 8, seed=0)
    heldout = make_features(20, 8, seed=1)
    generated = make_features(20, 8, seed=2)
    metrics = compute_memorization_metrics(train, heldout, generated)
    assert set(metrics.keys()) == {
        "memorization_ratio_median",
        "memorization_ratio_iqr",
        "copy_fraction",
        "train_coverage",
    }


@pytest.mark.parametrize("spatial_dims", [2, 3])
def test_feature_accumulator_per_channel(spatial_dims):
    shape = [3, 2] + [8] * spatial_dims
    images = torch.rand(*shape, generator=torch.Generator().manual_seed(0))
    accumulator = FeatureAccumulator(store_maps=True)
    accumulator.add(images[:1], MockFeatureExtractor())
    accumulator.add(images[1:], MockFeatureExtractor())
    assert accumulator.count() == 3
    pooled = accumulator.get_pooled(1)
    assert pooled.shape == (3, FEATURE_DIM)
    maps = accumulator.get_maps(1)
    expected_spatial = [2] * spatial_dims
    assert list(maps.shape) == [3, FEATURE_DIM, *expected_spatial]


def test_feature_accumulator_maps_not_stored():
    accumulator = FeatureAccumulator(store_maps=False)
    images = torch.rand(1, 2, 8, 8)
    accumulator.add(images, MockFeatureExtractor())
    with pytest.raises(ValueError):
        accumulator.get_maps(0)


@pytest.mark.parametrize("spatial_dims", [2, 3])
def test_reconstruction_metrics_identical_images(spatial_dims):
    torch.manual_seed(0)
    images = torch.rand(2, 3, *[16] * spatial_dims) * 2.0 - 1.0
    metrics = ReconstructionMetrics(
        metric_names=["mse", "psnr", "ssim"],
        spatial_dims=spatial_dims,
    )
    metrics.update(images, images)
    results = metrics.compute()
    assert results["mse"][0] == pytest.approx(0.0, abs=1.0e-6)
    assert results["psnr"][0] > 50.0
    assert results["ssim"][0] == pytest.approx(1.0, abs=1.0e-3)
    assert len(results["mse"]) == 3


@pytest.mark.parametrize("spatial_dims", [2, 3])
def test_reconstruction_metrics_detect_differences(spatial_dims):
    torch.manual_seed(0)
    reference = torch.rand(2, 2, *[16] * spatial_dims) * 2.0 - 1.0
    reconstruction = reference * 0.5
    metrics = ReconstructionMetrics(
        metric_names=["mse", "psnr", "ssim"],
        spatial_dims=spatial_dims,
    )
    metrics.update(reconstruction, reference)
    results = metrics.compute()
    assert results["mse"][0] > 0.0
    assert results["psnr"][0] < 50.0
    assert results["ssim"][0] < 1.0
    # per-channel results are independent
    assert len(results["mse"]) == 2


def test_reconstruction_metrics_rejects_shape_mismatch():
    images = torch.rand(2, 1, 16, 16)
    metrics = ReconstructionMetrics(metric_names=["mse"], spatial_dims=2)
    with pytest.raises(ValueError):
        metrics.update(images, images[:, :, :, :-1])


def test_reconstruction_metrics_rejects_unknown_metric():
    with pytest.raises(ValueError):
        ReconstructionMetrics(metric_names=["made_up"])


@pytest.mark.parametrize("spatial_dims", [2, 3])
def test_reconstruction_metrics_per_image(spatial_dims):
    torch.manual_seed(0)
    # both samples share the same (reference, reconstruction) pair
    reference = (torch.rand(1, 2, *[16] * spatial_dims) * 2.0 - 1.0).repeat(
        2, *([1] * (spatial_dims + 1))
    )
    reconstruction = reference * 0.5
    metrics = ReconstructionMetrics(
        metric_names=["mse", "psnr"], spatial_dims=spatial_dims
    )
    metrics.update(reconstruction, reference, keys=["a", "b"])
    per_image = metrics.compute_per_image()
    assert sorted(per_image.keys()) == ["a", "b"]
    # identical (reconstruction, reference) pairs yield identical values
    assert per_image["a"]["mse"] == per_image["b"]["mse"]
    assert per_image["a"]["psnr"] == per_image["b"]["psnr"]
    # the global average matches the per-image values
    results = metrics.compute()
    assert results["mse"][0] == pytest.approx(
        np.mean([per_image["a"]["mse"][0], per_image["b"]["mse"][0]])
    )
    # different images get different values
    reconstruction_half = torch.stack(
        [reconstruction[0] * 0.5, reconstruction[1]], dim=0
    )
    metrics = ReconstructionMetrics(
        metric_names=["mse"], spatial_dims=spatial_dims
    )
    metrics.update(reconstruction_half, reference, keys=["a", "b"])
    per_image = metrics.compute_per_image()
    assert per_image["a"]["mse"][0] > per_image["b"]["mse"][0]


def test_reconstruction_metrics_rejects_key_mismatch():
    images = torch.rand(2, 1, 16, 16)
    metrics = ReconstructionMetrics(metric_names=["mse"], spatial_dims=2)
    with pytest.raises(ValueError):
        metrics.update(images, images, keys=["only_one_key"])


def test_reconstruction_metrics_default_keys_are_sequential():
    images = torch.rand(2, 1, 16, 16)
    metrics = ReconstructionMetrics(metric_names=["mse"], spatial_dims=2)
    metrics.update(images, images)
    metrics.update(images, images)
    per_image = metrics.compute_per_image()
    assert sorted(per_image.keys()) == [
        "sample_0",
        "sample_1",
        "sample_2",
        "sample_3",
    ]


@pytest.mark.parametrize("spatial_dims", [2, 3])
def test_reconstruction_metrics_ms_ssim(spatial_dims):
    torch.manual_seed(0)
    size = [32] * spatial_dims
    images = torch.rand(1, 1, *size) * 2.0 - 1.0
    metrics = ReconstructionMetrics(
        metric_names=["ms_ssim"],
        spatial_dims=spatial_dims,
        # three scales so the coarsest scale (8 voxels/pixels) still fits
        # the kernel
        ms_ssim_kwargs={"kernel_size": 5, "weights": (0.0448, 0.2856, 0.6696)},
    )
    metrics.update(images, images)
    results = metrics.compute()
    assert results["ms_ssim"][0] == pytest.approx(1.0, abs=1.0e-3)


def test_feature_extractor_rejects_unknown_network():
    with pytest.raises(ValueError):
        MedicalFeatureExtractor(net_name="made_up_net")


@pytest.mark.slow
def test_radimagenet_feature_extractor():
    """
    Tests the RadImageNet backbone. Requires the pretrained weights; the
    test is skipped when they cannot be downloaded.
    """
    import tempfile

    try:
        with tempfile.TemporaryDirectory() as cache_dir:
            extractor = MedicalFeatureExtractor(
                net_name="radimagenet_resnet50",
                cache_dir=cache_dir,
            )
    except Exception:
        pytest.skip("RadImageNet weights are not available")
    torch.manual_seed(0)
    images_2d = torch.rand(2, 2, 64, 64) * 2.0 - 1.0
    pooled = extractor.extract_pooled(images_2d)
    assert pooled.shape == (2, 2, 2048)
    maps = extractor.extract_feature_maps(images_2d)
    assert maps.shape[0] == 2 and maps.shape[1] == 2
    # different channels yield different features (per-channel processing)
    assert not torch.allclose(pooled[:, 0], pooled[:, 1])
    # determinism
    assert torch.allclose(
        extractor.extract_pooled(images_2d), pooled, atol=1.0e-5
    )
    # 3D volumes are converted to slices
    volumes = torch.rand(1, 1, 16, 32, 32) * 2.0 - 1.0
    volume_maps = extractor.extract_feature_maps(volumes)
    assert volume_maps.ndim == 6
    assert volume_maps.shape[1] == 1
