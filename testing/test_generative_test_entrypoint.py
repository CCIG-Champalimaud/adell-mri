import json
import os
import sys

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import nibabel as nib
import numpy as np
import pytest
import SimpleITK as sitk
import yaml
from test_generative_metrics import MockFeatureExtractor

from adell_mri.entrypoints.generative.generate import main as generate_main
from adell_mri.entrypoints.generative.test import main as run_test
from adell_mri.entrypoints.generative.train_3d import main as train_main

AE_CONFIG = {
    "model": {
        "spatial_dims": 3,
        "in_channels": 1,
        "out_channels": 1,
        "num_channels": [8, 16],
        "num_res_blocks": 1,
        "attention_levels": [False, False],
        "norm_num_groups": 8,
        "latent_channels": 3,
        "is_variational": False,
        "strides": [2, 1],
    },
    "losses": {
        "weights": {
            "rec": 1.0,
            "kl": 1.0e-7,
            "perceptual": 0.0,
            "adversarial": 0.0,
        },
        "rec_loss": "l1",
    },
    "optimizer": {"learning_rate": 1.0e-4},
    "batch_size": 2,
}

LDM_CONFIG = {
    "spatial_dims": 3,
    "in_channels": 3,
    "out_channels": 3,
    "num_channels": [8, 16],
    "num_res_blocks": 1,
    "attention_levels": [False, False],
    "norm_num_groups": 8,
    "with_conditioning": False,
    "cross_attention_dim": None,
    "latent_std_decay": 0.9,
    "min_snr_gamma": 3.0,
    "scheduler": {"prediction_type": "epsilon", "clip_sample": True},
    "diffusion_steps": 4,
    "reconstruction_loss": "l1",
    "reconstruction_every_n_epochs": 1,
    "reconstruction_max_batches": 1,
    "reconstruction_timestep": 2,
    "batch_size": 2,
    "learning_rate": 1.0e-3,
    "ae": AE_CONFIG,
}

TRAIN_IDS = ["case_0", "case_1", "case_2", "case_3"]
TEST_IDS = ["case_4", "case_5"]
N_CASES = 6

GAN_CONFIG = {
    "generator": {
        "num_channels": [8, 16],
        "num_res_blocks": 1,
        "attention_levels": [False, False],
        "norm_num_groups": 8,
    },
    "discriminator": {
        "structure": [[8, 8, 3, 2], [16, 16, 3, 2]],
    },
    "batch_size": 2,
    "learning_rate": 1.0e-4,
}


@pytest.fixture
def dataset(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    records = {}
    rng = np.random.default_rng(0)
    for i in range(N_CASES):
        path = images / f"case_{i}.nii.gz"
        array = rng.random((16, 16, 16)).astype(np.float32)
        nib.save(nib.Nifti1Image(array, np.eye(4)), str(path))
        records[f"case_{i}"] = {"t1": str(path)}
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(json.dumps(records))
    ae_path = tmp_path / "ae.yaml"
    ae_path.write_text(yaml.safe_dump(AE_CONFIG))
    ldm_path = tmp_path / "ldm.yaml"
    ldm_path.write_text(yaml.safe_dump(LDM_CONFIG))
    gan_path = tmp_path / "gan.yaml"
    gan_path.write_text(yaml.safe_dump(GAN_CONFIG))
    return {
        "dataset": str(dataset_path),
        "images": str(images),
        "ae_config": str(ae_path),
        "ldm_config": str(ldm_path),
        "gan_config": str(gan_path),
        "root": str(tmp_path),
    }


def read_metrics(metric_path):
    """Reads the global metrics from the output JSON (flattened)."""
    with open(metric_path) as f:
        output = json.load(f)
    metrics = {k: v for k, v in output.items() if isinstance(v, (int, float))}
    for name, values in output["global"].items():
        for key, value in values.items():
            metrics[f"{name}_{key}"] = value
    return metrics


def base_test_arguments(dataset, tmp_path):
    return [
        "--dev",
        "cpu",
        "--n_workers",
        "0",
        "--precision",
        "32",
        "--seed",
        "0",
        "--batch_size",
        "2",
        "--metric_path",
        str(tmp_path / "metrics.json"),
    ]


def dataset_test_arguments(dataset):
    return ["--dataset_json", dataset["dataset"], "--image_keys", "t1"]


def train_autoencoder(dataset, tmp_path):
    checkpoint_dir = str(tmp_path / "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    train_main(
        [
            "--dataset_json",
            dataset["dataset"],
            "--image_keys",
            "t1",
            "--spatial_dims",
            "3",
            "--dev",
            "cpu",
            "--n_workers",
            "0",
            "--precision",
            "32",
            "--max_epochs",
            "1",
            "--check_val_every_n_epoch",
            "1",
            "--seed",
            "0",
            "--config_file",
            dataset["ae_config"],
            "--model_type",
            "ae",
            "--checkpoint_dir",
            checkpoint_dir,
            "--checkpoint_name",
            "smoke",
            "--metric_path",
            str(tmp_path / "ae_metrics.csv"),
        ]
    )
    checkpoint = os.path.join(checkpoint_dir, "smoke_ae_last.ckpt")
    assert os.path.exists(checkpoint)
    return checkpoint


def train_gan(dataset, tmp_path):
    checkpoint_dir = str(tmp_path / "checkpoints_gan")
    os.makedirs(checkpoint_dir, exist_ok=True)
    train_main(
        [
            "--dataset_json",
            dataset["dataset"],
            "--image_keys",
            "t1",
            "--spatial_dims",
            "3",
            "--dev",
            "cpu",
            "--n_workers",
            "0",
            "--precision",
            "32",
            "--max_epochs",
            "1",
            "--check_val_every_n_epoch",
            "1",
            "--seed",
            "0",
            "--config_file",
            dataset["gan_config"],
            "--model_type",
            "gan",
            "--checkpoint_dir",
            checkpoint_dir,
            "--checkpoint_name",
            "gan_smoke",
            "--metric_path",
            str(tmp_path / "gan_metrics.csv"),
        ]
    )
    checkpoint = os.path.join(checkpoint_dir, "gan_smoke_last.ckpt")
    assert os.path.exists(checkpoint)
    return checkpoint


def test_autoencoder_reconstruction_and_memorization_metrics(dataset, tmp_path):
    checkpoint = train_autoencoder(dataset, tmp_path)
    run_test(
        [
            *base_test_arguments(dataset, tmp_path),
            *dataset_test_arguments(dataset),
            "--checkpoint",
            checkpoint,
            "--test_ids",
            ",".join(TEST_IDS),
            "--distribution_metrics",
            "fid",
            "spatial_fid",
            "cmmd",
            "kid",
            "--reconstruction_metrics",
            "mse",
            "psnr",
            "ssim",
            "--compute_memorization",
            "--train_pids",
            ",".join(TRAIN_IDS),
        ],
        feature_extractor=MockFeatureExtractor(),
    )
    metrics = read_metrics(tmp_path / "metrics.json")
    assert metrics["n_real_samples"] == len(TEST_IDS)
    assert metrics["n_generated_samples"] == len(TEST_IDS)
    # distribution metrics are reported per channel and as a mean
    for name in ["fid", "spatial_fid", "cmmd", "kid"]:
        assert f"{name}_ch0" in metrics
        assert f"{name}_mean" in metrics
    assert metrics["fid_ch0"] >= 0.0
    assert np.isfinite(metrics["cmmd_ch0"])
    # reconstruction metrics: the AE is trained for one epoch, so values
    # are finite and physical (data range is [-1, 1])
    for name in ["mse", "psnr", "ssim"]:
        assert f"{name}_ch0" in metrics
        assert f"{name}_mean" in metrics
    assert 0.0 <= metrics["mse_mean"] <= 4.0
    assert metrics["ssim_mean"] <= 1.0
    # memorization metrics
    for name in [
        "memorization_ratio_median",
        "memorization_ratio_iqr",
        "copy_fraction",
        "train_coverage",
    ]:
        assert f"{name}_ch0" in metrics
    assert metrics["train_coverage_mean"] >= 0.0
    assert metrics["copy_fraction_mean"] <= 1.0

    # per-image reconstruction metrics keyed by the dataset record key
    with open(tmp_path / "metrics.json") as f:
        output = json.load(f)
    assert sorted(output["per_image_metrics"].keys()) == sorted(TEST_IDS)
    for image_metrics in output["per_image_metrics"].values():
        for name in ["mse", "psnr", "ssim"]:
            assert name in image_metrics
            assert set(image_metrics[name]) == {"ch0", "mean"}
        assert 0.0 <= image_metrics["mse"]["ch0"] <= 4.0
        assert image_metrics["ssim"]["ch0"] <= 1.0
    # distribution/memorization metrics are set-level (no per-image values)
    assert "fid" not in next(iter(output["per_image_metrics"].values()))


def test_gan_checkpoint_metrics(dataset, tmp_path):
    checkpoint = train_gan(dataset, tmp_path)
    # conditional (dataset) mode: distribution metrics only, since GANs do
    # not reconstruct their inputs
    run_test(
        [
            *base_test_arguments(dataset, tmp_path),
            *dataset_test_arguments(dataset),
            "--checkpoint",
            checkpoint,
            "--test_ids",
            ",".join(TEST_IDS),
            "--distribution_metrics",
            "fid",
            "cmmd",
            "kid",
            "--reconstruction_metrics",
            "mse",
        ],
        feature_extractor=MockFeatureExtractor(),
    )
    metrics = read_metrics(tmp_path / "metrics.json")
    assert metrics["n_generated_samples"] == len(TEST_IDS)
    assert "fid_mean" in metrics
    assert "cmmd_mean" in metrics
    assert "mse_mean" not in metrics

    # unconditional sampling mode
    run_test(
        [
            *base_test_arguments(dataset, tmp_path),
            *dataset_test_arguments(dataset),
            "--checkpoint",
            checkpoint,
            "--n_samples_gen",
            "2",
            "--crop_size",
            "16",
            "16",
            "16",
            "--distribution_metrics",
            "fid",
        ],
        feature_extractor=MockFeatureExtractor(),
    )
    metrics = read_metrics(tmp_path / "metrics.json")
    assert metrics["n_generated_samples"] == 2
    assert metrics["n_real_samples"] == N_CASES
    assert "fid_mean" in metrics

    # generate.py supports GAN checkpoints: conditionally generate with
    # paired originals and evaluate the pre-generated files
    output_dir = str(tmp_path / "gan_generated")
    generate_main(
        [
            "--dataset_json",
            dataset["dataset"],
            "--image_keys",
            "t1",
            "--checkpoint",
            checkpoint,
            "--output_path",
            output_dir,
            "--keep_original",
            "--dev",
            "cpu",
            "--n_workers",
            "0",
            "--precision",
            "32",
        ]
    )
    generated = sorted(
        name for name in os.listdir(output_dir) if name.endswith("_gen.mha")
    )
    assert len(generated) == N_CASES
    run_test(
        [
            *base_test_arguments(dataset, tmp_path),
            "--generated_dir",
            output_dir,
            "--distribution_metrics",
            "fid",
            "cmmd",
            "--reconstruction_metrics",
            "mse",
        ],
        feature_extractor=MockFeatureExtractor(),
    )
    metrics = read_metrics(tmp_path / "metrics.json")
    assert metrics["n_generated_samples"] == N_CASES
    assert "fid_mean" in metrics
    assert "mse_mean" in metrics


def test_generated_dir_with_paired_originals(dataset, tmp_path):
    output_dir = str(tmp_path / "generated")
    os.makedirs(output_dir)
    rng = np.random.default_rng(0)
    for i in TEST_IDS:
        array = rng.random((16, 16, 16)).astype(np.float32) * 2.0 - 1.0
        image = sitk.GetImageFromArray(array[..., None])
        gen_path = os.path.join(output_dir, f"{i}_gen.mha")
        sitk.WriteImage(image, gen_path, useCompression=True)
        # identical original (perfect reconstruction)
        sitk.WriteImage(image, os.path.join(output_dir, f"{i}_orig.mha"))
    run_test(
        [
            *base_test_arguments(dataset, tmp_path),
            "--generated_dir",
            output_dir,
            "--distribution_metrics",
            "fid",
            "cmmd",
            "kid",
            "--reconstruction_metrics",
            "mse",
            "psnr",
        ],
        feature_extractor=MockFeatureExtractor(),
    )
    metrics = read_metrics(tmp_path / "metrics.json")
    # identical distributions and perfect reconstructions
    assert metrics["fid_ch0"] == pytest.approx(0.0, abs=1.0e-3)
    assert metrics["mse_ch0"] == pytest.approx(0.0, abs=1.0e-4)
    assert metrics["psnr_ch0"] > 50.0
    # per-image metrics keyed by the file identifier
    with open(tmp_path / "metrics.json") as f:
        output = json.load(f)
    assert sorted(output["per_image_metrics"].keys()) == sorted(TEST_IDS)
    for image_metrics in output["per_image_metrics"].values():
        assert image_metrics["mse"]["ch0"] == pytest.approx(0.0, abs=1.0e-4)
        assert image_metrics["psnr"]["ch0"] > 50.0


def test_generated_dir_without_real_reference_raises(dataset, tmp_path):
    output_dir = str(tmp_path / "generated")
    os.makedirs(output_dir)
    rng = np.random.default_rng(0)
    for i in TEST_IDS:
        array = rng.random((16, 16, 16)).astype(np.float32) * 2.0 - 1.0
        sitk.WriteImage(
            sitk.GetImageFromArray(array[..., None]),
            os.path.join(output_dir, f"{i}_gen.mha"),
        )
    with pytest.raises(ValueError, match="real reference"):
        run_test(
            [
                *base_test_arguments(dataset, tmp_path),
                "--generated_dir",
                output_dir,
                "--distribution_metrics",
                "fid",
            ],
            feature_extractor=MockFeatureExtractor(),
        )


def test_missing_feature_extractor_skips_distribution_metrics(
    dataset, tmp_path, caplog
):
    with caplog.at_level("WARNING"):
        run_test(
            [
                *base_test_arguments(dataset, tmp_path),
                *dataset_test_arguments(dataset),
                "--distribution_metrics",
                "fid",
            ]
        )
    assert "skipping the distribution metrics" in caplog.text
    metrics = read_metrics(tmp_path / "metrics.json")
    # no distribution metrics were computed (no features accumulated)
    assert not any(key.startswith("fid") for key in metrics)
    assert metrics["n_real_samples"] == 0


def test_ldm_unconditional_sampling_metrics(dataset, tmp_path):
    checkpoint_dir = str(tmp_path / "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    train_autoencoder(dataset, tmp_path)
    train_main(
        [
            "--dataset_json",
            dataset["dataset"],
            "--image_keys",
            "t1",
            "--spatial_dims",
            "3",
            "--dev",
            "cpu",
            "--n_workers",
            "0",
            "--precision",
            "32",
            "--max_epochs",
            "1",
            "--check_val_every_n_epoch",
            "1",
            "--seed",
            "0",
            "--config_file",
            dataset["ldm_config"],
            "--model_type",
            "ldm",
            "--checkpoint_dir",
            checkpoint_dir,
            "--checkpoint_name",
            "smoke",
            "--diffusion_steps",
            "4",
            "--batch_size",
            "2",
            "--metric_path",
            str(tmp_path / "ldm_metrics.csv"),
        ]
    )
    ldm_checkpoint = os.path.join(checkpoint_dir, "smoke_last.ckpt")
    assert os.path.exists(ldm_checkpoint)
    run_test(
        [
            *base_test_arguments(dataset, tmp_path),
            *dataset_test_arguments(dataset),
            "--checkpoint",
            ldm_checkpoint,
            "--n_samples_gen",
            "2",
            "--distribution_metrics",
            "fid",
            "cmmd",
            "--reconstruction_metrics",
            "mse",
        ],
        feature_extractor=MockFeatureExtractor(),
    )
    metrics = read_metrics(tmp_path / "metrics.json")
    assert metrics["n_generated_samples"] == 2
    assert metrics["n_real_samples"] == N_CASES
    assert "fid_mean" in metrics
    assert "cmmd_mean" in metrics
    # no paired references for unconditional sampling: reconstruction
    # metrics are not computed
    assert "mse_mean" not in metrics
