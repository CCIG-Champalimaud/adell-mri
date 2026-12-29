import os
import sys

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pytest
import torch
from monai.networks.schedulers.ddpm import DDPMPredictionType

from adell_mri.entrypoints.generative.autoencoder import (
    resolve_autoencoder_checkpoint_name,
)
from adell_mri.entrypoints.generative.train_3d import split_records
from adell_mri.modules.diffusion.recipes import (
    DDPM_RECIPE,
    FLOW_MATCHING_RECIPE,
    LDM_RECIPE,
    get_recipe,
    select_recipe,
)
from adell_mri.modules.diffusion.scheduler import RFlowScheduler
from adell_mri.utils.network_factories import get_generative_network
from adell_mri.utils.samplers import DistributedRandomSampler
from adell_mri.utils.torch_utils import load_checkpoint_to_model


def test_distributed_sampler_yields_requested_steps():
    dataset = list(range(10))
    sampler = DistributedRandomSampler(
        dataset,
        num_samples=20,
        num_replicas=2,
        rank=0,
        replacement=True,
        seed=0,
    )
    assert len(list(sampler)) == 10
    assert len(sampler) == 10


def test_autoencoder_checkpoint_name_resolution():
    assert resolve_autoencoder_checkpoint_name("run") == "run_ae"
    assert (
        resolve_autoencoder_checkpoint_name("run", "custom_ae") == "custom_ae"
    )


def test_diffusion_recipes_encode_model_specific_settings():
    assert DDPM_RECIPE.scheduler_config["prediction_type"] == "epsilon"
    assert DDPM_RECIPE.scheduler_config["clip_sample"] is True
    assert DDPM_RECIPE.min_snr_gamma is None
    assert DDPM_RECIPE.scheduler_config["schedule"] == "linear_beta"

    assert LDM_RECIPE.scheduler_config["prediction_type"] == "v_prediction"
    assert LDM_RECIPE.scheduler_config["clip_sample"] is False
    assert LDM_RECIPE.min_snr_gamma == 5.0
    assert LDM_RECIPE.latent_std_decay == 0.99

    assert get_recipe("ddpm") is DDPM_RECIPE
    assert get_recipe("ldm") is LDM_RECIPE


def test_flow_matching_recipe_settings():
    assert get_recipe("flow_matching") is FLOW_MATCHING_RECIPE
    assert FLOW_MATCHING_RECIPE.scheduler_class is RFlowScheduler
    assert FLOW_MATCHING_RECIPE.min_snr_gamma is None
    assert FLOW_MATCHING_RECIPE.latent_std_decay == 0.99
    assert (
        FLOW_MATCHING_RECIPE.scheduler_config["use_discrete_timesteps"] is True
    )
    assert FLOW_MATCHING_RECIPE.scheduler_config["sample_method"] == (
        "logit-normal"
    )


def test_select_recipe_defaults_and_flag():
    assert select_recipe("diffusion", {}) is DDPM_RECIPE
    assert select_recipe("ldm", {}) is LDM_RECIPE
    assert select_recipe("diffusion", {"flow_matching": False}) is DDPM_RECIPE
    assert select_recipe("ldm", {"flow_matching": True}) is FLOW_MATCHING_RECIPE
    # the flag is consumed from the configuration
    config = {"flow_matching": True}
    assert select_recipe("ldm", config) is FLOW_MATCHING_RECIPE
    assert "flow_matching" not in config
    with pytest.raises(ValueError):
        select_recipe("gan", {"flow_matching": True})
    with pytest.raises(ValueError):
        select_recipe("ae", {})


def test_flow_matching_scheduler_adapter():
    scheduler = RFlowScheduler(num_train_timesteps=1000)
    # the timestep grid is available at construction time
    assert scheduler.timesteps.shape[0] == 1000
    assert scheduler.timesteps[0] == 1000 and scheduler.timesteps[-1] == 1
    assert scheduler.clip_sample is False
    assert scheduler.prediction_type == DDPMPredictionType.V_PREDICTION


@pytest.mark.parametrize("timestep", [0, 250, 500, 1000])
def test_flow_matching_scheduler_linear_path(timestep):
    scheduler = RFlowScheduler(num_train_timesteps=1000)
    x_0 = torch.rand(2, 1, 8, 8)
    noise = torch.randn_like(x_0)
    x_t = scheduler.add_noise(
        original_samples=x_0, noise=noise, timesteps=torch.tensor([timestep])
    )
    t = 1.0 - timestep / 1000
    torch.testing.assert_close(x_t, t * x_0 + (1 - t) * noise)


def test_flow_matching_scheduler_euler_step():
    scheduler = RFlowScheduler(num_train_timesteps=1000)
    x_0 = torch.rand(2, 1, 8, 8)
    noise = torch.randn_like(x_0)
    velocity = x_0 - noise
    t, next_t = 1000, 900
    x_t = scheduler.add_noise(
        original_samples=x_0, noise=noise, timesteps=torch.tensor([t])
    )
    x_next, x_0_pred = scheduler.step(velocity, t, x_t, next_t)
    torch.testing.assert_close(
        x_next, x_t + velocity * (t - next_t) / 1000, rtol=1e-5, atol=1e-6
    )
    # the true velocity recovers the clean sample at any timestep
    torch.testing.assert_close(x_0_pred, x_0, rtol=1e-5, atol=1e-5)


@pytest.fixture
def flow_matching_network():
    network_config = {
        "spatial_dims": 2,
        "in_channels": 1,
        "out_channels": 1,
        "num_res_blocks": 1,
        "num_channels": [8, 8],
        "norm_num_groups": 8,
        "attention_levels": (False, False),
        "with_conditioning": False,
        "cross_attention_dim": None,
    }
    scheduler_config, steps, _, _ = FLOW_MATCHING_RECIPE.resolve()
    return get_generative_network(
        network_config=network_config,
        scheduler_config=scheduler_config,
        categorical_specification=None,
        numerical_specification=None,
        uncondition_proba=0.0,
        train_loader_call=None,
        max_epochs=1,
        warmup_steps=0,
        start_decay=0,
        diffusion_steps=10,
        scheduler_class=FLOW_MATCHING_RECIPE.scheduler_class,
    )


def test_flow_matching_network_uses_rflow_scheduler(flow_matching_network):
    assert isinstance(flow_matching_network.scheduler, RFlowScheduler)
    assert flow_matching_network.noise_steps == 10


def test_flow_matching_velocity_roundtrip(flow_matching_network):
    x_0 = torch.rand(2, 1, 16, 16)
    noise = torch.randn_like(x_0)
    for timesteps in [torch.tensor([1, 10]), torch.tensor([5, 9])]:
        x_t = flow_matching_network.scheduler.add_noise(
            original_samples=x_0, noise=noise, timesteps=timesteps
        )
        target = flow_matching_network.prediction_target(x_0, timesteps, noise)
        torch.testing.assert_close(target, x_0 - noise)
        predicted_x0 = flow_matching_network.predict_x0(x_t, timesteps, target)
        torch.testing.assert_close(predicted_x0, x_0, rtol=1e-5, atol=1e-5)


def test_flow_matching_min_snr_is_disabled(flow_matching_network):
    x = torch.rand(2, 1, 16, 16)
    flow_matching_network.min_snr_gamma = 5.0
    assert flow_matching_network.min_snr_weight(x, torch.tensor([1, 9])) is None


def test_flow_matching_logit_normal_timesteps(flow_matching_network):
    flow_matching_network.eval()
    timesteps = flow_matching_network.timesteps_like(torch.rand(512, 1, 8, 8))
    assert (timesteps >= 0).all() and (timesteps < 10).all()


def test_flow_matching_generate_image_is_seeded(flow_matching_network):
    flow_matching_network.eval()
    generator_1 = torch.Generator(device=flow_matching_network.device)
    generator_1.manual_seed(0)
    output_1 = flow_matching_network.generate_image(
        size=[8, 8], n=1, generator=generator_1
    )
    generator_2 = torch.Generator(device=flow_matching_network.device)
    generator_2.manual_seed(0)
    output_2 = flow_matching_network.generate_image(
        size=[8, 8], n=1, generator=generator_2
    )
    assert torch.isfinite(output_1).all()
    assert list(output_1.shape) == [1, 1, 8, 8]
    torch.testing.assert_close(output_1, output_2)


def test_flow_matching_step_is_finite(flow_matching_network):
    flow_matching_network.train()
    loss = flow_matching_network.step(torch.rand(2, 1, 16, 16))
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_recipe_overrides():
    scheduler, steps, min_snr, decay = LDM_RECIPE.resolve(
        {
            "scheduler": {
                "prediction_type": "epsilon",
                "clip_sample": True,
            },
            "diffusion_steps": 50,
            "min_snr_gamma": 3.0,
            "latent_std_decay": 0.9,
        }
    )
    assert scheduler["prediction_type"] == "epsilon"
    assert scheduler["clip_sample"] is True
    assert scheduler["schedule"] == LDM_RECIPE.scheduler_config["schedule"]
    assert steps == 50
    assert min_snr == 3.0
    assert decay == 0.9

    scheduler, steps, min_snr, decay = LDM_RECIPE.resolve(
        {"diffusion_steps": 50}, diffusion_steps=25
    )
    assert steps == 25
    assert scheduler == LDM_RECIPE.scheduler_config
    assert min_snr == LDM_RECIPE.min_snr_gamma
    assert decay == LDM_RECIPE.latent_std_decay


def test_split_records_by_subject():
    records = [
        {"identifier": f"scan_{i}", "subject": f"subject_{i // 2}"}
        for i in range(8)
    ]
    train, held_out = split_records(records, 0.5, 0)
    assert len(train) == 4
    assert len(held_out) == 4
    train_subjects = {record["subject"] for record in train}
    held_out_subjects = {record["subject"] for record in held_out}
    assert train_subjects.isdisjoint(held_out_subjects)


def test_split_records_without_subjects():
    records = [{"identifier": f"scan_{i}"} for i in range(8)]
    train, held_out = split_records(records, 0.25, 0)
    assert len(train) == 6
    assert len(held_out) == 2


def test_split_records_without_fraction():
    records = [{"identifier": "scan"}]
    train, held_out = split_records(records, None, 0)
    assert train == records
    assert held_out == []


def test_prefer_ema_loads_ema_weights():
    model = torch.nn.Linear(2, 2)
    live = {key: value.clone() for key, value in model.state_dict().items()}
    ema = {key: value + 1.0 for key, value in live.items()}
    checkpoint = {"state_dict": live, "state_dict_ema": ema}

    load_checkpoint_to_model(model, checkpoint, [], prefer_ema=True)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, ema[key])


def test_prefer_ema_falls_back_to_live_weights():
    model = torch.nn.Linear(2, 2)
    live = {key: value.clone() for key, value in model.state_dict().items()}
    load_checkpoint_to_model(model, {"state_dict": live}, [], prefer_ema=True)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, live[key])


@pytest.fixture
def diffusion_network():
    network_config = {
        "spatial_dims": 2,
        "in_channels": 1,
        "out_channels": 1,
        "num_res_blocks": 1,
        "num_channels": [8, 8],
        "norm_num_groups": 8,
        "attention_levels": (False, False),
        "with_conditioning": False,
        "cross_attention_dim": None,
    }
    return get_generative_network(
        network_config=network_config,
        scheduler_config={
            "schedule": "scaled_linear_beta",
            "beta_start": 0.0005,
            "beta_end": 0.0195,
        },
        categorical_specification=None,
        numerical_specification=None,
        uncondition_proba=0.0,
        train_loader_call=None,
        max_epochs=1,
        warmup_steps=0,
        start_decay=0,
        diffusion_steps=10,
    )


def test_generate_image_is_seeded(diffusion_network):
    diffusion_network.eval()
    diffusion_network.scheduler.prediction_type = (
        DDPMPredictionType.V_PREDICTION
    )
    diffusion_network.scheduler.clip_sample = False
    generator_1 = torch.Generator(device=diffusion_network.device)
    generator_1.manual_seed(0)
    output_1 = diffusion_network.generate_image(
        size=[8, 8], n=1, generator=generator_1
    )
    generator_2 = torch.Generator(device=diffusion_network.device)
    generator_2.manual_seed(0)
    output_2 = diffusion_network.generate_image(
        size=[8, 8], n=1, generator=generator_2
    )
    assert torch.isfinite(output_1).all()
    assert list(output_1.shape) == [1, 1, 8, 8]
    torch.testing.assert_close(output_1, output_2)


def test_prediction_target_and_x0_roundtrip(diffusion_network):
    x_0 = torch.rand(2, 1, 16, 16)
    timesteps = torch.tensor([1, 2])
    noise = torch.randn_like(x_0)
    x_t = diffusion_network.scheduler.add_noise(
        original_samples=x_0, noise=noise, timesteps=timesteps
    )
    diffusion_network.scheduler.clip_sample = False

    for prediction_type in [
        DDPMPredictionType.EPSILON,
        DDPMPredictionType.V_PREDICTION,
        DDPMPredictionType.SAMPLE,
    ]:
        diffusion_network.scheduler.prediction_type = prediction_type
        target = diffusion_network.prediction_target(x_0, timesteps, noise)
        predicted_x0 = diffusion_network.predict_x0(x_t, timesteps, target)
        torch.testing.assert_close(predicted_x0, x_0, rtol=1e-5, atol=1e-5)


def test_min_snr_weights_are_finite(diffusion_network):
    x = torch.rand(2, 1, 16, 16)
    timesteps = torch.tensor([1, 8])
    for prediction_type in [
        DDPMPredictionType.EPSILON,
        DDPMPredictionType.V_PREDICTION,
        DDPMPredictionType.SAMPLE,
    ]:
        diffusion_network.scheduler.prediction_type = prediction_type
        diffusion_network.min_snr_gamma = 5.0
        weights = diffusion_network.min_snr_weight(x, timesteps)
        assert list(weights.shape) == [2]
        assert torch.isfinite(weights).all()
        assert (weights > 0).all()


def test_clip_sample_is_respected(diffusion_network):
    x = torch.rand(2, 1, 16, 16)
    timesteps = torch.tensor([1, 2])
    model_output = torch.full_like(x, 1000.0)
    diffusion_network.scheduler.prediction_type = DDPMPredictionType.EPSILON

    diffusion_network.scheduler.clip_sample = True
    clipped = diffusion_network.predict_x0(x, timesteps, model_output)
    assert float(clipped.min()) >= -1.0
    assert float(clipped.max()) <= 1.0

    diffusion_network.scheduler.clip_sample = False
    unclipped = diffusion_network.predict_x0(x, timesteps, model_output)
    assert (unclipped < -1.0).any()


def test_latent_std_is_updated_in_training_mode(diffusion_network):
    x = torch.rand(2, 1, 16, 16)
    diffusion_network.train()
    diffusion_network.input_encoder = lambda images: images
    diffusion_network.encode_latents(x)
    assert diffusion_network.latent_std_initialized.item() == 1.0
    first_std = diffusion_network.latent_std.clone()
    assert torch.isfinite(first_std) and first_std > 0.0

    diffusion_network.encode_latents(torch.rand(2, 1, 16, 16) * 3.0)
    assert not torch.equal(first_std, diffusion_network.latent_std)

    diffusion_network.eval()
    eval_std = diffusion_network.latent_std.clone()
    diffusion_network.encode_latents(x)
    torch.testing.assert_close(eval_std, diffusion_network.latent_std)
