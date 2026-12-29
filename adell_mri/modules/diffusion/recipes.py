"""
Hard-coded diffusion recipes for voxel-space DDPM, latent diffusion and
flow matching.
"""

from dataclasses import dataclass, field
from typing import Any

from adell_mri.modules.diffusion.scheduler import DDPMScheduler, RFlowScheduler


@dataclass(frozen=True)
class DiffusionRecipe:
    """
    Diffusion settings that are tied to a modelling choice.

    Args:
        name (str): recipe name.
        diffusion_steps (int): number of diffusion steps.
        scheduler_config (dict[str, Any]): keyword arguments for
            :class:`adell_mri.modules.diffusion.scheduler.DDPMScheduler`.
        min_snr_gamma (float | None, optional): Min-SNR clipping value. None
            disables Min-SNR weighting.
        latent_std_decay (float | None, optional): decay for the latent
            standard deviation EMA. Only used for latent diffusion.
        scheduler_class (type, optional): scheduler class used to instantiate
            the scheduler. Defaults to
            :class:`adell_mri.modules.diffusion.scheduler.DDPMScheduler`.
    """

    name: str
    diffusion_steps: int
    scheduler_config: dict[str, Any] = field(default_factory=dict)
    min_snr_gamma: float | None = None
    latent_std_decay: float | None = None
    scheduler_class: type = DDPMScheduler

    def resolve(
        self,
        config: dict[str, Any] | None = None,
        diffusion_steps: int | None = None,
    ) -> tuple[dict[str, Any], int, float | None, float | None]:
        """
        Resolves recipe defaults with optional configuration overrides.

        Args:
            config (dict[str, Any] | None, optional): configuration dictionary
                which may contain ``scheduler``, ``diffusion_steps``,
                ``min_snr_gamma`` and ``latent_std_decay`` overrides. Defaults
                to None.
            diffusion_steps (int | None, optional): command-line override for
                the number of diffusion steps. Defaults to None.

        Returns:
            tuple[dict[str, Any], int, float | None, float | None]: resolved
                scheduler configuration, diffusion steps, Min-SNR gamma and
                latent standard deviation decay.
        """
        config = config or {}
        scheduler_config = {
            **self.scheduler_config,
            **config.get("scheduler", {}),
        }
        steps = (
            diffusion_steps
            or config.get("diffusion_steps")
            or self.diffusion_steps
        )
        min_snr_gamma = config.get("min_snr_gamma", self.min_snr_gamma)
        latent_std_decay = config.get("latent_std_decay", self.latent_std_decay)
        return scheduler_config, steps, min_snr_gamma, latent_std_decay

    def to_metadata(
        self,
        scheduler_config: dict[str, Any] | None = None,
        diffusion_steps: int | None = None,
    ) -> dict[str, Any]:
        """
        Returns the recipe settings that should be stored in a checkpoint.

        Args:
            scheduler_config (dict[str, Any] | None, optional): resolved
                scheduler configuration. Defaults to None (recipe default).
            diffusion_steps (int | None, optional): resolved number of
                diffusion steps. Defaults to None (recipe default).

        Returns:
            dict[str, Any]: recipe name, scheduler settings and diffusion
                steps.
        """
        return {
            "recipe": self.name,
            "scheduler_config": dict(scheduler_config or self.scheduler_config),
            "diffusion_steps": diffusion_steps or self.diffusion_steps,
        }


DDPM_RECIPE = DiffusionRecipe(
    name="ddpm",
    diffusion_steps=1000,
    scheduler_config={
        "schedule": "linear_beta",
        "beta_start": 0.0001,
        "beta_end": 0.02,
        "prediction_type": "epsilon",
        "clip_sample": True,
    },
    min_snr_gamma=None,
)

LDM_RECIPE = DiffusionRecipe(
    name="ldm",
    diffusion_steps=1000,
    scheduler_config={
        "schedule": "scaled_linear_beta",
        "beta_start": 0.0005,
        "beta_end": 0.0195,
        "prediction_type": "v_prediction",
        "clip_sample": False,
    },
    min_snr_gamma=5.0,
    latent_std_decay=0.99,
)

# Rectified flow / flow matching. Timestep weighting during training uses a
# logit-normal distribution (SD3-style, weighted towards mid timesteps); the
# path is linear and the model is trained to predict the velocity field
# ``x_0 - epsilon``. Sampling integrates the ODE deterministically with
# Euler steps. The latent standard deviation EMA keeps the generative process
# operating on unit-variance latents (the ODE starts from N(0, I)); the
# frozen estimate acts as the inference-time bound between generated latents
# and the autoencoder latent space.
FLOW_MATCHING_RECIPE = DiffusionRecipe(
    name="flow_matching",
    diffusion_steps=1000,
    scheduler_config={
        "use_discrete_timesteps": True,
        "sample_method": "logit-normal",
        "loc": 0.0,
        "scale": 1.0,
    },
    min_snr_gamma=None,
    latent_std_decay=0.99,
    scheduler_class=RFlowScheduler,
)

RECIPES = {
    DDPM_RECIPE.name: DDPM_RECIPE,
    LDM_RECIPE.name: LDM_RECIPE,
    FLOW_MATCHING_RECIPE.name: FLOW_MATCHING_RECIPE,
}


def get_recipe(name: str) -> DiffusionRecipe:
    """
    Returns a diffusion recipe by name.

    Args:
        name (str): recipe name (``ddpm``, ``ldm`` or ``flow_matching``).

    Returns:
        DiffusionRecipe: the requested recipe.

    Raises:
        ValueError: if the recipe is unknown.
    """
    if name not in RECIPES:
        raise ValueError(
            f"Unknown diffusion recipe '{name}'. Valid recipes are "
            f"{sorted(RECIPES)}"
        )
    return RECIPES[name]


def select_recipe(
    model_type: str, network_config: dict[str, Any]
) -> DiffusionRecipe:
    """
    Selects the diffusion recipe for a training run.

    The default recipe is tied to the model type (``ldm`` for latent
    diffusion, ``ddpm`` otherwise); it is replaced by the flow matching
    recipe when the configuration requests it through ``flow_matching:
    true``. The flag is consumed (removed) from the configuration.

    Args:
        model_type (str): generative model type (``diffusion`` or ``ldm``).
        network_config (dict[str, Any]): network configuration, which may
            contain the ``flow_matching`` boolean flag.

    Returns:
        DiffusionRecipe: the selected recipe.

    Raises:
        ValueError: if the model type is not ``diffusion`` or ``ldm``.
    """
    if model_type not in ["diffusion", "ldm"]:
        raise ValueError(
            "the diffusion recipe is only defined for the 'diffusion' and "
            f"'ldm' model types, got '{model_type}'"
        )
    flow_matching = bool(network_config.pop("flow_matching", False))
    if flow_matching:
        return FLOW_MATCHING_RECIPE
    return LDM_RECIPE if model_type == "ldm" else DDPM_RECIPE
