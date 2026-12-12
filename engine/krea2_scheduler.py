"""Krea 2 Turbo reference FlowMatch Euler schedule and update.

Matches the Krea2 Diffusers pipeline: custom sigmas from 1.0 to 1/steps,
fixed mu=1.15 for the distilled checkpoint, exponential time shift, and
a terminal sigma of zero. No Diffusers dependency is required.
"""
from __future__ import annotations

import math
import torch

TURBO_MU = 1.15
NUM_TRAIN_TIMESTEPS = 1000


def build_turbo_schedule(steps: int, device: str | torch.device = "cpu"):
    """Return model_timesteps and sigmas in reference scheduler format.

    model_timesteps has steps entries in the 0..1000 range.
    sigmas has steps + 1 entries, including the terminal zero.
    """
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError(f"steps must be a positive integer, got {steps!r}")

    # Diffusers converts the custom sigma array to float32 before shifting.
    sigmas = torch.linspace(
        1.0, 1.0 / steps, steps, dtype=torch.float32, device=device
    )
    exp_mu = math.exp(TURBO_MU)
    sigmas = exp_mu / (exp_mu + (1.0 / sigmas - 1.0))
    timesteps = sigmas * NUM_TRAIN_TIMESTEPS
    sigmas = torch.cat((sigmas, torch.zeros(1, dtype=torch.float32, device=device)))
    return timesteps, sigmas


def flow_euler_step(sample: torch.Tensor, velocity: torch.Tensor,
                    sigma_current: torch.Tensor | float,
                    sigma_next: torch.Tensor | float) -> torch.Tensor:
    """Reference FlowMatchEulerDiscreteScheduler deterministic update."""
    if sample.shape != velocity.shape:
        raise ValueError(
            f"sample/velocity shape mismatch: {tuple(sample.shape)} vs {tuple(velocity.shape)}"
        )
    # Diffusers upcasts the sample for the update, then casts to model output dtype.
    updated = sample.float() + (sigma_next - sigma_current) * velocity.float()
    return updated.to(dtype=velocity.dtype)
