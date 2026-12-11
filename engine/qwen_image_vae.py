"""Standalone Qwen-Image VAE loader and image round-trip helpers."""

from __future__ import annotations

from pathlib import Path

import torch
from diffusers import AutoencoderKLQwenImage
from safetensors.torch import load_file

from engine.qwen_image_vae_config import QWEN_IMAGE_VAE_CONFIG
from management.settings import QWEN_IMAGE_VAE_PATH


def _model_config() -> dict:
    keys = (
        "base_dim",
        "z_dim",
        "dim_mult",
        "num_res_blocks",
        "attn_scales",
        "temperal_downsample",
        "dropout",
        "latents_mean",
        "latents_std",
    )
    return {key: QWEN_IMAGE_VAE_CONFIG[key] for key in keys}


def _strip_known_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip a wrapper prefix only when every tensor shares that prefix."""
    for prefix in ("first_stage_model.", "vae.", "model.vae.", "module."):
        if state_dict and all(key.startswith(prefix) for key in state_dict):
            return {key[len(prefix):]: value for key, value in state_dict.items()}
    return state_dict


def load_qwen_image_vae(
    checkpoint: str | Path = QWEN_IMAGE_VAE_PATH,
    device: str | torch.device | None = None,
) -> tuple[AutoencoderKLQwenImage, torch.device, torch.dtype]:
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"VAE checkpoint not found: {checkpoint}")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    # GTX 1650 supports FP16 but not BF16. CPU stays FP32 for compatibility.
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    print(f"[LOAD] checkpoint={checkpoint}")
    print(f"[LOAD] device={device} dtype={dtype}")

    model = AutoencoderKLQwenImage(**_model_config())
    state_dict = load_file(str(checkpoint), device="cpu")
    state_dict = _strip_known_prefix(state_dict)

    try:
        result = model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        keys = list(state_dict)
        sample = ", ".join(keys[:5])
        raise RuntimeError(
            "VAE checkpoint keys do not exactly match Diffusers "
            f"AutoencoderKLQwenImage. Tensor keys={len(keys)}; "
            f"first keys=[{sample}]. No partial weights were accepted. "
            "Use this diagnostic to identify the Comfy-to-Diffusers key mapping."
        ) from exc

    del state_dict
    model.eval()
    model.to(device=device, dtype=dtype)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[LOAD] strict_state_dict=PASS parameters={sum(p.numel() for p in model.parameters()):,}")
    return model, device, dtype


def encode_image(model, image_tensor: torch.Tensor) -> torch.Tensor:
    """Encode one RGB image; returns raw VAE latents in RAM (B,C,T,H,W)."""
    with torch.inference_mode():
        posterior = model.encode(image_tensor).latent_dist
        # Deterministic round-trip: use posterior mode, not a random sample.
        return posterior.mode()


def decode_latents(model, latents: torch.Tensor) -> torch.Tensor:
    """Decode raw VAE latents (not transformer-normalized latents)."""
    with torch.inference_mode():
        return model.decode(latents).sample


def normalize_for_transformer(latents: torch.Tensor) -> torch.Tensor:
    """Apply Krea/Qwen per-channel normalization before transformer input."""
    mean = torch.tensor(
        QWEN_IMAGE_VAE_CONFIG["latents_mean"],
        device=latents.device,
        dtype=latents.dtype,
    ).view(1, 16, 1, 1, 1)
    std = torch.tensor(
        QWEN_IMAGE_VAE_CONFIG["latents_std"],
        device=latents.device,
        dtype=latents.dtype,
    ).view(1, 16, 1, 1, 1)
    return (latents - mean) / std


def denormalize_from_transformer(latents: torch.Tensor) -> torch.Tensor:
    """Convert transformer-space latents back to raw VAE latent space."""
    mean = torch.tensor(
        QWEN_IMAGE_VAE_CONFIG["latents_mean"],
        device=latents.device,
        dtype=latents.dtype,
    ).view(1, 16, 1, 1, 1)
    std = torch.tensor(
        QWEN_IMAGE_VAE_CONFIG["latents_std"],
        device=latents.device,
        dtype=latents.dtype,
    ).view(1, 16, 1, 1, 1)
    return latents * std + mean
