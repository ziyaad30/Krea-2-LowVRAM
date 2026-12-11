"""Krea 2 VAE loader using the standalone Comfy WanVAE architecture."""
from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file

from engine.qwen_image_vae_config import QWEN_IMAGE_VAE_CONFIG
from engine.wan_vae import build_krea_vae
from management.settings import QWEN_IMAGE_VAE_PATH


def load_qwen_image_vae(
    checkpoint: str | Path = QWEN_IMAGE_VAE_PATH,
    device: str | torch.device | None = None,
) -> tuple[torch.nn.Module, torch.device, torch.dtype]:
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"VAE checkpoint not found: {checkpoint}")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    # Keep the VAE in FP32, including on CUDA. The GTX 1650 FP16 decode
    # produced invalid pixel values in the first real round-trip; do not
    # trade numerical stability for the small memory saving here.
    dtype = torch.float32

    print(f"[LOAD] checkpoint={checkpoint}")
    print(f"[LOAD] architecture=Comfy-WanVAE base_dim={QWEN_IMAGE_VAE_CONFIG['base_dim']} z_dim={QWEN_IMAGE_VAE_CONFIG['z_dim']}")
    print(f"[LOAD] device={device} dtype={dtype}")

    model = build_krea_vae(QWEN_IMAGE_VAE_CONFIG)
    state_dict = load_file(str(checkpoint), device="cpu")
    expected = model.state_dict()
    if set(state_dict) != set(expected):
        missing = sorted(set(expected) - set(state_dict))
        unexpected = sorted(set(state_dict) - set(expected))
        raise RuntimeError(
            f"Strict VAE key audit failed: checkpoint={len(state_dict)} model={len(expected)} "
            f"missing={len(missing)} unexpected={len(unexpected)} "
            f"missing_sample={missing[:4]} unexpected_sample={unexpected[:4]}"
        )
    shape_errors = [
        (key, tuple(state_dict[key].shape), tuple(expected[key].shape))
        for key in expected
        if tuple(state_dict[key].shape) != tuple(expected[key].shape)
    ]
    if shape_errors:
        raise RuntimeError(f"Strict VAE shape audit failed: {shape_errors[:6]}")

    print(f"[AUDIT] keys={len(expected)} key_match=PASS shape_match=PASS")
    model.load_state_dict(state_dict, strict=True)
    del state_dict, expected
    model.eval().to(device=device, dtype=dtype)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[LOAD] strict_state_dict=PASS parameters={sum(p.numel() for p in model.parameters()):,}")
    return model, device, dtype


def encode_image(model, image_tensor: torch.Tensor) -> torch.Tensor:
    """Encode one RGB image to raw VAE latents [B,C,T,H,W]."""
    with torch.inference_mode():
        return model.encode(image_tensor)


def decode_latents(model, latents: torch.Tensor) -> torch.Tensor:
    """Decode raw (not transformer-normalized) VAE latents."""
    with torch.inference_mode():
        return model.decode(latents)


def normalize_for_transformer(latents: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(QWEN_IMAGE_VAE_CONFIG["latents_mean"], device=latents.device, dtype=latents.dtype).view(1, 16, 1, 1, 1)
    std = torch.tensor(QWEN_IMAGE_VAE_CONFIG["latents_std"], device=latents.device, dtype=latents.dtype).view(1, 16, 1, 1, 1)
    return (latents - mean) / std


def denormalize_from_transformer(latents: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(QWEN_IMAGE_VAE_CONFIG["latents_mean"], device=latents.device, dtype=latents.dtype).view(1, 16, 1, 1, 1)
    std = torch.tensor(QWEN_IMAGE_VAE_CONFIG["latents_std"], device=latents.device, dtype=latents.dtype).view(1, 16, 1, 1, 1)
    return latents * std + mean
