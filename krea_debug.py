"""Krea 2 Turbo text-to-image generator. Run directly from PyCharm."""

from __future__ import annotations

import gc
import secrets
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

from krea_text_encoder import encode_conditioning_isolated


class GenerationCancelled(Exception):
    """Raised when the user requests cancellation at a safe block boundary."""


def _save_image(decoded, path: Path, width: int, height: int):
    frame = decoded[0, :, 0].float().clamp(-1.0, 1.0)
    pixels = ((frame.permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).round()
    if not np.isfinite(pixels).all():
        raise RuntimeError("VAE output contains NaN/Inf; refusing to save")
    image = Image.fromarray(pixels.astype(np.uint8), mode="RGB")
    image = image.crop((0, 0, width, height))
    image.save(path)


def generate_image(prompt: str, steps: int = 8, width: int = 256, height: int = 256, progress=None, trim_block: int = 7, cancel_check=None, seed: int = -1, use_mystic_lora: bool = False):
    prompt = prompt.strip()
    if not prompt:
        raise ValueError("Prompt cannot be empty")
    if isinstance(steps, bool) or int(steps) <= 0:
        raise ValueError("Steps must be a positive integer")
    steps = int(steps)
    if isinstance(trim_block, bool) or int(trim_block) <= 0:
        raise ValueError("Trim block interval must be a positive integer")
    trim_block = int(trim_block)
    width, height = int(width), int(height)
    def report(stage, message, **extra):
        if progress:
            progress({"stage": stage, "message": message, **extra})

    def check_cancel():
        if cancel_check and cancel_check():
            raise GenerationCancelled("Generation cancelled by user.")

    check_cancel()
    if width <= 0 or height <= 0 or width % 16 or height % 16:
        raise ValueError("Width and height must be positive multiples of 16")
    latent_w, latent_h = width // 8, height // 8
    if latent_w % 2 or latent_h % 2:
        raise ValueError("Dimensions must produce even VAE latent dimensions")
    report("text_encoder", "Encoding prompt with Qwen3-VL…")
    started = time.perf_counter()
    qwen_taps = encode_conditioning_isolated(prompt)
    check_cancel()
    # Import Torch/CUDA only after the isolated llama.cpp worker has exited.
    import torch
    from engine.krea2_scheduler import build_turbo_schedule, flow_euler_step
    from debug import benchmark_shared_projection_execution, benchmark_dit_stack
    if not torch.cuda.is_available():
        raise RuntimeError("Krea T2I generation requires CUDA")

    device = torch.device("cuda")
    lora_state = None
    lora_scale = 1.0
    if use_mystic_lora:
        from management.settings import MYSTIC_LORA_PATH, MYSTIC_LORA_STRENGTH
        lora_path = Path(MYSTIC_LORA_PATH)
        if not lora_path.is_file():
            raise FileNotFoundError(f"Mystic LoRA is enabled but was not found: {lora_path}")
        report("lora", "Loading Mystic LoRA into system memory…")
        from safetensors.torch import load_file
        lora_state = load_file(str(lora_path), device="cpu")
        if len(lora_state) != 512:
            raise RuntimeError(f"Mystic LoRA tensor count changed: expected 512, found {len(lora_state)}")
        if not all(t.dtype == torch.bfloat16 for t in lora_state.values()):
            raise RuntimeError("Mystic LoRA must contain BF16 adapter tensors.")
        if not all(bool(torch.isfinite(t).all().item()) for t in lora_state.values()):
            raise RuntimeError("Mystic LoRA contains NaN or Inf.")
        lora_scale = float(MYSTIC_LORA_STRENGTH)
        print(f"[LORA] enabled=True tensors={len(lora_state)} strength={lora_scale:g} path={lora_path}", flush=True)
    else:
        print("[LORA] enabled=False (checkpoint not loaded)", flush=True)

    report("conditioning", "Building caption conditioning…")
    caption = benchmark_shared_projection_execution(
        qwen_taps, lora_state=lora_state, lora_scale=lora_scale
    )
    check_cancel()
    del qwen_taps
    gc.collect()
    if seed < -1:
        raise ValueError("Seed must be -1 (random) or a non-negative integer.")
    actual_seed = secrets.randbelow(2**32) if seed == -1 else seed
    generator = torch.Generator(device=device).manual_seed(actual_seed)
    report("starting", f"Using seed {actual_seed}", seed=actual_seed, requested_seed=seed)
    latents = torch.randn(
        (1, 16, 1, latent_h, latent_w),
        generator=generator, device=device, dtype=torch.float32
    )
    del generator
    timesteps, sigmas = build_turbo_schedule(steps, device="cpu")
    total_blocks = steps * 28
    report("denoising", "Denoising…", step=0, total_steps=steps,
           denoising_completed=0, total_blocks=total_blocks,
           current_step=1, current_block=0)

    for index in range(steps):
        check_cancel()
        timestep_value = float(timesteps[index].item() / 1000.0)
        latent_array = np.ascontiguousarray(latents.detach().cpu().numpy())

        def block_progress(event):
            completed = index * 28 + int(event["block"])
            cancelling = bool(cancel_check and cancel_check())
            report(
                "cancelling" if cancelling else "denoising",
                f"Denoising · Step {index + 1}/{steps} · Block {event['block']}/28",
                step=index + 1, total_steps=steps,
                denoising_completed=completed, total_blocks=total_blocks,
                current_step=index + 1, current_block=int(event["block"]),
                block_elapsed_s=float(event["elapsed_s"]),
            )

        velocity_array = benchmark_dit_stack(
            caption, latent_array, timestep_value=timestep_value, trim_block=trim_block,
            progress=block_progress, cancel_check=check_cancel,
            lora_state=lora_state, lora_scale=lora_scale,
        )
        check_cancel()
        velocity = torch.from_numpy(velocity_array).to(device=device, dtype=torch.float32)
        latents = flow_euler_step(
            latents, velocity, sigmas[index].to(device), sigmas[index + 1].to(device)
        )
        if not bool(torch.isfinite(latents).all().item()):
            raise RuntimeError(f"Sampler produced non-finite latents at step {index + 1}")
        report("denoising", f"Denoising · Step {index + 1}/{steps} complete",
               step=index + 1, total_steps=steps,
               denoising_completed=(index + 1) * 28, total_blocks=total_blocks,
               current_step=index + 1, current_block=28)
        del latent_array, velocity_array, velocity
        torch.cuda.empty_cache()
        gc.collect()

    check_cancel()
    if lora_state is not None:
        del lora_state
        gc.collect()
    del caption
    gc.collect()
    check_cancel()
    report("vae", "Decoding final image with FP32 Qwen-Image VAE…")
    from engine.qwen_image_vae import load_qwen_image_vae, decode_latents, denormalize_from_transformer

    vae, vae_device, vae_dtype = load_qwen_image_vae(device=device)
    with torch.inference_mode():
        raw_latents = denormalize_from_transformer(latents.to(device=vae_device, dtype=vae_dtype))
        decoded = decode_latents(vae, raw_latents)
    check_cancel()
    if tuple(decoded.shape[-2:]) != (height, width):
        raise RuntimeError(
            f"VAE decoded {tuple(decoded.shape[-2:])}, expected {(height, width)}"
        )
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"krea_t2i_{int(time.time())}_{width}x{height}_{steps}steps.png"
    _save_image(decoded, output_path, width, height)
    report("complete", "Image generated", image=f"/outputs/{output_path.name}", elapsed_s=round(time.perf_counter()-started, 1))
    del vae, raw_latents, decoded, latents
    torch.cuda.empty_cache()
    gc.collect()
    return str(output_path.resolve())
