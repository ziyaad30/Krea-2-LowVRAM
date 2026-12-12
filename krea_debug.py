"""Krea 2 Turbo text-to-image generator. Run directly from PyCharm."""

from __future__ import annotations

import gc
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

from krea_text_encoder import encode_conditioning_isolated


def _save_image(decoded: torch.Tensor, path: Path, width: int, height: int):
    frame = decoded[0, :, 0].float().clamp(-1.0, 1.0)
    pixels = ((frame.permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).round()
    if not np.isfinite(pixels).all():
        raise RuntimeError("VAE output contains NaN/Inf; refusing to save")
    image = Image.fromarray(pixels.astype(np.uint8), mode="RGB")
    image = image.crop((0, 0, width, height))
    image.save(path)


def main():
    print("[START] Krea 2 Turbo TEXT-TO-IMAGE", flush=True)
    prompt = input("Prompt: ").strip()
    if not prompt:
        raise ValueError("Prompt cannot be empty")
    raw_steps = input("Steps [8]: ").strip()
    steps = 8 if not raw_steps else int(raw_steps)
    if steps <= 0:
        raise ValueError("Steps must be a positive integer")
    raw_width = input("Width [256]: ").strip()
    width = 256 if not raw_width else int(raw_width)
    raw_height = input("Height [256]: ").strip()
    height = 256 if not raw_height else int(raw_height)
    if width <= 0 or height <= 0 or width % 16 or height % 16:
        raise ValueError("Width and height must be positive multiples of 16")
    latent_w, latent_h = width // 8, height // 8
    if latent_w % 2 or latent_h % 2:
        raise ValueError("Dimensions must produce even VAE latent dimensions")
    if not torch.cuda.is_available():
        raise RuntimeError("Krea T2I generation requires CUDA")

    print(f"[CONFIG] size={width}x{height} steps={steps} cfg=0 mu=1.15 seed=42", flush=True)
    started = time.perf_counter()
    qwen_taps = encode_conditioning_isolated(prompt)
    # Import Torch/CUDA only after the isolated llama.cpp worker has exited.
    import torch
    from engine.krea2_scheduler import build_turbo_schedule, flow_euler_step
    from debug import benchmark_shared_projection_execution, benchmark_dit_stack

    print(f"[PIPELINE] qwen_taps={qwen_taps.shape} llama_cpp_unloaded=True", flush=True)
    caption = benchmark_shared_projection_execution(qwen_taps)
    del qwen_taps
    gc.collect()
    print(f"[PIPELINE] caption_conditioning={caption.shape}", flush=True)

    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(42)
    latents = torch.randn(
        (1, 16, 1, latent_h, latent_w),
        generator=generator, device=device, dtype=torch.float32
    )
    del generator
    timesteps, sigmas = build_turbo_schedule(steps, device="cpu")
    print(
        f"[SCHEDULER] FlowMatchEulerDiscreteScheduler steps={steps} "
        f"mu=1.15 first_sigma={float(sigmas[0]):.6f} last_sigma={float(sigmas[-2]):.6f}",
        flush=True,
    )

    for index in range(steps):
        timestep_value = float(timesteps[index].item() / 1000.0)
        step_started = time.perf_counter()
        latent_array = np.ascontiguousarray(latents.detach().cpu().numpy())
        velocity_array = benchmark_dit_stack(
            caption, latent_array, timestep_value=timestep_value
        )
        velocity = torch.from_numpy(velocity_array).to(device=device, dtype=torch.float32)
        latents = flow_euler_step(
            latents, velocity, sigmas[index].to(device), sigmas[index + 1].to(device)
        )
        if not bool(torch.isfinite(latents).all().item()):
            raise RuntimeError(f"Sampler produced non-finite latents at step {index + 1}")
        print(
            f"[SAMPLE] step={index + 1}/{steps} sigma={float(sigmas[index]):.5f}"
            f"->{float(sigmas[index + 1]):.5f} elapsed_s={time.perf_counter()-step_started:.1f} PASS",
            flush=True,
        )
        del latent_array, velocity_array, velocity
        torch.cuda.empty_cache()
        gc.collect()

    del caption
    gc.collect()
    print("[PIPELINE] sampling_complete; loading FP32 Qwen-Image VAE", flush=True)
    from engine.qwen_image_vae import load_qwen_image_vae, decode_latents, denormalize_from_transformer

    vae, vae_device, vae_dtype = load_qwen_image_vae(device=device)
    with torch.inference_mode():
        raw_latents = denormalize_from_transformer(latents.to(device=vae_device, dtype=vae_dtype))
        decoded = decode_latents(vae, raw_latents)
    if tuple(decoded.shape[-2:]) != (height, width):
        raise RuntimeError(
            f"VAE decoded {tuple(decoded.shape[-2:])}, expected {(height, width)}"
        )
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"krea_t2i_{width}x{height}_{steps}steps.png"
    _save_image(decoded, output_path, width, height)
    print(
        f"[RESULT] PASS_KREA_T2I_IMAGE path={output_path.resolve()} "
        f"size={width}x{height} steps={steps} elapsed_s={time.perf_counter()-started:.1f}",
        flush=True,
    )
    del vae, raw_latents, decoded, latents
    torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}", flush=True)
        if os.environ.get("KREA_DEBUG_TRACEBACK") == "1":
            traceback.print_exc()
        sys.exit(1)
