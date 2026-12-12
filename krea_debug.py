"""Krea 2 Turbo text-to-image DiT diagnostic. Run this file in PyCharm."""

from __future__ import annotations

import gc
import os
import sys
import traceback

from krea_text_encoder import encode_conditioning_isolated


def main():
    print("[START] Krea 2 Turbo text-to-image diagnostic", flush=True)
    qwen_taps = encode_conditioning_isolated()

    # Import Torch/Krea diagnostics only after the isolated llama.cpp worker exits.
    from debug import benchmark_shared_projection_execution, benchmark_dit_stack
    import numpy as np
    import torch

    print(
        f"[PIPELINE] stage=qwen_complete taps_shape={qwen_taps.shape} "
        "llama_cpp_unloaded=True",
        flush=True,
    )
    caption_conditioning = benchmark_shared_projection_execution(qwen_taps)
    del qwen_taps
    print(f"[PIPELINE] stage=caption_ready shape={caption_conditioning.shape}", flush=True)

    # Text-to-image starts from Gaussian latent noise, never from an input image.
    # 256x256 output -> 32x32 VAE latent -> 16x16 Krea 2x2 patch grid.
    output_width = 256
    output_height = 256
    latent_width = output_width // 8
    latent_height = output_height // 8
    if latent_width % 2 or latent_height % 2:
        raise ValueError("Output dimensions must produce even VAE latent dimensions.")
    if not torch.cuda.is_available():
        raise RuntimeError("Krea text-to-image diagnostic requires CUDA.")
    device = torch.device("cuda")
    generator = torch.Generator(device=device)
    generator.manual_seed(42)
    noise_latents = torch.randn(
        (1, 16, 1, latent_height, latent_width),
        generator=generator,
        device=device,
        dtype=torch.float32,
    )
    if not bool(torch.isfinite(noise_latents).all().item()):
        raise RuntimeError("Initial T2I noise contains NaN or Inf.")
    noise_array = np.ascontiguousarray(noise_latents.cpu().numpy())
    print(
        f"[T2I_NOISE] output={output_width}x{output_height} "
        f"latent_shape={tuple(noise_latents.shape)} "
        f"patch_grid={latent_height // 2}x{latent_width // 2} "
        f"seed=42 finite=True",
        flush=True,
    )
    del noise_latents, generator
    torch.cuda.empty_cache()

    benchmark_dit_stack(caption_conditioning, noise_array)
    del caption_conditioning, noise_array
    gc.collect()
    print(
        "[RESULT] KREA_T2I_NOISE_TO_DIT_DIAGNOSTIC_COMPLETE "
        "(single diagnostic forward; sampler and VAE decode are next)",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}", flush=True)
        if os.environ.get("KREA_DEBUG_TRACEBACK") == "1":
            traceback.print_exc()
        sys.exit(1)
