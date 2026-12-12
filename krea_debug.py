"""Krea 2 Turbo real-image VAE-to-DiT diagnostic. Run this file in PyCharm."""

from __future__ import annotations

import gc
import os
import sys
import traceback

from krea_text_encoder import encode_conditioning_isolated


def main():
    print("[START] Krea 2 Turbo real-image VAE-to-DiT diagnostic", flush=True)
    qwen_taps = encode_conditioning_isolated()
    # Import Torch/Krea diagnostics only after the isolated llama.cpp worker exits.
    from debug import (
        benchmark_shared_projection_execution,
        benchmark_dit_stack,
        choose_image,
        tensor_from_image,
    )
    import numpy as np
    import torch
    from engine.qwen_image_vae import encode_image, load_qwen_image_vae, normalize_for_transformer

    print(
        f"[PIPELINE] stage=qwen_complete taps_shape={qwen_taps.shape} "
        "llama_cpp_unloaded=True",
        flush=True,
    )
    caption_conditioning = benchmark_shared_projection_execution(qwen_taps)
    del qwen_taps
    print(f"[PIPELINE] stage=caption_ready shape={caption_conditioning.shape}", flush=True)

    image_path = choose_image()
    print(f"[IMAGE] selected={image_path.name}", flush=True)
    vae, device, dtype = load_qwen_image_vae()
    image_tensor, original_size, padding = tensor_from_image(
        image_path, device, dtype, multiple=16
    )
    print(
        f"[IMAGE] original={original_size[0]}x{original_size[1]} "
        f"vae_input={image_tensor.shape[-1]}x{image_tensor.shape[-2]} "
        f"padding={padding}",
        flush=True,
    )
    with torch.inference_mode():
        raw_latents = encode_image(vae, image_tensor)
        normalized_latents = normalize_for_transformer(raw_latents)
    latent_shape = tuple(normalized_latents.shape)
    image_latents = np.ascontiguousarray(normalized_latents.float().cpu().numpy())
    if latent_shape[1:] != (16, 1, image_tensor.shape[-2] // 8, image_tensor.shape[-1] // 8):
        raise RuntimeError(f"Unexpected VAE latent shape {latent_shape}")
    if not np.isfinite(image_latents).all():
        raise RuntimeError("Normalized VAE latents contain NaN or Inf")
    print(
        f"[VAE] encode=PASS raw_shape={tuple(raw_latents.shape)} "
        f"normalized_shape={latent_shape} finite=True",
        flush=True,
    )

    # Fully release VAE weights and CUDA allocations before loading DiT blocks.
    del raw_latents, normalized_latents, image_tensor, vae
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    print("[PIPELINE] stage=vae_unloaded cuda_cache_cleared=True", flush=True)

    benchmark_dit_stack(caption_conditioning, image_latents)
    del caption_conditioning, image_latents
    gc.collect()
    print("[RESULT] KREA_REAL_IMAGE_VAE_TO_DIT_DIAGNOSTIC_COMPLETE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}", flush=True)
        if os.environ.get("KREA_DEBUG_TRACEBACK") == "1":
            traceback.print_exc()
        sys.exit(1)
