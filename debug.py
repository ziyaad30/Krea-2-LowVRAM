"""Reusable Krea 2 diagnostics: Qwen-Image VAE image round-trip.

Run from the repository root in PyCharm. With no arguments, an image picker
opens. Latents remain in RAM; only the reconstructed PNG and compact report
are written.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import psutil
import torch
from PIL import Image
from safetensors import safe_open

from engine.qwen_image_vae import (
    decode_latents,
    encode_image,
    load_qwen_image_vae,
    normalize_for_transformer,
    denormalize_from_transformer,
)


def choose_image() -> Path:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askopenfilename(
            title="Select a test image for the Qwen-Image VAE",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.webp *.bmp"),
                ("All files", "*.*"),
            ],
        )
        root.destroy()
        if selected:
            return Path(selected)
    except Exception as exc:
        print(f"[WARN] Image picker unavailable: {type(exc).__name__}: {exc}")
    raise SystemExit("No image selected. Run again with --image <path>.")


def tensor_from_image(path: Path, device: torch.device, dtype: torch.dtype):
    image = Image.open(path).convert("RGB")
    original_size = image.size
    width, height = image.size

    # Qwen-Image VAE spatial compression is 8x. Pad right/bottom (no crop)
    # so the original pixels remain intact, then crop the decoded result back.
    pad_w = (-width) % 8
    pad_h = (-height) % 8
    if pad_w or pad_h:
        canvas = Image.new("RGB", (width + pad_w, height + pad_h))
        canvas.paste(image, (0, 0))
        if pad_w:
            edge = image.crop((width - 1, 0, width, height)).resize((pad_w, height))
            canvas.paste(edge, (width, 0))
        if pad_h:
            edge = canvas.crop((0, height - 1, width + pad_w, height)).resize(
                (width + pad_w, pad_h)
            )
            canvas.paste(edge, (0, height))
        image = canvas

    array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)
    return tensor.to(device=device, dtype=dtype), original_size, (pad_w, pad_h)


def save_reconstruction(tensor: torch.Tensor, output_path: Path, original_size):
    frame = tensor[0, :, 0].float().clamp(-1, 1)
    array = ((frame.permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).round()
    image = Image.fromarray(array.astype(np.uint8), mode="RGB")
    image = image.crop((0, 0, original_size[0], original_size[1]))
    image.save(output_path)


def inspect_checkpoint():
    """Metadata-only checkpoint audit; does not load tensor payloads."""
    from management.settings import QWEN_IMAGE_VAE_PATH
    checkpoint = Path(QWEN_IMAGE_VAE_PATH)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"VAE checkpoint not found: {checkpoint}")

    print("[START] Krea 2 Qwen-Image VAE checkpoint inspection")
    print(f"[CHECKPOINT] {checkpoint}")
    inventory = []
    roots = {}
    with safe_open(str(checkpoint), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            view = handle.get_slice(key)
            shape = list(view.get_shape())
            dtype = str(view.get_dtype())
            inventory.append((key, shape, dtype))
            root = key.split(".", 1)[0]
            roots[root] = roots.get(root, 0) + 1

    print(f"[FILE] tensors={len(inventory)}")
    print("[GROUPS] " + ", ".join(f"{k}:{v}" for k, v in sorted(roots.items())))
    print("[TENSORS] key | shape | dtype")
    for key, shape, dtype in inventory:
        print(f"[TENSOR] {key} | {shape} | {dtype}")

    print("[DIFFUSERS] Building expected state-dict schema on CPU (no checkpoint weights loaded)")
    from diffusers import AutoencoderKLQwenImage
    from engine.qwen_image_vae import _model_config
    model = AutoencoderKLQwenImage(**_model_config())
    expected = model.state_dict()
    exact = sum(1 for key, _, _ in inventory if key in expected)
    expected_shapes = {name: list(tensor.shape) for name, tensor in expected.items()}
    unmatched = [(key, shape) for key, shape, _ in inventory if key not in expected]
    candidate_rows = []
    for key, shape in unmatched:
        candidates = [name for name, target_shape in expected_shapes.items() if target_shape == shape]
        if candidates:
            candidate_rows.append((key, candidates[:4]))
    missing = [key for key in expected if key not in {item[0] for item in inventory}]
    print(f"[COMPARE] checkpoint_tensors={len(inventory)} diffusers_tensors={len(expected)} exact_key_matches={exact}")
    print(f"[COMPARE] unmatched_checkpoint_keys={len(unmatched)} missing_diffusers_keys={len(missing)}")
    print(f"[COMPARE] unmatched_with_shape_candidates={len(candidate_rows)}")
    for key, candidates in candidate_rows[:40]:
        joined = ", ".join(candidates)
        print(f"[SHAPE_CANDIDATE] {key} -> {joined}")
    if len(candidate_rows) > 40:
        print(f"[SHAPE_CANDIDATE] ... {len(candidate_rows) - 40} more omitted")
    print("[RESULT] INSPECTION_COMPLETE (no weights loaded; no files written)")
    del model, expected, expected_shapes

def main():
    parser = argparse.ArgumentParser(description="Qwen-Image VAE round-trip test")
    parser.add_argument("--image", type=Path, help="Input image; opens a picker if omitted")
    parser.add_argument("--roundtrip", action="store_true", help="Run the VAE image round-trip instead of checkpoint inspection")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()

    if not args.roundtrip and args.image is None:
        inspect_checkpoint()
        return

    image_path = args.image or choose_image()
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    device_arg = None if args.device == "auto" else args.device
    process = psutil.Process(os.getpid())
    ram_before = process.memory_info().rss / (1024 ** 2)

    print("[START] Krea 2 Qwen-Image VAE round-trip")
    print(f"[IMAGE] {image_path}")
    print(f"[ENV] torch={torch.__version__} cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[GPU] {torch.cuda.get_device_name(0)}")
        torch.cuda.reset_peak_memory_stats()

    started = time.perf_counter()
    model, device, dtype = load_qwen_image_vae(device=device_arg)
    load_seconds = time.perf_counter() - started
    print(f"[TIME] load={load_seconds:.2f}s")

    image_tensor, original_size, padding = tensor_from_image(image_path, device, dtype)
    print(
        f"[IMAGE] original={original_size[0]}x{original_size[1]} "
        f"padded={image_tensor.shape[-1]}x{image_tensor.shape[-2]} "
        f"padding={padding}"
    )

    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    latents = encode_image(model, image_tensor)
    if device.type == "cuda":
        torch.cuda.synchronize()
    encode_seconds = time.perf_counter() - started

    expected = (image_tensor.shape[-2] // 8, image_tensor.shape[-1] // 8)
    actual = tuple(latents.shape[-2:])
    if latents.shape[1] != 16 or actual != expected:
        raise RuntimeError(
            f"Unexpected latent shape {tuple(latents.shape)}; "
            f"expected 16 channels and spatial size {expected}"
        )

    # Validate the configured latent normalization as a reversible transform.
    normalized = normalize_for_transformer(latents)
    restored = denormalize_from_transformer(normalized)
    norm_error = (restored.float() - latents.float()).abs().max().item()

    print(
        f"[ENCODE] {encode_seconds:.2f}s latent_shape={tuple(latents.shape)} "
        f"raw_min={latents.min().item():.4f} raw_max={latents.max().item():.4f} "
        f"normalized_roundtrip_max_error={norm_error:.6g}"
    )

    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    reconstruction = decode_latents(model, latents)
    if device.type == "cuda":
        torch.cuda.synchronize()
    decode_seconds = time.perf_counter() - started

    output_path = image_path.with_name(image_path.stem + "_qwen_vae_reconstruction.png")
    save_reconstruction(reconstruction, output_path, original_size)

    source = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32)
    result = np.asarray(Image.open(output_path).convert("RGB"), dtype=np.float32)
    diff = np.abs(source - result)
    report = {
        "status": "PASS_ROUNDTRIP",
        "device": str(device),
        "dtype": str(dtype),
        "input": str(image_path),
        "output": str(output_path),
        "input_size": list(original_size),
        "latent_shape": list(latents.shape),
        "load_seconds": round(load_seconds, 3),
        "encode_seconds": round(encode_seconds, 3),
        "decode_seconds": round(decode_seconds, 3),
        "mae_rgb_0_255": round(float(diff.mean()), 4),
        "max_abs_rgb_0_255": round(float(diff.max()), 4),
        "normalization_inverse_max_error": norm_error,
        "ram_before_mb": round(ram_before, 1),
        "ram_after_mb": round(process.memory_info().rss / (1024 ** 2), 1),
        "cuda_peak_allocated_mb": (
            round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
            if device.type == "cuda" else None
        ),
        "cuda_peak_reserved_mb": (
            round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1)
            if device.type == "cuda" else None
        ),
    }
    print("[RESULT] " + json.dumps(report, separators=(",", ":")))

    # Release GPU allocations before exit.
    del reconstruction, latents, normalized, restored, image_tensor, model
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        if os.environ.get("KREA_DEBUG_TRACEBACK") == "1":
            traceback.print_exc()
        sys.exit(1)
