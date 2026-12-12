"""Reusable Krea 2 diagnostics and benchmarks.

Press Run in PyCharm with no arguments for the real Q4_K/Q5_K tensor benchmark.
Use --image to run the VAE round-trip, --gguf-only for metadata, or --dtype-only
for synthetic FP16/FP32 GEMMs. Benchmark tensors and latents stay in RAM.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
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



def trim_krea_working_set():
    """Ask Windows to trim this process's working set without flushing CUDA caches."""
    if os.name != "nt":
        return False
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.EmptyWorkingSet.argtypes = [wintypes.HANDLE]
    psapi.EmptyWorkingSet.restype = wintypes.BOOL
    process_handle = kernel32.GetCurrentProcess()
    if not psapi.EmptyWorkingSet(process_handle):
        raise ctypes.WinError(ctypes.get_last_error())
    return True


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


def tensor_from_image(path: Path, device: torch.device, dtype: torch.dtype, multiple: int = 8):
    image = Image.open(path).convert("RGB")
    original_size = image.size
    width, height = image.size

    # Qwen-Image VAE spatial compression is 8x. Pad right/bottom (no crop)
    # so the original pixels remain intact, then crop the decoded result back.
    if multiple <= 0:
        raise ValueError(f"Padding multiple must be positive, got {multiple}")
    pad_w = (-width) % multiple
    pad_h = (-height) % multiple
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
    if not np.isfinite(array).all():
        raise RuntimeError("Refusing to save reconstruction: decoded image contains NaN or Inf values")
    image = Image.fromarray(array.astype(np.uint8), mode="RGB")
    image = image.crop((0, 0, original_size[0], original_size[1]))
    image.save(output_path)


def inspect_checkpoint():
    """Metadata-only strict key/shape audit against the standalone WanVAE."""
    from management.settings import QWEN_IMAGE_VAE_PATH
    from engine.wan_vae import build_krea_vae
    from engine.qwen_image_vae_config import QWEN_IMAGE_VAE_CONFIG

    checkpoint = Path(QWEN_IMAGE_VAE_PATH)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"VAE checkpoint not found: {checkpoint}")

    print("[START] Krea 2 standalone WanVAE checkpoint audit")
    inventory = {}
    with safe_open(str(checkpoint), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            view = handle.get_slice(key)
            inventory[key] = tuple(view.get_shape())

    with torch.device("meta"):
        model = build_krea_vae(QWEN_IMAGE_VAE_CONFIG)
    expected = {key: tuple(value.shape) for key, value in model.state_dict().items()}
    missing = sorted(set(expected) - set(inventory))
    unexpected = sorted(set(inventory) - set(expected))
    mismatched = [
        (key, inventory[key], expected[key])
        for key in sorted(set(inventory) & set(expected))
        if inventory[key] != expected[key]
    ]
    print(f"[CHECKPOINT] tensors={len(inventory)}")
    print(f"[MODEL] tensors={len(expected)} architecture=Comfy-WanVAE")
    print(f"[AUDIT] missing={len(missing)} unexpected={len(unexpected)} shape_mismatch={len(mismatched)}")
    if missing:
        print(f"[MISSING_SAMPLE] {missing[:5]}")
    if unexpected:
        print(f"[UNEXPECTED_SAMPLE] {unexpected[:5]}")
    if mismatched:
        print(f"[SHAPE_MISMATCH_SAMPLE] {mismatched[:5]}")
    status = "PASS_STRICT_SCHEMA" if not (missing or unexpected or mismatched) else "FAIL_SCHEMA"
    print(f"[RESULT] {status} (metadata only; no weights loaded; no files written)")
    del model




def inspect_transformer_gguf():
    """Metadata-only GGUF inventory. Tensor payloads remain memory-mapped and untouched."""
    from management.settings import KREA_TRANSFORMER_GGUF_PATH
    path = Path(KREA_TRANSFORMER_GGUF_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"Krea transformer GGUF not found: {path}")
    try:
        from gguf import GGUFReader
    except ImportError as exc:
        raise RuntimeError("GGUF reader is not installed. Install project requirements (gguf package), then press Run again.") from exc
    print("[START] Krea 2 Turbo GGUF metadata inspection")
    print(f"[FILE] {path}")
    print(f"[SIZE] {path.stat().st_size / (1024 ** 3):.3f} GiB")
    reader = GGUFReader(str(path), mode="r")
    fields, tensors = reader.fields, reader.tensors
    def metadata_value(key):
        field = fields.get(key)
        if field is None: return None
        try:
            value = field.contents()
            if isinstance(value, list) and len(value) > 12: return f"<array length={len(value)}>"
            value = str(value)
            return value if len(value) <= 180 else value[:177] + "..."
        except Exception: return "<unreadable>"
    preferred = ["general.architecture", "general.name", "general.file_type", "general.quantization_version"]
    architecture = metadata_value("general.architecture")
    if architecture:
        prefix = architecture + "."
        preferred.extend(key for key in fields if key.startswith(prefix) and re.search(
            r"(block_count|embedding_length|feed_forward_length|attention\.head_count|head_count|context_length|expert_count|expert_used_count|projection_dim|patch_size|in_channels|out_channels)", key))
    print(f"[GGUF] version={metadata_value('GGUF.version')} metadata_fields={len(fields)} tensors={len(tensors)}")
    for key in dict.fromkeys(preferred):
        value = metadata_value(key)
        if value is not None: print(f"[META] {key}={value}")
    type_bytes, type_counts = {}, {}
    block_tensors, block_bytes = {}, {}
    shared_tensors = []
    block_pattern = re.compile(r"^blocks\.(\d+)\.(.+)$")
    total_tensor_bytes = 0
    for tensor in tensors:
        qtype, size = tensor.tensor_type.name, int(tensor.n_bytes)
        type_bytes[qtype] = type_bytes.get(qtype, 0) + size
        type_counts[qtype] = type_counts.get(qtype, 0) + 1
        total_tensor_bytes += size
        match = block_pattern.match(tensor.name)
        if match:
            idx = int(match.group(1))
            block_tensors.setdefault(idx, []).append(tensor)
            block_bytes[idx] = block_bytes.get(idx, 0) + size
        else:
            shared_tensors.append(tensor)

    print(f"[TENSORS] payload_bytes={total_tensor_bytes} payload_gib={total_tensor_bytes / (1024 ** 3):.3f}")
    print("[QUANT] " + ", ".join(f"{name}: {count} tensors, {type_bytes[name] / (1024 ** 2):.1f} MiB" for name, count in sorted(type_counts.items(), key=lambda item: type_bytes[item[0]], reverse=True)))
    if block_tensors:
        ids = sorted(block_tensors)
        contiguous = ids == list(range(ids[0], ids[-1] + 1))
        print(f"[BLOCKS] detected={len(ids)} index_range={ids[0]}..{ids[-1]} contiguous={contiguous}")
        print("[BLOCK_MAP] " + " | ".join(
            f"{idx}:{len(block_tensors[idx])}t/{block_bytes[idx] / (1024 ** 2):.1f}MiB"
            for idx in ids
        ))
        representative = block_tensors[ids[0]]
        print(f"[BLOCK_{ids[0]}_TENSORS] count={len(representative)}")
        for tensor in representative:
            print(f"[BT] {tensor.name} shape={tuple(int(v) for v in tensor.shape)} type={tensor.tensor_type.name} bytes={int(tensor.n_bytes)}")
        category_patterns = {
            "attention": re.compile(r"attn|attention|qkv|\.q\.|\.k\.|\.v\.|\.o\."),
            "normalization": re.compile(r"norm|scale"),
            "modulation": re.compile(r"mod|ada"),
            "feed_forward": re.compile(r"ff|mlp|feed|linear|\.fc"),
        }
        category_counts = {name: 0 for name in category_patterns}
        for tensor in representative:
            relative_name = block_pattern.match(tensor.name).group(2).lower()
            for name, pattern in category_patterns.items():
                if pattern.search(relative_name):
                    category_counts[name] += 1
        print("[BLOCK_GROUPS] " + " ".join(f"{name}={count}" for name, count in category_counts.items()))
    else:
        print("[BLOCKS] no tensors matched the Qwen Image blocks.N naming pattern")
    shared_bytes = sum(int(t.n_bytes) for t in shared_tensors)
    print(f"[SHARED] tensors={len(shared_tensors)} payload_mib={shared_bytes / (1024 ** 2):.1f}")
    for tensor in shared_tensors[:24]:
        print(f"[ST] {tensor.name} shape={tuple(int(v) for v in tensor.shape)} type={tensor.tensor_type.name} bytes={int(tensor.n_bytes)}")
    print("[RESULT] PASS_GGUF_METADATA_ONLY (no model weights loaded; no files written)")
    del tensors, reader


def benchmark_transformer_dtypes():
    """Compare CUDA FP16 and FP32 GEMMs using dimensions from the actual GGUF blocks."""
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires CUDA; no CPU fallback is reported as a GPU result.")
    device = torch.device("cuda")
    print("[START] Krea 2 transformer compute dtype benchmark")
    props = torch.cuda.get_device_properties(0)
    print(f"[GPU] {torch.cuda.get_device_name(0)}")
    print(f"[GPU] capability={props.major}.{props.minor} total_vram_mib={props.total_memory / (1024 ** 2):.0f}")
    print(f"[ENV] torch={torch.__version__} cuda={torch.version.cuda} tf32_matmul={torch.backends.cuda.matmul.allow_tf32}")
    print("[NOTE] Synthetic GEMMs use real GGUF projection dimensions; GGUF weights are not loaded.")
    print("[NOTE] This isolates GPU compute dtype speed, not full-model generation speed.")

    cases = [
        ("attention_6144x6144", 6144, 6144),
        ("mlp_up_6144x16384", 6144, 16384),
        ("mlp_down_16384x6144", 16384, 6144),
    ]
    token_counts = (64, 256)
    results = []
    torch.cuda.empty_cache()

    for label, in_features, out_features in cases:
        for tokens in token_counts:
            print(f"[CASE] {label} tokens={tokens}")
            x32 = torch.randn((tokens, in_features), device=device, dtype=torch.float32)
            w32 = torch.randn((in_features, out_features), device=device, dtype=torch.float32)
            case_outputs = {}
            for dtype_name, dtype in (("fp32", torch.float32), ("fp16", torch.float16)):
                x = x32 if dtype == torch.float32 else x32.to(dtype)
                weight = w32 if dtype == torch.float32 else w32.to(dtype)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                try:
                    # CUDA events time batches of launches, reducing Python
                    # synchronization overhead in these short matrix tests.
                    for _warmup in range(5):
                        output = torch.matmul(x, weight)
                    torch.cuda.synchronize()
                    timings = []
                    output = None
                    for _repeat in range(5):
                        start_event = torch.cuda.Event(enable_timing=True)
                        end_event = torch.cuda.Event(enable_timing=True)
                        start_event.record()
                        for _iteration in range(5):
                            output = torch.matmul(x, weight)
                        end_event.record()
                        end_event.synchronize()
                        timings.append(start_event.elapsed_time(end_event) / 5.0)
                    median_ms = float(np.median(timings))
                    if not torch.isfinite(output).all().item():
                        raise RuntimeError(f"{dtype_name} produced non-finite output")
                    case_outputs[dtype_name] = output.float()
                    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                    print(f"[TIMING] {dtype_name} median_ms={median_ms:.3f} peak_allocated_mib={peak_mb:.1f} samples_ms={[round(v, 3) for v in timings]}")
                    results.append({"case": label, "tokens": tokens, "dtype": dtype_name, "median_ms": median_ms})
                    del output
                finally:
                    if dtype == torch.float16:
                        del weight, x
                    torch.cuda.empty_cache()

            fp32_output = case_outputs["fp32"]
            fp16_output = case_outputs["fp16"]
            abs_error = (fp16_output - fp32_output).abs()
            mae = float(abs_error.mean().item())
            max_error = float(abs_error.max().item())
            fp32_ms = next(r["median_ms"] for r in results if r["case"] == label and r["tokens"] == tokens and r["dtype"] == "fp32")
            fp16_ms = next(r["median_ms"] for r in results if r["case"] == label and r["tokens"] == tokens and r["dtype"] == "fp16")
            print(f"[COMPARE] fp16_vs_fp32_max_abs={max_error:.6g} mean_abs={mae:.6g} speedup={fp32_ms / fp16_ms:.3f}x")
            del fp32_output, fp16_output, abs_error, x32, w32
            torch.cuda.empty_cache()

    faster = sum(1 for r in results if r["dtype"] == "fp16" and r["median_ms"] < next(
        other["median_ms"] for other in results
        if other["case"] == r["case"] and other["tokens"] == r["tokens"] and other["dtype"] == "fp32"
    ))
    print(f"[SUMMARY] fp16_faster_cases={faster}/{len(cases) * len(token_counts)}")
    print("[RESULT] PASS_DTYPE_BENCHMARK (synthetic projection GEMMs; no model weights loaded; no files written)")


def benchmark_real_gguf_tensors():
    """Dequantize one real Q5_K and one real Q4_K projection, then benchmark CUDA compute."""
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires CUDA.")
    from management.settings import KREA_TRANSFORMER_GGUF_PATH
    from gguf import GGUFReader
    from gguf.quants import dequantize

    path = Path(KREA_TRANSFORMER_GGUF_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"Krea transformer GGUF not found: {path}")

    process = psutil.Process(os.getpid())
    device = torch.device("cuda")
    print("[START] Krea real GGUF tensor dequantization + CUDA benchmark")
    print(f"[FILE] {path.name} size_gib={path.stat().st_size / (1024 ** 3):.3f}")
    print(f"[GPU] {torch.cuda.get_device_name(0)} capability={torch.cuda.get_device_capability(0)} vram_mib={torch.cuda.get_device_properties(0).total_memory / (1024 ** 2):.0f}")
    print(f"[ENV] torch={torch.__version__} cuda={torch.version.cuda} tf32_matmul={torch.backends.cuda.matmul.allow_tf32}")
    print("[NOTE] Reads and dequantizes one real GGUF projection at a time; no model-wide load and no files written.")

    reader = GGUFReader(str(path), mode="r")
    q5 = next((t for t in reader.tensors if t.name == "blocks.0.attn.wo.weight" and t.tensor_type.name == "Q5_K"), None)
    if q5 is None:
        q5 = next((t for t in reader.tensors if t.name.startswith("blocks.") and t.tensor_type.name == "Q5_K" and len(t.shape) == 2), None)
    q4 = next((t for t in reader.tensors if t.name.startswith("blocks.") and t.tensor_type.name == "Q4_K" and len(t.shape) == 2 and min(int(v) for v in t.shape) >= 1024), None)
    selected = [t for t in (q5, q4) if t is not None]
    if len(selected) != 2:
        raise RuntimeError(f"Could not find both representative Q5_K and Q4_K block matrices (Q5_K={q5 is not None}, Q4_K={q4 is not None}).")

    all_results = []
    for tensor in selected:
        print(f"[TENSOR] {tensor.name} quant={tensor.tensor_type.name} gguf_shape={tuple(int(v) for v in tensor.shape)} quant_bytes_mib={tensor.n_bytes / (1024 ** 2):.1f}")
        ram_before = process.memory_info().rss / (1024 ** 2)
        started = time.perf_counter()
        matrix = dequantize(tensor.data, tensor.tensor_type)
        dequant_seconds = time.perf_counter() - started
        if matrix.ndim != 2 or not np.isfinite(matrix).all():
            raise RuntimeError(f"Dequantized tensor is invalid: shape={matrix.shape}")
        matrix = np.ascontiguousarray(matrix, dtype=np.float32)
        weight_cpu = torch.from_numpy(matrix)
        print(f"[DEQUANT] shape={tuple(matrix.shape)} dtype={matrix.dtype} bytes_mib={matrix.nbytes / (1024 ** 2):.1f} time_s={dequant_seconds:.3f} finite=True ram_delta_mib={process.memory_info().rss / (1024 ** 2) - ram_before:.1f}")

        token_results = {}
        for tokens in (64, 256):
            x_cpu = torch.randn((tokens, weight_cpu.shape[1]), dtype=torch.float32)
            outputs = {}
            for dtype_name, dtype in (("fp32", torch.float32), ("fp16", torch.float16)):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                weight_gpu = weight_cpu.to(device=device, dtype=dtype)
                x_gpu = x_cpu.to(device=device, dtype=dtype)
                torch.cuda.synchronize()
                transfer_ms = (time.perf_counter() - started) * 1000.0

                for _ in range(5):
                    output = torch.nn.functional.linear(x_gpu, weight_gpu)
                torch.cuda.synchronize()
                samples = []
                for _repeat in range(5):
                    start_event = torch.cuda.Event(enable_timing=True)
                    end_event = torch.cuda.Event(enable_timing=True)
                    start_event.record()
                    for _iteration in range(5):
                        output = torch.nn.functional.linear(x_gpu, weight_gpu)
                    end_event.record()
                    end_event.synchronize()
                    samples.append(start_event.elapsed_time(end_event) / 5.0)

                if not torch.isfinite(output).all().item():
                    raise RuntimeError(f"{dtype_name} produced non-finite output for {tensor.name}")
                outputs[dtype_name] = output.float().cpu()
                peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
                median_ms = float(np.median(samples))
                print(f"[RUN] tokens={tokens} dtype={dtype_name} transfer_ms={transfer_ms:.2f} gemm_median_ms={median_ms:.3f} peak_allocated_mib={peak_mib:.1f}")
                token_results[dtype_name] = median_ms
                del output, weight_gpu, x_gpu
                torch.cuda.empty_cache()

            error = (outputs["fp16"] - outputs["fp32"]).abs()
            print(f"[COMPARE] tokens={tokens} fp16_vs_fp32_max_abs={error.max().item():.6g} mean_abs={error.mean().item():.6g} fp32_over_fp16_time={token_results['fp16'] / token_results['fp32']:.3f}x")
            all_results.append((tensor.name, tokens, token_results["fp32"], token_results["fp16"]))
            del x_cpu, outputs, error

        del weight_cpu, matrix
        torch.cuda.empty_cache()

    del reader
    fp16_faster = sum(1 for _, _, fp32_ms, fp16_ms in all_results if fp16_ms < fp32_ms)
    print(f"[SUMMARY] fp16_faster_cases={fp16_faster}/{len(all_results)}")
    print("[RESULT] PASS_REAL_GGUF_TENSOR_BENCH (two actual quantized tensors; one-at-a-time dequantization; no files written)")


def benchmark_tiled_gguf_execution():
    """Compare full dequantization with row-tiled dequantize-and-linear on real GGUF tensors."""
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires CUDA.")
    from management.settings import KREA_TRANSFORMER_GGUF_PATH
    from gguf import GGUFReader
    from gguf.quants import dequantize

    path = Path(KREA_TRANSFORMER_GGUF_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"Krea transformer GGUF not found: {path}")
    reader = GGUFReader(str(path), mode="r")
    tensors = [
        next((t for t in reader.tensors if t.name == "blocks.0.attn.wo.weight" and t.tensor_type.name == "Q5_K"), None),
        next((t for t in reader.tensors if t.name.startswith("blocks.") and t.tensor_type.name == "Q4_K" and len(t.shape) == 2 and min(int(v) for v in t.shape) >= 1024), None),
    ]
    if any(t is None for t in tensors):
        raise RuntimeError("Could not locate representative Q5_K and Q4_K projection tensors.")

    device = torch.device("cuda")
    process = psutil.Process(os.getpid())
    print("[START] Krea tiled GGUF execution benchmark")
    print(f"[GPU] {torch.cuda.get_device_name(0)} vram_mib={torch.cuda.get_device_properties(0).total_memory / (1024 ** 2):.0f}")
    print("[NOTE] Real quantized rows are dequantized in tiles; compare against full FP32 reference.")
    all_passed = True

    for tensor in tensors:
        raw = tensor.data
        if raw.ndim != 2:
            raise RuntimeError(f"Expected row-packed 2D GGUF data for {tensor.name}; got {raw.shape}")
        print(f"[TENSOR] {tensor.name} {tensor.tensor_type.name} packed_shape={raw.shape}")
        tokens = 64
        # Square projections in this checkpoint: packed rows map directly to output rows.
        x_cpu = torch.randn((tokens, 6144), dtype=torch.float32)
        x_gpu = x_cpu.to(device)
        rss_start = process.memory_info().rss / (1024 ** 2)

        started = time.perf_counter()
        full_weight_np = dequantize(raw, tensor.tensor_type)
        full_weight = torch.from_numpy(np.ascontiguousarray(full_weight_np, dtype=np.float32))
        dequant_ms = (time.perf_counter() - started) * 1000.0
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        full_gpu = full_weight.to(device)
        torch.cuda.synchronize()
        transfer_ms = (time.perf_counter() - started) * 1000.0
        started = time.perf_counter()
        reference = torch.nn.functional.linear(x_gpu, full_gpu).cpu()
        torch.cuda.synchronize()
        full_gemm_ms = (time.perf_counter() - started) * 1000.0
        full_peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"[FULL] dequant_ms={dequant_ms:.1f} transfer_ms={transfer_ms:.1f} gemm_ms={full_gemm_ms:.1f} gpu_peak_mib={full_peak:.1f} expanded_mib={full_weight.numel() * 4 / (1024 ** 2):.1f}")

        del full_gpu, full_weight, full_weight_np
        torch.cuda.empty_cache()

        for tile_rows in (64, 128, 256, 512):
            torch.cuda.reset_peak_memory_stats()
            tile_outputs = []
            tile_dequant_ms = tile_transfer_ms = tile_gemm_ms = 0.0
            rss_peak = process.memory_info().rss / (1024 ** 2)
            started_total = time.perf_counter()
            for start in range(0, raw.shape[0], tile_rows):
                stop = min(start + tile_rows, raw.shape[0])
                t0 = time.perf_counter()
                tile_np = dequantize(raw[start:stop], tensor.tensor_type)
                tile = torch.from_numpy(np.ascontiguousarray(tile_np, dtype=np.float32))
                tile_dequant_ms += (time.perf_counter() - t0) * 1000.0
                rss_peak = max(rss_peak, process.memory_info().rss / (1024 ** 2))

                t0 = time.perf_counter()
                tile_gpu = tile.to(device)
                torch.cuda.synchronize()
                tile_transfer_ms += (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                part = torch.nn.functional.linear(x_gpu, tile_gpu)
                torch.cuda.synchronize()
                tile_gemm_ms += (time.perf_counter() - t0) * 1000.0
                tile_outputs.append(part.cpu())
                del tile_np, tile, tile_gpu, part
            total_ms = (time.perf_counter() - started_total) * 1000.0
            tiled = torch.cat(tile_outputs, dim=1)
            max_error = float((tiled - reference).abs().max().item())
            mean_error = float((tiled - reference).abs().mean().item())
            peak_gpu = torch.cuda.max_memory_allocated() / (1024 ** 2)
            passed = torch.allclose(tiled, reference, rtol=1e-4, atol=1e-4)
            all_passed = all_passed and passed
            print(f"[TILE] rows={tile_rows} total_ms={total_ms:.1f} dequant_ms={tile_dequant_ms:.1f} transfer_ms={tile_transfer_ms:.1f} gemm_ms={tile_gemm_ms:.1f} gpu_peak_mib={peak_gpu:.1f} host_peak_delta_mib={rss_peak-rss_start:.1f} max_err={max_error:.6g} {'PASS' if passed else 'FAIL'}")
            del tile_outputs, tiled
            torch.cuda.empty_cache()

        del reference, x_cpu, x_gpu
        torch.cuda.empty_cache()

    del reader
    print(f"[RESULT] {'PASS' if all_passed else 'FAIL'}_TILED_GGUF_EXECUTION (real Q4_K/Q5_K tensors; no files written)")


def benchmark_parallel_tiled_dequant():
    """Find a practical CPU worker/tile-size combination for real GGUF weights."""
    from concurrent.futures import ThreadPoolExecutor
    from management.settings import KREA_TRANSFORMER_GGUF_PATH
    from gguf import GGUFReader
    from gguf.quants import dequantize

    path = Path(KREA_TRANSFORMER_GGUF_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"Krea transformer GGUF not found: {path}")
    reader = GGUFReader(str(path), mode="r")
    tensors = [
        next((t for t in reader.tensors if t.name == "blocks.0.attn.wo.weight" and t.tensor_type.name == "Q5_K"), None),
        next((t for t in reader.tensors if t.name.startswith("blocks.") and t.tensor_type.name == "Q4_K" and len(t.shape) == 2 and min(int(v) for v in t.shape) >= 1024), None),
    ]
    if any(t is None for t in tensors):
        raise RuntimeError("Could not locate representative Q4_K/Q5_K projections.")

    process = psutil.Process(os.getpid())
    print("[START] Krea tiled dequant tuning benchmark")
    print("[NOTE] 3 repeats; workers=1/2/4; tile_rows=128/256/512; bounded in-flight tiles.")
    passed_all = True
    for tensor in tensors:
        raw = tensor.data
        reference = dequantize(raw, tensor.tensor_type)
        print(f"[TENSOR] {tensor.name} {tensor.tensor_type.name}")
        best = None
        for tile_rows in (128, 256, 512):
            ranges = [(i, min(i + tile_rows, raw.shape[0])) for i in range(0, raw.shape[0], tile_rows)]
            for workers in (1, 2, 4):
                rss_start = process.memory_info().rss / (1024 ** 2)
                rss_peak = rss_start
                max_error = 0.0
                samples = []
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for _repeat in range(3):
                        started = time.perf_counter()
                        for offset in range(0, len(ranges), workers):
                            batch = ranges[offset:offset + workers]
                            futures = [
                                pool.submit(dequantize, raw[a:b], tensor.tensor_type)
                                for a, b in batch
                            ]
                            for (a, b), future in zip(batch, futures):
                                tile = future.result()
                                max_error = max(max_error, float(np.max(np.abs(tile - reference[a:b]))))
                                rss_peak = max(rss_peak, process.memory_info().rss / (1024 ** 2))
                                del tile
                        samples.append((time.perf_counter() - started) * 1000.0)
                median_ms = float(np.median(samples))
                passed = max_error <= 1e-6
                passed_all = passed_all and passed
                candidate = (median_ms, workers, tile_rows)
                if best is None or candidate[0] < best[0]:
                    best = candidate
                print(f"[RUN] tile={tile_rows} workers={workers} median_ms={median_ms:.1f} host_peak_delta_mib={rss_peak-rss_start:.1f} err={max_error:.3g} {'PASS' if passed else 'FAIL'}")
        print(f"[BEST] tile={best[2]} workers={best[1]} median_ms={best[0]:.1f}")
        del reference
    del reader
    print(f"[RESULT] {'PASS' if passed_all else 'FAIL'}_TILED_DEQUANT_TUNING (Q4_K/Q5_K; no files written)")




def benchmark_shared_tensor_dequantization():
    """Dequantize every non-block GGUF tensor one at a time and validate it."""
    from management.settings import KREA_TRANSFORMER_GGUF_PATH
    from gguf import GGUFReader
    from gguf.quants import dequantize
    import gc

    path = Path(KREA_TRANSFORMER_GGUF_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"Krea transformer GGUF not found: {path}")
    reader = GGUFReader(str(path), mode="r")
    block_pattern = re.compile(r"^blocks\.\d+\.")
    shared = [t for t in reader.tensors if not block_pattern.match(t.name)]
    process = psutil.Process(os.getpid())
    rss_start = process.memory_info().rss
    peak_rss = rss_start
    group_stats = {}
    shape_lines = []
    fusion_schemas = {"layerwise": None, "refiner": None}
    failures = []
    started = time.perf_counter()

    for index, tensor in enumerate(shared, 1):
        name = tensor.name
        if name.startswith("txtfusion.layerwise_blocks."):
            group_name = "txtfusion.layerwise"
        elif name.startswith("txtfusion.refiner_blocks."):
            group_name = "txtfusion.refiner"
        elif name == "txtfusion.projector.weight":
            group_name = "txtfusion.projector"
        else:
            group_name = name.split(".", 1)[0]
        shape = tuple(int(v) for v in tensor.shape)
        if group_name in ("txtfusion.layerwise", "txtfusion.refiner"):
            relative = name.split(".", 3)[-1]
            fusion_schemas["layerwise" if group_name.endswith("layerwise") else "refiner"] = fusion_schemas["layerwise" if group_name.endswith("layerwise") else "refiner"] or []
            fusion_schemas["layerwise" if group_name.endswith("layerwise") else "refiner"].append((relative, shape, tensor.tensor_type.name))
        else:
            shape_lines.append((name, shape, tensor.tensor_type.name))
        stats = group_stats.setdefault(group_name, {
            "count": 0, "bytes": 0, "expanded": 0, "ms": 0.0, "finite": True
        })
        tensor_started = time.perf_counter()
        raw = tensor.data
        if tensor.tensor_type.name.startswith("Q"):
            array = dequantize(raw, tensor.tensor_type)
        else:
            array = np.asarray(raw, dtype=np.float32)
        array = np.asarray(array)
        expected_elements = int(np.prod(tensor.shape))
        valid_shape = array.size == expected_elements
        finite = bool(np.isfinite(array).all()) if valid_shape else False
        elapsed_ms = (time.perf_counter() - tensor_started) * 1000.0
        stats["count"] += 1
        stats["bytes"] += int(tensor.n_bytes)
        stats["expanded"] += int(array.nbytes)
        stats["ms"] += elapsed_ms
        stats["finite"] = stats["finite"] and finite and valid_shape
        if not (finite and valid_shape):
            failures.append(name)
        peak_rss = max(peak_rss, process.memory_info().rss)
        del array, raw
        if index % 10 == 0:
            gc.collect()
            print(f"[PROGRESS] shared={index}/{len(shared)} ram_mib={process.memory_info().rss/(1024**2):.0f}", flush=True)

    elapsed = time.perf_counter() - started
    for name, shape, qtype in shape_lines:
        print(f"[SHAPE] {name} shape={shape} type={qtype}")
    for kind, entries in fusion_schemas.items():
        if entries:
            print(f"[FUSION_SCHEMA] {kind} tensors={len(entries)} " +
                  " ".join(f"{name}:{shape}:{qtype}" for name, shape, qtype in sorted(entries) if name.startswith("attn.") or name.startswith("mlp.")))
    for group_name, stats in group_stats.items():
        print(
            f"[GROUP] {group_name} tensors={stats['count']} "
            f"packed_mib={stats['bytes']/(1024**2):.1f} "
            f"expanded_mib={stats['expanded']/(1024**2):.1f} "
            f"dequant_ms={stats['ms']:.0f} finite={stats['finite']}"
        )
    passed = len(shared) == 68 and not failures and all(s["finite"] for s in group_stats.values())
    print(
        f"[RESULT] {'PASS' if passed else 'FAIL'}_SHARED_DEQUANT "
        f"tensors={len(shared)} peak_ram_delta_mib={(peak_rss-rss_start)/(1024**2):.0f} "
        f"elapsed_s={elapsed:.1f} failures={len(failures)}"
    )
    del shared, reader
    gc.collect()


def benchmark_shared_projection_execution(conditioning_input=None, lora_state=None, lora_scale=1.0):
    """Validate shared matrices and execute Krea conditioning; accepts real [seq,12,2560] Qwen taps."""
    from management.settings import KREA_TRANSFORMER_GGUF_PATH
    from gguf import GGUFReader
    from gguf.quants import dequantize
    import gc

    if not torch.cuda.is_available():
        raise RuntimeError("Shared projection execution requires CUDA.")
    path = Path(KREA_TRANSFORMER_GGUF_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"Krea transformer GGUF not found: {path}")
    reader = GGUFReader(str(path), mode="r")
    block_pattern = re.compile(r"^blocks\.\d+\.")
    shared = [t for t in reader.tensors if not block_pattern.match(t.name)]
    by_name = {t.name: t for t in shared}
    matrices = [t for t in shared if len(t.shape) == 2 and t.name != "txtfusion.projector.weight"]
    device = torch.device("cuda")
    token_count = 64
    tile_rows = 128
    groups = {}
    failures = []
    peak_vram = 0
    started = time.perf_counter()

    def logical_weight(tensor):
        return np.array(dequantize(tensor.data, tensor.tensor_type), dtype=np.float32, order="C", copy=True)

    def run_tiled(weight_np, x):
        out_features, in_features = weight_np.shape
        if x.shape[-1] != in_features:
            raise RuntimeError(f"linear input mismatch: x={tuple(x.shape)} weight={weight_np.shape}")
        pieces = []
        for row_start in range(0, out_features, tile_rows):
            tile_np = np.array(weight_np[row_start:row_start + tile_rows], dtype=np.float32, order="C", copy=True)
            tile = torch.from_numpy(tile_np).to(device=device)
            pieces.append(torch.nn.functional.linear(x, tile))
            del tile_np, tile
        return torch.cat(pieces, dim=-1)

    # Keep the existing all-shared projection coverage.
    for index, tensor in enumerate(matrices, 1):
        name = tensor.name
        group_name = (
            "txtfusion.layerwise" if name.startswith("txtfusion.layerwise_blocks.")
            else "txtfusion.refiner" if name.startswith("txtfusion.refiner_blocks.")
            else name.split(".", 1)[0]
        )
        stats = groups.setdefault(group_name, {"projections": 0, "rows": 0, "finite": True, "ms": 0.0})
        weight_np = logical_weight(tensor)
        out_features, in_features = map(int, weight_np.shape)
        x = torch.randn((token_count, in_features), device=device, dtype=torch.float32)
        projection_started = time.perf_counter()
        output = run_tiled(weight_np, x)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - projection_started) * 1000.0
        finite = bool(torch.isfinite(output).all().item())
        peak_vram = max(peak_vram, torch.cuda.max_memory_allocated(device))
        stats["projections"] += 1
        stats["rows"] += out_features
        stats["finite"] = stats["finite"] and finite
        stats["ms"] += elapsed_ms
        if not finite:
            failures.append(name)
        del x, output, weight_np
        if index % 6 == 0:
            gc.collect()
        print(f"[PROGRESS] shared_projections={index}/{len(matrices)}", flush=True)

    def load_layer(prefix):
        layer = {}
        for tensor_name, tensor in by_name.items():
            if tensor_name.startswith(prefix):
                if len(tensor.shape) == 2:
                    arr = logical_weight(tensor)
                else:
                    arr = np.array(tensor.data, dtype=np.float32, copy=True)
                layer[tensor_name[len(prefix):]] = torch.from_numpy(
                    np.array(arr, dtype=np.float32, order="C", copy=True)
                ).to(device=device)
                del arr
        return layer

    adapter_modules = (
        "attn.gate", "attn.wk", "attn.wo", "attn.wq",
        "attn.wv", "mlp.down", "mlp.gate", "mlp.up",
    )

    def load_adapter_layer(adapter_prefix, layer):
        adapters = {}
        if lora_state is None:
            return adapters
        for module in adapter_modules:
            target = f"diffusion_model.{adapter_prefix}{module}"
            a_key, b_key = target + ".lora_A.weight", target + ".lora_B.weight"
            if a_key not in lora_state or b_key not in lora_state:
                raise RuntimeError(f"Mystic LoRA is missing text-fusion adapter pair for {target}")
            a_cpu, b_cpu = lora_state[a_key], lora_state[b_key]
            base_weight = layer[module + ".weight"]
            if (
                a_cpu.ndim != 2 or b_cpu.ndim != 2
                or a_cpu.shape[0] != b_cpu.shape[1]
                or a_cpu.shape[1] != base_weight.shape[1]
                or b_cpu.shape[0] != base_weight.shape[0]
            ):
                raise RuntimeError(
                    f"Mystic text-fusion LoRA dimensions mismatch for {target}: "
                    f"A={tuple(a_cpu.shape)} B={tuple(b_cpu.shape)} "
                    f"base={tuple(base_weight.shape)}"
                )
            adapters[module + ".weight"] = (
                a_cpu.to(device=device, dtype=torch.float32),
                b_cpu.to(device=device, dtype=torch.float32),
            )
        if len(adapters) != 8:
            raise RuntimeError(f"Expected 8 Mystic text-fusion adapters, found {len(adapters)}")
        print(f"[LORA] text_fusion={adapter_prefix.rstrip('.')} adapters={len(adapters)}/8", flush=True)
        return adapters

    def linear(x, layer, key, adapter_weights=None):
        result = torch.nn.functional.linear(x, layer[key])
        adapter = adapter_weights.get(key) if adapter_weights is not None else None
        if adapter is not None:
            low_rank = torch.nn.functional.linear(x, adapter[0])
            update = torch.nn.functional.linear(low_rank, adapter[1])
            result = result + update * float(lora_scale)
        return result

    def rms(x, scale):
        x32 = x.float()
        return (x32 * torch.rsqrt(x32.square().mean(dim=-1, keepdim=True) + 1.0e-5)
                * (scale.float() + 1.0)).to(x.dtype)

    def fusion_block(x, layer, adapter_prefix):
        adapter_weights = load_adapter_layer(adapter_prefix, layer)
        h = rms(x, layer["prenorm.scale"])
        q = linear(h, layer, "attn.wq.weight", adapter_weights).view(*h.shape[:-1], 20, 128).transpose(1, 2)
        k = linear(h, layer, "attn.wk.weight", adapter_weights).view(*h.shape[:-1], 20, 128).transpose(1, 2)
        v = linear(h, layer, "attn.wv.weight", adapter_weights).view(*h.shape[:-1], 20, 128).transpose(1, 2)
        q = rms(q, layer["attn.qknorm.qnorm.scale"])
        k = rms(k, layer["attn.qknorm.knorm.scale"])
        a = torch.nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        a = a.transpose(1, 2).contiguous().view(*h.shape)
        a = a * torch.sigmoid(linear(h, layer, "attn.gate.weight", adapter_weights))
        x = x + linear(a, layer, "attn.wo.weight", adapter_weights)
        h = rms(x, layer["postnorm.scale"])
        gated = linear(h, layer, "mlp.gate.weight", adapter_weights)
        up = linear(h, layer, "mlp.up.weight", adapter_weights)
        x = x + linear(torch.nn.functional.silu(gated) * up, layer, "mlp.down.weight", adapter_weights)
        del adapter_weights
        return x

    # The reference path: 12 encoder taps -> 2 layerwise blocks -> 12:1
    # learned layer projector -> 2 token-refiner blocks -> txtmlp.
    batch, text_dim, tap_layers = 1, 2560, 12
    if conditioning_input is None:
        seq = 8
        feats = torch.randn((batch, seq, tap_layers, text_dim), device=device, dtype=torch.float32)
        input_kind = "synthetic_fallback"
    else:
        source = np.asarray(conditioning_input, dtype=np.float32)
        if source.ndim != 3 or source.shape[1:] != (tap_layers, text_dim) or source.shape[0] < 1:
            raise ValueError(f"Expected real conditioning [seq,12,2560], got {source.shape}")
        seq = int(source.shape[0])
        feats = torch.from_numpy(np.ascontiguousarray(source)).unsqueeze(0).to(device=device)
        input_kind = "real_qwen3vl_taps"
    print(f"[CONDITION_INPUT] kind={input_kind} shape={tuple(feats.shape)} finite={bool(torch.isfinite(feats).all().item())}", flush=True)
    x = feats.reshape(batch * seq, tap_layers, text_dim)
    for layer_id in range(2):
        prefix = f"txtfusion.layerwise_blocks.{layer_id}."
        layer = load_layer(prefix)
        x = fusion_block(x, layer, prefix)
        torch.cuda.synchronize()
        finite = bool(torch.isfinite(x).all().item())
        print(f"[FUSION] layerwise={layer_id} shape={tuple(x.shape)} finite={finite} {'PASS' if finite else 'FAIL'}")
        if not finite:
            failures.append(prefix)
        peak_vram = max(peak_vram, torch.cuda.max_memory_allocated(device))
        del layer
        torch.cuda.empty_cache()
        gc.collect()

    x = x.reshape(batch, seq, tap_layers, text_dim).transpose(-1, -2)
    projector = logical_weight(by_name["txtfusion.projector.weight"])
    projector_gpu = torch.from_numpy(projector).to(device=device)
    x = torch.nn.functional.linear(x, projector_gpu).squeeze(-1)
    del projector, projector_gpu
    for layer_id in range(2):
        prefix = f"txtfusion.refiner_blocks.{layer_id}."
        layer = load_layer(prefix)
        x = fusion_block(x, layer, prefix)
        torch.cuda.synchronize()
        finite = bool(torch.isfinite(x).all().item())
        print(f"[FUSION] refiner={layer_id} shape={tuple(x.shape)} finite={finite} {'PASS' if finite else 'FAIL'}")
        if not finite:
            failures.append(prefix)
        peak_vram = max(peak_vram, torch.cuda.max_memory_allocated(device))
        del layer
        torch.cuda.empty_cache()
        gc.collect()

    text_norm = torch.tensor(np.array(by_name["txtmlp.0.scale"].data, dtype=np.float32, copy=True), device=device)
    w1 = logical_weight(by_name["txtmlp.1.weight"])
    w2 = logical_weight(by_name["txtmlp.3.weight"])
    b1 = torch.tensor(np.array(by_name["txtmlp.1.bias"].data, dtype=np.float32, copy=True), device=device)
    b2 = torch.tensor(np.array(by_name["txtmlp.3.bias"].data, dtype=np.float32, copy=True), device=device)
    h = rms(x, text_norm)
    h = run_tiled(w1, h) + b1
    h = torch.nn.functional.gelu(h, approximate="tanh")
    caption = run_tiled(w2, h) + b2
    torch.cuda.synchronize()
    caption_finite = bool(torch.isfinite(caption).all().item())
    print(f"[CAPTION] input={tuple(x.shape)} output={tuple(caption.shape)} finite={caption_finite} {'PASS' if caption_finite else 'FAIL'}")
    if not caption_finite:
        failures.append("txtmlp")
    peak_vram = max(peak_vram, torch.cuda.max_memory_allocated(device))

    elapsed = time.perf_counter() - started
    for group_name, stats in groups.items():
        print(
            f"[GROUP] {group_name} projections={stats['projections']} "
            f"output_rows={stats['rows']} elapsed_ms={stats['ms']:.0f} finite={stats['finite']}"
        )
    passed = len(matrices) == 42 and not failures and all(s["finite"] for s in groups.values())
    print(
        f"[RESULT] {'PASS' if passed else 'FAIL'}_SHARED_PROJECTIONS "
        f"projections={sum(s['projections'] for s in groups.values())}/{len(matrices)} "
        f"text_fusion=4/4 caption={'PASS' if caption_finite else 'FAIL'} "
        f"tokens={seq} tile_rows={tile_rows} peak_vram_mib={peak_vram/(1024**2):.0f} "
        f"elapsed_s={elapsed:.1f} failures={len(failures)}"
    )
    caption_result = np.ascontiguousarray(caption.detach().float().cpu().numpy())
    del matrices, shared, reader, feats, x, caption, h, w1, w2, b1, b2, text_norm
    torch.cuda.empty_cache()
    gc.collect()
    return caption_result


_KREA_DIT_READER_CACHE = {}
_KREA_Q4K_VALIDATION = {"passed": False}


def release_krea_dit_reader():
    """Release the memory-mapped transformer file after a generation."""
    _KREA_DIT_READER_CACHE.clear()


@torch.inference_mode()
def _decode_krea_q4k_cuda(raw, row_count, input_width, device):
    """Decode a Q4_K row tile on CUDA without expanding it on the CPU."""
    block_bytes = 144
    if input_width % 256:
        raise ValueError(f"Q4_K input width is not block-aligned: {input_width}")
    count = row_count * (input_width // 256)
    raw_array = np.frombuffer(raw, dtype=np.uint8)
    expected = count * block_bytes
    if raw_array.size != expected:
        raise ValueError(f"Q4_K tile byte count mismatch: {raw_array.size} != {expected}")
    packed = torch.from_numpy(raw_array.copy()).to(device=device)
    blocks = packed.view(count, block_bytes)
    factors = blocks[:, :4].contiguous().view(torch.float16).to(torch.float32)
    d, dmin = factors[:, 0:1], factors[:, 1:2]
    scales = blocks[:, 4:16].to(torch.int32)
    quants = blocks[:, 16:144].to(torch.int32)
    parts = []
    for group in range(4):
        for half in range(2):
            index = group * 2 + half
            if index < 4:
                scale = scales[:, index] & 63
                minimum = scales[:, index + 4] & 63
            else:
                scale = (scales[:, index + 4] & 15) | ((scales[:, index - 4] >> 6) << 4)
                minimum = (scales[:, index + 4] >> 4) | ((scales[:, index] >> 6) << 4)
            q = quants[:, group * 32:(group + 1) * 32]
            qv = (q & 15) if half == 0 else (q >> 4)
            parts.append(
                d * scale[:, None].float() * qv.float()
                - dmin * minimum[:, None].float()
            )
    return torch.cat(parts, dim=1).reshape(row_count, input_width)


def benchmark_dit_stack(text_conditioning=None, latent_input=None, timestep_value=0.5, trim_block=7, progress=None, cancel_check=None, lora_state=None, lora_scale=1.0):
    """Run all 28 Krea blocks with real Qwen text and a supplied T2I noise latent."""
    from management.settings import KREA_TRANSFORMER_GGUF_PATH
    from gguf import GGUFReader
    from gguf.quants import dequantize

    if isinstance(trim_block, bool) or int(trim_block) <= 0:
        raise ValueError("trim_block must be a positive integer")
    trim_block = int(trim_block)
    if not torch.cuda.is_available():
        raise RuntimeError("Krea DiT stack execution requires CUDA.")
    path = Path(KREA_TRANSFORMER_GGUF_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"Krea transformer GGUF not found: {path}")

    print("[START] Krea real 28-block transformer stack (FP32 activations; tiled GGUF projections)")
    if lora_state is not None:
        print(f"[LORA] enabled=True strength={float(lora_scale):g} dit_adapter_targets=224", flush=True)
    else:
        print("[LORA] enabled=False", flush=True)
    cache_key = str(path.resolve())
    cached = _KREA_DIT_READER_CACHE.get(cache_key)
    if cached is None:
        reader = GGUFReader(str(path), mode="r")
        block_map = {}
        shared = {}
        for tensor in reader.tensors:
            match = re.match(r"^blocks\.(\d+)\.(.+)$", tensor.name)
            if match:
                block_map.setdefault(int(match.group(1)), {})[match.group(2)] = tensor
            else:
                shared[tensor.name] = tensor
        _KREA_DIT_READER_CACHE.clear()
        _KREA_DIT_READER_CACHE[cache_key] = (reader, block_map, shared)
    else:
        reader, block_map, shared = cached
    block_ids = sorted(block_map)
    if block_ids != list(range(28)):
        raise RuntimeError(f"Expected blocks 0..27; found {block_ids}")

    expected = {
        "mod.lin", "prenorm.scale", "postnorm.scale",
        "attn.qknorm.qnorm.scale", "attn.qknorm.knorm.scale",
        "attn.gate.weight", "attn.wq.weight", "attn.wk.weight",
        "attn.wv.weight", "attn.wo.weight",
        "mlp.gate.weight", "mlp.up.weight", "mlp.down.weight",
    }
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    # Real caption tokens precede the T2I noise latent patch grid. The compact
    # synthetic 2x4 fallback remains for isolated architecture smoke tests.
    if text_conditioning is None:
        text_tokens = torch.randn((1, 8, 6144), device=device, dtype=torch.float32) * 0.02
        text_count = 8
        text_kind = "synthetic"
    else:
        text_array = np.asarray(text_conditioning, dtype=np.float32)
        if text_array.ndim != 3 or text_array.shape[0] != 1 or text_array.shape[2] != 6144:
            raise ValueError(f"Expected caption conditioning [1,text_tokens,6144], got {text_array.shape}")
        if not np.isfinite(text_array).all():
            raise ValueError("Caption conditioning contains NaN or Inf")
        text_count = int(text_array.shape[1])
        text_tokens = torch.from_numpy(np.ascontiguousarray(text_array)).to(device=device)
        text_kind = "real_qwen3vl"

    if latent_input is None:
        patch_grid_h, patch_grid_w = 2, 4
        image_count = patch_grid_h * patch_grid_w
        patch_input = torch.randn((1, image_count, 64), device=device, dtype=torch.float32) * 0.02
        image_kind = "synthetic"
    else:
        if isinstance(latent_input, torch.Tensor):
            latent_tensor = latent_input.to(device=device, dtype=torch.float32)
            if latent_tensor.ndim != 5 or tuple(latent_tensor.shape[:3]) != (1, 16, 1):
                raise ValueError(
                    f"Expected T2I latent input [1,16,1,H,W], got {tuple(latent_tensor.shape)}"
                )
            # Production sampler inputs are checked for finiteness immediately
            # after each Flow Euler update; avoid another device sync here.
        else:
            latent_array = np.asarray(latent_input, dtype=np.float32)
            if latent_array.ndim != 5 or latent_array.shape[:3] != (1, 16, 1):
                raise ValueError(
                    f"Expected T2I latent input [1,16,1,H,W], got {latent_array.shape}"
                )
            if not np.isfinite(latent_array).all():
                raise ValueError("T2I latent input contains NaN or Inf")
            latent_tensor = torch.from_numpy(np.ascontiguousarray(latent_array)).to(device=device)
        latent_h, latent_w = int(latent_tensor.shape[-2]), int(latent_tensor.shape[-1])
        if latent_h % 2 or latent_w % 2:
            raise ValueError(
                f"VAE latent grid must be divisible by patch size 2, got {latent_h}x{latent_w}"
            )
        patch_grid_h, patch_grid_w = latent_h // 2, latent_w // 2
        image_count = patch_grid_h * patch_grid_w
        latent_2d = latent_tensor[:, :, 0]
        patch_input = (
            latent_2d.reshape(1, 16, patch_grid_h, 2, patch_grid_w, 2)
            .permute(0, 2, 4, 1, 3, 5)
            .contiguous()
            .reshape(1, image_count, 64)
        )
        del latent_2d
        image_kind = "t2i_noise"

    seq = text_count + image_count
    positions = np.zeros((seq, 3), dtype=np.float64)
    gh, gw = np.meshgrid(
        np.arange(patch_grid_h), np.arange(patch_grid_w), indexing="ij"
    )
    positions[text_count:, 1] = gh.reshape(-1)
    positions[text_count:, 2] = gw.reshape(-1)
    print(
        f"[DIT_INPUT] text_kind={text_kind} image_kind={image_kind} "
        f"text_tokens={text_count} image_tokens={image_count} "
        f"patch_grid={patch_grid_h}x{patch_grid_w} seq={seq}",
        flush=True,
    )
    cos_parts, sin_parts = [], []
    for axis, dim in enumerate((32, 48, 48)):
        freq = 1.0 / (1000.0 ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
        angle = positions[:, axis:axis + 1] * freq[None, :]
        cos_parts.append(np.repeat(np.cos(angle), 2, axis=-1))
        sin_parts.append(np.repeat(np.sin(angle), 2, axis=-1))
    cos = torch.tensor(np.concatenate(cos_parts, axis=-1), device=device, dtype=torch.float32)[None, None]
    sin = torch.tensor(np.concatenate(sin_parts, axis=-1), device=device, dtype=torch.float32)[None, None]
    # Exercise the real patch embedding and final image projection around the stack.
    def shared_tensor(name):
        tensor = shared[name]
        if len(tensor.shape) == 2:
            array = np.array(dequantize(tensor.data, tensor.tensor_type), dtype=np.float32, order="C", copy=True)
        else:
            array = np.array(tensor.data, dtype=np.float32, order="C", copy=True)
        return torch.from_numpy(array).to(device=device)

    def shared_cpu_tensor(name):
        tensor = shared[name]
        if len(tensor.shape) == 2:
            array = np.asarray(dequantize(tensor.data, tensor.tensor_type), dtype=np.float32, order="C")
        else:
            array = np.asarray(tensor.data, dtype=np.float32, order="C")
        if not array.flags.writeable:
            array = array.copy()
        return torch.from_numpy(array)

    # Real Krea timestep path: cos-first sinusoid -> tmlp -> GELU(tanh)
    # -> tproj GELU(tanh) -> 6 modulation vectors for every DiT block.
    timestep_started = time.perf_counter()
    timestep = torch.tensor([float(timestep_value)], dtype=torch.float32)
    half = 128
    frequencies = torch.exp(
        -math.log(1.0e4) * torch.arange(half, dtype=torch.float32) / half
    )
    angles = (timestep * 1.0e3)[:, None, None] * frequencies[None, None, :]
    timestep_sinusoid = torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)

    tmlp0_weight = shared_cpu_tensor("tmlp.0.weight")
    tmlp0_bias = shared_cpu_tensor("tmlp.0.bias")
    t_hidden = torch.nn.functional.linear(timestep_sinusoid, tmlp0_weight, tmlp0_bias)
    del tmlp0_weight, tmlp0_bias, timestep_sinusoid, angles, frequencies

    tmlp2_weight = shared_cpu_tensor("tmlp.2.weight")
    tmlp2_bias = shared_cpu_tensor("tmlp.2.bias")
    t_embedding_cpu = torch.nn.functional.linear(
        torch.nn.functional.gelu(t_hidden, approximate="tanh"),
        tmlp2_weight, tmlp2_bias,
    )
    del t_hidden, tmlp2_weight, tmlp2_bias

    tproj_weight = shared_cpu_tensor("tproj.1.weight")
    tproj_bias = shared_cpu_tensor("tproj.1.bias")
    tvec_cpu = torch.nn.functional.linear(
        torch.nn.functional.gelu(t_embedding_cpu, approximate="tanh"),
        tproj_weight, tproj_bias,
    )
    del tproj_weight, tproj_bias
    timestep_embedding = t_embedding_cpu[:, 0, :].to(device=device)
    tvec = tvec_cpu.to(device=device)
    del t_embedding_cpu, tvec_cpu
    if tuple(timestep_embedding.shape) != (1, 6144) or tuple(tvec.shape) != (1, 1, 36864):
        raise RuntimeError(
            f"Timestep output shapes embedding={tuple(timestep_embedding.shape)} "
            f"modulation={tuple(tvec.shape)}"
        )
    if not bool(torch.isfinite(timestep_embedding).all() and torch.isfinite(tvec).all()):
        raise RuntimeError("Real timestep path produced non-finite values.")
    print(
        f"[TIMESTEP] t={float(timestep_value):.6f} embedding={tuple(timestep_embedding.shape)} "
        f"modulation={tuple(tvec.shape)} elapsed_ms={(time.perf_counter()-timestep_started)*1000:.0f} finite=True PASS",
        flush=True,
    )

    first_weight = shared_tensor("first.weight")
    first_bias = shared_tensor("first.bias")
    last_weight = shared_tensor("last.linear.weight")
    last_bias = shared_tensor("last.linear.bias")
    last_norm = shared_tensor("last.norm.scale")
    last_mod = shared_tensor("last.modulation.lin")
    image_tokens = torch.nn.functional.linear(patch_input, first_weight, first_bias)
    x = torch.cat((text_tokens, image_tokens), dim=1)

    image_hidden = None
    image_patches = None
    predicted_latents = None
    failures = []
    total_load_ms = 0.0
    total_dispatch_ms = 0.0
    peak_ram = psutil.Process(os.getpid()).memory_info().rss
    started = time.perf_counter()

    predicted_latents_result = None
    try:
        with torch.inference_mode():
            for block_id in block_ids:
                if cancel_check:
                    cancel_check()
                block_started = time.perf_counter()
                source = block_map[block_id]
                if set(source) != expected:
                    raise RuntimeError(
                        f"Block {block_id} schema mismatch: expected={len(expected)} actual={len(source)}"
                    )
                weights = {}
                load_started = time.perf_counter()
                for name, tensor in source.items():
                    # Projection matrices stay quantized in the mmap. They are
                    # decoded and consumed a bounded row tile at a time below.
                    if len(tensor.shape) == 2:
                        continue
                    arr = np.array(tensor.data, dtype=np.float32, order="C", copy=True)
                    weights[name] = torch.from_numpy(arr).to(device=device)
                    del arr
                load_ms = (time.perf_counter() - load_started) * 1000.0
                total_load_ms += load_ms

                adapter_weights = {}
                if lora_state is not None:
                    for module in (
                        "attn.gate", "attn.wk", "attn.wo", "attn.wq",
                        "attn.wv", "mlp.down", "mlp.gate", "mlp.up",
                    ):
                        target = f"diffusion_model.blocks.{block_id}.{module}"
                        a_key, b_key = target + ".lora_A.weight", target + ".lora_B.weight"
                        if a_key not in lora_state or b_key not in lora_state:
                            raise RuntimeError(f"Mystic LoRA is missing adapter pair for {target}")
                        a_cpu, b_cpu = lora_state[a_key], lora_state[b_key]
                        base_tensor = source[module + ".weight"]
                        if base_tensor.data.ndim != 2:
                            raise RuntimeError(f"Expected row-packed GGUF matrix for {target}")
                        base_shape = (
                            int(base_tensor.data.shape[0]),
                            int(np.prod(base_tensor.shape)) // int(base_tensor.data.shape[0]),
                        )
                        if (
                            a_cpu.ndim != 2 or b_cpu.ndim != 2
                            or a_cpu.shape[0] != b_cpu.shape[1]
                            or a_cpu.shape[1] != base_shape[1]
                            or b_cpu.shape[0] != base_shape[0]
                        ):
                            raise RuntimeError(
                                f"Mystic LoRA dimensions mismatch for {target}: "
                                f"A={tuple(a_cpu.shape)} B={tuple(b_cpu.shape)} "
                                f"base={base_shape}"
                            )
                        adapter_weights[module + ".weight"] = (
                            a_cpu.to(device=device, dtype=torch.float32),
                            b_cpu.to(device=device, dtype=torch.float32),
                        )

                projection_dequant_ms = 0.0

                def linear(value, name):
                    nonlocal projection_dequant_ms
                    tensor = source[name]
                    raw = tensor.data
                    if raw.ndim != 2:
                        raise RuntimeError(f"Expected row-packed 2D GGUF projection: {tensor.name}")
                    output_rows = int(raw.shape[0])
                    input_width = int(np.prod(tensor.shape)) // output_rows
                    if value.shape[-1] != input_width:
                        raise RuntimeError(
                            f"{tensor.name} input width {input_width} does not match "
                            f"activation width {value.shape[-1]}"
                        )
                    tile_rows = 128
                    result = torch.empty(
                        (*value.shape[:-1], output_rows),
                        device=device, dtype=value.dtype,
                    )
                    for row_start in range(0, output_rows, tile_rows):
                        row_stop = min(row_start + tile_rows, output_rows)
                        tile_started = time.perf_counter()
                        packed_rows = raw[row_start:row_stop]
                        if tensor.tensor_type.name == "Q4_K":
                            tile_weight = _decode_krea_q4k_cuda(
                                packed_rows.tobytes(), row_stop - row_start,
                                input_width, device,
                            )
                            if not _KREA_Q4K_VALIDATION["passed"]:
                                reference_array = np.ascontiguousarray(
                                    dequantize(packed_rows, tensor.tensor_type),
                                    dtype=np.float32,
                                )
                                reference_weight = torch.from_numpy(reference_array).to(device=device)
                                if not torch.allclose(
                                    tile_weight, reference_weight, rtol=1e-4, atol=1e-4
                                ):
                                    raise RuntimeError(
                                        "CUDA Q4_K decoder failed parity against gguf dequantize "
                                        f"for {tensor.name}"
                                    )
                                _KREA_Q4K_VALIDATION["passed"] = True
                                print("[Q4_K] CUDA decoder parity against real GGUF tensor: PASS", flush=True)
                                del reference_array, reference_weight
                            tile_array = None
                        else:
                            tile_array = np.ascontiguousarray(
                                dequantize(packed_rows, tensor.tensor_type),
                                dtype=np.float32,
                            )
                            tile_weight = torch.from_numpy(tile_array).to(device=device)
                        projection_dequant_ms += (time.perf_counter() - tile_started) * 1000.0
                        result[..., row_start:row_stop] = torch.nn.functional.linear(value, tile_weight)
                        del packed_rows, tile_array, tile_weight
                    adapter = adapter_weights.get(name)
                    if adapter is not None:
                        low_rank = torch.nn.functional.linear(value, adapter[0])
                        update = torch.nn.functional.linear(low_rank, adapter[1])
                        result = result + update * float(lora_scale)
                    return result

                def rms(value, scale):
                    value32 = value.float()
                    normed = value32 * torch.rsqrt(
                        value32.square().mean(dim=-1, keepdim=True) + 1.0e-5
                    )
                    return normed * (weights[scale].float() + 1.0)

                mod = tvec + weights["mod.lin"].view(1, 1, 36864)
                prescale, preshift, pregate, postscale, postshift, postgate = mod.chunk(6, dim=-1)
                forward_started = time.perf_counter()
                h = (1.0 + prescale) * rms(x, "prenorm.scale") + preshift
                q = linear(h, "attn.wq.weight").view(1, seq, 48, 128).transpose(1, 2)
                k = linear(h, "attn.wk.weight").view(1, seq, 12, 128).transpose(1, 2)
                v = linear(h, "attn.wv.weight").view(1, seq, 12, 128).transpose(1, 2)
                q = rms(q, "attn.qknorm.qnorm.scale")
                k = rms(k, "attn.qknorm.knorm.scale")
                q_pair = q.reshape(1, 48, seq, 64, 2)
                k_pair = k.reshape(1, 12, seq, 64, 2)
                q_rot = torch.stack((-q_pair[..., 1], q_pair[..., 0]), dim=-1).flatten(-2)
                k_rot = torch.stack((-k_pair[..., 1], k_pair[..., 0]), dim=-1).flatten(-2)
                q = q.float() * cos + q_rot.float() * sin
                k = k.float() * cos + k_rot.float() * sin
                k = k.repeat_interleave(4, dim=1)
                v = v.repeat_interleave(4, dim=1)
                attn = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, dropout_p=0.0, is_causal=False
                )
                attn = attn.transpose(1, 2).contiguous().view(1, seq, 6144)
                attn = attn * torch.sigmoid(linear(h, "attn.gate.weight"))
                x = x + pregate * linear(attn, "attn.wo.weight")
                h = (1.0 + postscale) * rms(x, "postnorm.scale") + postshift
                hidden = torch.nn.functional.silu(linear(h, "mlp.gate.weight")) * linear(h, "mlp.up.weight")
                x = x + postgate * linear(hidden, "mlp.down.weight")
                # Avoid a device-wide barrier on every transformer block.
                # The final prediction receives the finite-value validation.
                dispatch_ms = (time.perf_counter() - forward_started) * 1000.0
                total_dispatch_ms += dispatch_ms
                peak_ram = max(peak_ram, psutil.Process(os.getpid()).memory_info().rss)
                block_elapsed = time.perf_counter() - block_started
                if progress:
                    progress({"block": block_id + 1, "elapsed_s": block_elapsed})
                print(
                    f"[PROGRESS] denoising_block={block_id + 1:02d}/28 "
                    f"load_ms={load_ms:.0f} projection_decode_ms={projection_dequant_ms:.0f} "
                    f"dispatch_ms={dispatch_ms:.0f} ram_mib={psutil.Process(os.getpid()).memory_info().rss/(1024**2):.0f}",
                    flush=True,
                )
                del weights, adapter_weights, mod, prescale, preshift, pregate, postscale, postshift, postgate
                del h, q, k, v, q_pair, k_pair, q_rot, k_rot, attn, hidden
                # Keep CUDA allocations reusable, but periodically ask Windows
                # to trim the process working set (including cold mapped GGUF pages).
                completed_blocks = block_id + 1
                if completed_blocks % trim_block == 0 or completed_blocks == len(block_ids):
                    ram_before_trim = psutil.Process(os.getpid()).memory_info().rss
                    trimmed = trim_krea_working_set()
                    ram_after_trim = psutil.Process(os.getpid()).memory_info().rss
                    print(
                        f"[TRIM] block={completed_blocks:02d}/28 "
                        f"working_set={'PASS' if trimmed else 'SKIP'} "
                        f"ram_before_mib={ram_before_trim/(1024**2):.0f} "
                        f"ram_after_mib={ram_after_trim/(1024**2):.0f}",
                        flush=True,
                    )
                if cancel_check:
                    cancel_check()

        torch.cuda.synchronize()
        # Final modulation and 2x2 patch output projection (64 channels/patch).
        image_hidden = x[:, text_count:, :]
        final_mod = timestep_embedding + last_mod
        if tuple(final_mod.shape) != (2, 6144):
            raise RuntimeError(f"Final modulation shape={tuple(final_mod.shape)} expected=(2, 6144)")
        final_scale, final_shift = final_mod.unbind(dim=0)
        final_normed = image_hidden.float() * torch.rsqrt(
            image_hidden.float().square().mean(dim=-1, keepdim=True) + 1.0e-5
        )
        final_normed = (1.0 + final_scale.view(1, 1, -1)) * (final_normed * (last_norm.float() + 1.0)) + final_shift.view(1, 1, -1)
        image_patches = torch.nn.functional.linear(final_normed, last_weight, last_bias)
        # Convert the 64 output channels back to a 2x2x16 latent patch grid.
        predicted_latents = (
            image_patches.reshape(1, patch_grid_h, patch_grid_w, 16, 2, 2)
            .permute(0, 3, 1, 4, 2, 5)
            .contiguous()
            .reshape(1, 16, 1, patch_grid_h * 2, patch_grid_w * 2)
        )
        finite = bool(torch.isfinite(image_patches).all().item() and torch.isfinite(predicted_latents).all().item())
        if finite:
            # Keep the prediction on CUDA so the FlowMatch sampler can consume
            # it directly without a GPU->CPU->GPU round trip between steps.
            predicted_latents_result = predicted_latents.detach()
        peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        elapsed = time.perf_counter() - started
        print(
            f"[RESULT] {'PASS' if finite and not failures else 'FAIL'}_FULL_DIT_STACK "
            f"blocks=28/28 image_kind={image_kind} patch_input={tuple(patch_input.shape)} "
            f"image_tokens={tuple(image_tokens.shape)} patch_output={tuple(image_patches.shape)} "
            f"predicted_latents={tuple(predicted_latents.shape)} heads=48 kv_heads=12 "
            f"load_s={total_load_ms/1000:.1f} dispatch_s={total_dispatch_ms/1000:.1f} "
            f"elapsed_s={elapsed:.1f} peak_vram_mib={peak_vram:.0f} "
            f"peak_ram_mib={peak_ram/(1024**2):.0f} finite={finite} failures={len(failures)}"
        )
    finally:
        del x, tvec, cos, sin, shared, first_weight, first_bias, last_weight, last_bias, last_norm, last_mod, patch_input, image_tokens, text_tokens, timestep_embedding, image_hidden, image_patches, predicted_latents
        # Do not flush the CUDA allocator or run cyclic GC here: this function
        # runs once per denoising step. The caller clears CUDA cache once before VAE.
    if predicted_latents_result is None:
        raise RuntimeError("DiT did not produce a finite latent prediction")
    return predicted_latents_result


def inspect_shared_tensor_map():
    """Compact metadata-only audit of shared Krea architecture tensors."""
    from management.settings import KREA_TRANSFORMER_GGUF_PATH
    from gguf import GGUFReader

    path = Path(KREA_TRANSFORMER_GGUF_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"Krea transformer GGUF not found: {path}")
    reader = GGUFReader(str(path), mode="r")
    block_pattern = re.compile(r"^blocks\.\d+\.")
    layer_patterns = {
        "layerwise": re.compile(r"^txtfusion\.layerwise_blocks\.(\d+)\.(.+)$"),
        "refiner": re.compile(r"^txtfusion\.refiner_blocks\.(\d+)\.(.+)$"),
    }
    shared = [t for t in reader.tensors if not block_pattern.match(t.name)]
    groups = {}
    layer_entries = {key: {} for key in layer_patterns}
    projector_count = 0
    nonfusion = []
    for tensor in shared:
        prefix = tensor.name.split(".", 1)[0]
        group = groups.setdefault(prefix, {"count": 0, "bytes": 0})
        group["count"] += 1
        group["bytes"] += int(tensor.n_bytes)
        matched = False
        for kind, pattern in layer_patterns.items():
            match = pattern.match(tensor.name)
            if match:
                layer_id = int(match.group(1))
                layer_entries[kind].setdefault(layer_id, []).append(
                    (match.group(2), tuple(int(v) for v in tensor.shape), tensor.tensor_type.name)
                )
                matched = True
                break
        if not matched and tensor.name == "txtfusion.projector.weight":
            projector_count += 1
            matched = True
        if not matched:
            nonfusion.append(tensor)

    total_bytes = sum(int(t.n_bytes) for t in shared)
    print(f"[SHARED] tensors={len(shared)} mib={total_bytes/(1024**2):.1f}")
    for prefix, group in sorted(groups.items(), key=lambda item: item[1]["bytes"], reverse=True):
        print(f"[GROUP] {prefix} n={group['count']} mib={group['bytes']/(1024**2):.1f}")

    checks = []
    for kind, layers in layer_entries.items():
        ids = sorted(layers)
        signatures = [tuple(sorted(items)) for _, items in sorted(layers.items())]
        contiguous = bool(ids) and ids == list(range(ids[0], ids[-1] + 1))
        same_schema = bool(signatures) and all(sig == signatures[0] for sig in signatures[1:])
        count_ok = all(len(items) == 12 for items in layers.values())
        print(f"[TXT_{kind.upper()}] layers={len(ids)} ids={ids} contiguous={contiguous} same_schema={same_schema} tensors_per_layer={[len(layers[x]) for x in ids]}")
        checks.append(len(ids) == 2 and contiguous and same_schema and count_ok)
    print(f"[TXT_PROJECTOR] tensors={projector_count}")
    print(f"[NONFUSION] tensors={len(nonfusion)}")
    passed = len(shared) == 68 and all(checks) and projector_count == 1 and len(nonfusion) == 19
    print(f"[RESULT] {'PASS' if passed else 'FAIL'}_SHARED_ARCHITECTURE")
    del shared, reader


def benchmark_block_dequantization():
    """Bounded-memory all-block projection sweep; only one small weight tile is resident."""
    from management.settings import KREA_TRANSFORMER_GGUF_PATH
    from gguf import GGUFReader
    from gguf.quants import dequantize
    import gc
    import ctypes
    from ctypes import wintypes

    import gc

    path = Path(KREA_TRANSFORMER_GGUF_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"Krea transformer GGUF not found: {path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the sequential block sweep.")

    process = psutil.Process(os.getpid())
    reader = GGUFReader(str(path), mode="r")
    block_map = {}
    for tensor in reader.tensors:
        match = re.match(r"^blocks\.(\d+)\.", tensor.name)
        if match:
            block_map.setdefault(int(match.group(1)), []).append(tensor)
    block_ids = sorted(block_map)
    if block_ids != list(range(28)):
        raise RuntimeError(f"Expected contiguous Krea blocks 0..27; found {block_ids}")

    device = torch.device("cuda")
    suffixes = (
        "attn.gate.weight", "attn.wk.weight", "attn.wo.weight",
        "attn.wq.weight", "attn.wv.weight", "mlp.down.weight",
        "mlp.gate.weight", "mlp.up.weight",
    )
    failures = []
    peak_rss = process.memory_info().rss
    peak_cuda = torch.cuda.max_memory_allocated(device)
    total_ms = 0.0
    projections_total = 0
    tile_rows = 256

    for block_id in block_ids:
        block_started = time.perf_counter()
        tensors = [
            t for t in block_map[block_id]
            if t.name.endswith(suffixes) and len(t.shape) == 2
        ]
        projections_done = 0
        block_finite = True
        block_ms = 0.0
        for tensor in tensors:
            raw = tensor.data
            # Dequantize one output-row tile, execute it, then release it.
            out_rows = int(raw.shape[0])
            x = None
            for row_start in range(0, out_rows, tile_rows):
                row_stop = min(row_start + tile_rows, out_rows)
                t0 = time.perf_counter()
                tile_np = np.ascontiguousarray(
                    dequantize(raw[row_start:row_stop], tensor.tensor_type),
                    dtype=np.float32,
                )
                if x is None:
                    x = torch.randn((256, int(tile_np.shape[1])), device=device, dtype=torch.float32)
                tile_cpu = torch.from_numpy(tile_np)
                tile_gpu = tile_cpu.to(device=device)
                output = torch.nn.functional.linear(x, tile_gpu)
                torch.cuda.synchronize()
                block_ms += (time.perf_counter() - t0) * 1000.0
                block_finite = block_finite and bool(torch.isfinite(output).all().item())
                peak_rss = max(peak_rss, process.memory_info().rss)
                peak_cuda = max(peak_cuda, torch.cuda.max_memory_allocated(device))
                del tile_np, tile_cpu, tile_gpu, output
            del x
            projections_done += 1
            projections_total += 1

        torch.cuda.synchronize()
        block_elapsed = (time.perf_counter() - block_started) * 1000.0
        total_ms += block_elapsed
        if len(tensors) != 8 or projections_done != 8 or not block_finite:
            failures.append(block_id)
        del tensors
        gc.collect()

        completed = block_id + 1
        bar_width = 20
        filled = int(bar_width * completed / len(block_ids))
        progress_bar = "#" * filled + "-" * (bar_width - filled)
        print(
            f"[PROGRESS] [{progress_bar}] {completed:02d}/{len(block_ids)} "
            f"{100*completed/len(block_ids):.0f}% block_ms={block_elapsed:.0f} "
            f"ram_mib={process.memory_info().rss/(1024**2):.0f}",
            flush=True,
        )
        if completed % trim_interval_blocks == 0 or completed == len(block_ids):
            if not empty_working_set(process_handle):
                raise ctypes.WinError(ctypes.get_last_error())
            trim_count += 1
            rss_after_trim_mib = process.memory_info().rss / (1024 ** 2)

    torch.cuda.synchronize()
    del block_map, reader
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"[RESULT] {'PASS' if not failures else 'FAIL'}_ALL_28_BLOCK_TILED "
        f"blocks=28 projections={projections_total}/224 tile_rows={tile_rows} "
        f"peak_ram_mib={peak_rss/(1024**2):.0f} peak_vram_mib={peak_cuda/(1024**2):.0f} "
        f"elapsed_s={total_ms/1000:.1f} trim_interval={trim_interval_blocks} "
        f"trim_count={trim_count} rss_after_trim_mib={rss_after_trim_mib:.0f} "
        f"failed_blocks={failures if failures else 'none'}"
    )


def main():
    parser = argparse.ArgumentParser(description="Krea 2 diagnostics and transformer benchmarks")
    parser.add_argument("--image", type=Path, help="Input image; opens a picker if omitted")
    parser.add_argument("--schema-only", action="store_true", help="Run metadata-only checkpoint schema audit")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--gguf-only", action="store_true", help="Run metadata-only GGUF inventory")
    parser.add_argument("--dtype-only", action="store_true", help="Run synthetic FP16 versus FP32 CUDA GEMMs")
    parser.add_argument("--gguf-tensor-bench", action="store_true", help="Dequantize and benchmark real Q4_K/Q5_K GGUF projections")
    parser.add_argument("--tiled-bench", action="store_true", help="Compare full and tiled execution on real Q4_K/Q5_K tensors")
    parser.add_argument("--parallel-dequant", action="store_true", help="Benchmark bounded parallel CPU dequantization")
    parser.add_argument("--block-dequant", action="store_true", help="Run the all-28-block tiled projection sweep")
    parser.add_argument("--shared-map", action="store_true", help="Inspect shared transformer tensors without loading weights")
    parser.add_argument("--shared-dequant", action="store_true", help="Dequantize and validate all shared GGUF tensors sequentially")
    parser.add_argument("--shared-projections", action="store_true", help="Execute shared projections and text conditioning")
    parser.add_argument("--dit-stack", action="store_true", help="Execute all 28 real Krea transformer blocks sequentially")
    parser.add_argument("--trim-block", type=int, default=7, help="Trim Windows working set every N DiT blocks (default: 7)")
    args = parser.parse_args()

    if args.shared_projections:
        benchmark_shared_projection_execution()
        return

    if args.dit_stack:
        benchmark_dit_stack(trim_block=args.trim_block)
        return

    if args.image is None and not any((args.schema_only, args.gguf_only, args.dtype_only, args.gguf_tensor_bench, args.tiled_bench, args.parallel_dequant, args.block_dequant, args.shared_map, args.shared_dequant)):
        benchmark_shared_projection_execution()
        benchmark_dit_stack()
        return

    if args.shared_dequant:
        benchmark_shared_tensor_dequantization()
        return

    if args.shared_map:
        inspect_shared_tensor_map()
        return

    if args.schema_only:
        inspect_checkpoint()
        return

    if args.gguf_only:
        inspect_transformer_gguf()
        return

    if args.dtype_only:
        benchmark_transformer_dtypes()
        return

    if args.gguf_tensor_bench:
        benchmark_real_gguf_tensors()
        return

    if args.block_dequant:
        benchmark_block_dequantization()
        return

    if args.parallel_dequant:
        benchmark_parallel_tiled_dequant()
        return

    if args.tiled_bench:
        benchmark_tiled_gguf_execution()
        return

    image_path = args.image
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

    decoded = reconstruction.detach().float()
    finite_mask = torch.isfinite(decoded)
    finite_count = int(finite_mask.sum().item())
    total_count = decoded.numel()
    if finite_count:
        finite_values = decoded[finite_mask]
        decoded_min = float(finite_values.min().item())
        decoded_max = float(finite_values.max().item())
    else:
        decoded_min = decoded_max = None
    print(
        f"[DECODE] finite={finite_count}/{total_count} "
        f"nan={int(torch.isnan(decoded).sum().item())} "
        f"inf={int(torch.isinf(decoded).sum().item())} "
        f"finite_min={decoded_min} finite_max={decoded_max}"
    )
    if finite_count != total_count:
        raise RuntimeError(
            f"Decoder produced non-finite values ({total_count - finite_count}/{total_count}); "
            "reconstruction PNG was not written"
        )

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
