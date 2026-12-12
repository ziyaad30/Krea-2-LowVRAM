"""Production Krea 2 Turbo GGUF conditioning and DiT execution engine.

This module is shared by the application and standalone diagnostics. It does not
depend on debug.py; debug.py remains an independent diagnostic entry point.
"""

from __future__ import annotations

import math
import os
import re
import time
from pathlib import Path

import numpy as np
import psutil
import torch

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
