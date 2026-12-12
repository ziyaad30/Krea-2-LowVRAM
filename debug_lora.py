"""Reusable Mystic Krea 2 LoRA + GGUF architecture diagnostic.

Press Run in PyCharm and select Mystic.safetensors.
Audits exact A/B pairing, maps targets to the local Krea GGUF, validates
adapter dimensions, and tests one BF16 LoRA delta against a dequantized
representative GGUF projection. CPU-only; no model files are modified.
"""

from __future__ import annotations

import os
import re
import sys
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFReader
from gguf.quants import dequantize
from safetensors import safe_open
from safetensors.torch import load_file

from management.settings import KREA_TRANSFORMER_GGUF_PATH


ADAPTER_SUFFIXES = (".lora_A.weight", ".lora_B.weight")
EXPECTED_DIMS = {
    "attn.gate": (6144, 6144),
    "attn.wk": (6144, 1536),
    "attn.wo": (6144, 6144),
    "attn.wq": (6144, 6144),
    "attn.wv": (6144, 1536),
    "mlp.down": (16384, 6144),
    "mlp.gate": (6144, 16384),
    "mlp.up": (6144, 16384),
}


def choose_lora() -> Path:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    selected = filedialog.askopenfilename(
        title="Select Mystic Krea 2 LoRA",
        initialfile="Mystic.safetensors",
        filetypes=[("SafeTensors", "*.safetensors"), ("All files", "*.*")],
    )
    root.destroy()
    if not selected:
        raise SystemExit("[CANCELLED] No LoRA selected.")
    return Path(selected)


def parse_adapters(keys: list[str]) -> tuple[dict[str, dict[str, str]], list[str]]:
    pairs: dict[str, dict[str, str]] = {}
    unexpected = []
    for key in keys:
        suffix = next((s for s in ADAPTER_SUFFIXES if key.endswith(s)), None)
        if suffix is None:
            unexpected.append(key)
            continue
        target = key[:-len(suffix)]
        kind = "A" if suffix == ADAPTER_SUFFIXES[0] else "B"
        pairs.setdefault(target, {})[kind] = key
    return pairs, unexpected


def inspect_lora(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"LoRA file not found: {path}")
    gguf_path = Path(KREA_TRANSFORMER_GGUF_PATH)
    if not gguf_path.is_file():
        raise FileNotFoundError(f"Krea transformer GGUF not found: {gguf_path}")

    print("[START] Mystic Krea 2 LoRA-to-GGUF mapping audit", flush=True)
    print(f"[LORA] {path.name} size_mib={path.stat().st_size / (1024 ** 2):.1f}")
    print(f"[GGUF] {gguf_path.name} size_gib={gguf_path.stat().st_size / (1024 ** 3):.2f}")

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        metadata = handle.metadata() or {}
        shapes = {key: tuple(handle.get_slice(key).get_shape()) for key in keys}

    pairs, unexpected = parse_adapters(keys)
    complete = {name: pair for name, pair in pairs.items() if set(pair) == {"A", "B"}}
    incomplete = [name for name, pair in pairs.items() if set(pair) != {"A", "B"}]
    print(
        f"[CHECKPOINT] tensors={len(keys)} metadata={len(metadata)} "
        f"adapter_targets={len(pairs)} complete_pairs={len(complete)} "
        f"incomplete_pairs={len(incomplete)} unexpected_tensors={len(unexpected)}"
    )
    if metadata:
        for key, value in list(metadata.items())[:6]:
            print(f"[META] {key}={str(value)[:100]}")

    print("[LOAD] Loading adapter tensors on CPU...", flush=True)
    state = load_file(str(path), device="cpu")
    dtype_counts = Counter(str(t.dtype).replace("torch.", "") for t in state.values())
    finite = all(
        bool(torch.isfinite(t).all().item())
        for t in state.values() if t.is_floating_point()
    )
    print(
        f"[LOADED] tensors={len(state)} dtypes={dict(dtype_counts)} "
        f"finite={finite} bytes_mib={sum(t.numel()*t.element_size() for t in state.values())/(1024**2):.1f}"
    )

    print("[GGUF] Reading tensor names and shapes...", flush=True)
    reader = GGUFReader(str(gguf_path), mode="r")
    gguf_tensors = {tensor.name: tensor for tensor in reader.tensors}
    block_ids = sorted({
        int(match.group(1))
        for name in gguf_tensors
        if (match := re.match(r"^blocks\.(\d+)\.", name))
    })
    print(f"[GGUF_MAP] blocks={len(block_ids)} ids={block_ids[0] if block_ids else '-'}..{block_ids[-1] if block_ids else '-'} tensors={len(gguf_tensors)}")

    mapped = 0
    missing = []
    bad_adapter_shapes = []
    expected_target_mismatches = []
    module_counts = Counter()
    representative = None

    for target, pair in sorted(complete.items()):
        # LoRA keys use diffusion_model.blocks.N...; GGUF omits that prefix.
        if not target.startswith("diffusion_model."):
            missing.append((target, "unexpected_prefix"))
            continue
        gguf_base = target[len("diffusion_model."):]
        weight_name = gguf_base + ".weight"
        tensor = gguf_tensors.get(weight_name)
        if tensor is None:
            missing.append((target, "no_exact_GGUF_tensor"))
            continue

        a_shape, b_shape = shapes[pair["A"]], shapes[pair["B"]]
        if len(a_shape) != 2 or len(b_shape) != 2 or a_shape[0] != b_shape[1]:
            bad_adapter_shapes.append((target, a_shape, b_shape))
            continue

        # A=(rank,in), B=(out,rank). These define the linear layer's
        # logical (input, output) dimensions independently of GGUF storage order.
        logical_in, logical_out = a_shape[1], b_shape[0]
        gguf_shape = tuple(int(v) for v in tensor.shape)
        dims_match = gguf_shape in ((logical_in, logical_out), (logical_out, logical_in))
        if not dims_match:
            expected_target_mismatches.append((target, a_shape, b_shape, gguf_shape))
            continue

        module = ".".join(gguf_base.split(".")[-2:])
        module_counts[module] += 1
        mapped += 1
        if representative is None and gguf_base.endswith("attn.wk"):
            representative = (target, pair, tensor, gguf_shape, (logical_in, logical_out))

    print(
        f"[MAPPING] mapped={mapped}/{len(complete)} missing_targets={len(missing)} "
        f"bad_A_B_shapes={len(bad_adapter_shapes)} gguf_shape_mismatch={len(expected_target_mismatches)}"
    )
    print("[MODULES] " + " ".join(f"{name}={count}" for name, count in sorted(module_counts.items())))
    for label, items in (
        ("MISSING_SAMPLE", missing),
        ("PAIR_SHAPE_SAMPLE", bad_adapter_shapes),
        ("GGUF_SHAPE_SAMPLE", expected_target_mismatches),
    ):
        if items:
            print(f"[{label}] {items[:5]}")

    known_module_checks = 0
    known_module_failures = 0
    for target, pair in complete.items():
        match = re.match(r"^diffusion_model\.blocks\.\d+\.(.+)$", target)
        if not match:
            continue
        module = match.group(1)
        if module not in EXPECTED_DIMS:
            continue
        known_module_checks += 1
        a_shape, b_shape = shapes[pair["A"]], shapes[pair["B"]]
        expected_in, expected_out = EXPECTED_DIMS[module]
        if len(a_shape) != 2 or len(b_shape) != 2 or (a_shape[1], b_shape[0]) != (expected_in, expected_out):
            known_module_failures += 1
    print(f"[ARCH_DIMS] checked={known_module_checks} mismatches={known_module_failures}")

    representative_pass = False
    if representative is not None:
        target, pair, gguf_tensor, gguf_shape, logical_dims = representative
        print(f"[REPRESENTATIVE] target={target} lora_A={shapes[pair['A']]} lora_B={shapes[pair['B']]} gguf_shape={gguf_shape}")
        print("[REPRESENTATIVE] Dequantizing one real GGUF projection and multiplying BF16 adapter...", flush=True)
        matrix_np = np.ascontiguousarray(
            dequantize(gguf_tensor.data, gguf_tensor.tensor_type), dtype=np.float32
        )
        weight = torch.from_numpy(matrix_np)
        a = state[pair["A"]].float()
        b = state[pair["B"]].float()
        delta = b @ a
        # GGUF reader shape ordering can differ from PyTorch linear ordering;
        # compare against either equivalent orientation, without transposing data silently.
        compatible = tuple(weight.shape) == tuple(delta.shape) or tuple(weight.T.shape) == tuple(delta.shape)
        if not compatible:
            raise RuntimeError(f"Representative dimensions disagree: GGUF={tuple(weight.shape)} LoRA_delta={tuple(delta.shape)}")
        combined = (weight + delta) if tuple(weight.shape) == tuple(delta.shape) else (weight.T + delta)
        representative_pass = bool(
            torch.isfinite(delta).all().item()
            and torch.isfinite(combined).all().item()
        )
        print(
            f"[REPRESENTATIVE_RESULT] delta_shape={tuple(delta.shape)} "
            f"weight_shape={tuple(weight.shape)} finite={representative_pass} "
            f"delta_norm={delta.norm().item():.4g}"
        )
        del matrix_np, weight, a, b, delta, combined
    else:
        print("[REPRESENTATIVE_RESULT] SKIP no exact attn.wk target was mapped")

    passed = (
        finite and len(complete) > 0 and not incomplete and not unexpected
        and not missing and not bad_adapter_shapes and not expected_target_mismatches
        and known_module_failures == 0 and representative_pass
    )
    print(
        f"[RESULT] {'PASS' if passed else 'REVIEW'}_LORA_GGUF_MAPPING "
        f"mapped={mapped}/{len(complete)} representative={representative_pass}"
    )
    del state, reader, gguf_tensors


def main() -> None:
    inspect_lora(choose_lora())


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        if os.environ.get("KREA_DEBUG_TRACEBACK") == "1":
            traceback.print_exc()
        sys.exit(1)
