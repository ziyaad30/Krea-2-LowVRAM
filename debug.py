"""Reusable Mystic Krea 2 LoRA checkpoint diagnostic.

Press Run in PyCharm, select Mystic.safetensors, and inspect/load its tensors.
This is a CPU-only checkpoint audit: no model is modified and no files are written.
"""

from __future__ import annotations

import re
import sys
import traceback
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file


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


def inspect_lora(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"LoRA file not found: {path}")

    print("[START] Mystic Krea 2 LoRA checkpoint audit", flush=True)
    print(f"[FILE] name={path.name} size_mib={path.stat().st_size / (1024 ** 2):.1f}")

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        metadata = handle.metadata() or {}
        shapes = {key: tuple(handle.get_slice(key).get_shape()) for key in keys}

    print(f"[HEADER] tensors={len(keys)} metadata={len(metadata)}")
    for key, value in list(metadata.items())[:8]:
        print(f"[META] {key}={str(value)[:120]}")

    prefixes = Counter(key.split(".", 1)[0] for key in keys)
    print("[PREFIXES] " + " ".join(f"{name}={count}" for name, count in prefixes.most_common(8)))

    lora_a = [key for key in keys if re.search(r"(lora_A|lora_down|\.down\.)", key, re.I)]
    lora_b = [key for key in keys if re.search(r"(lora_B|lora_up|\.up\.)", key, re.I)]
    alpha = [key for key in keys if "alpha" in key.lower()]
    print(f"[ADAPTERS] down_or_A={len(lora_a)} up_or_B={len(lora_b)} alpha={len(alpha)}")

    print("[KEY_SAMPLE]")
    for key in keys[:12]:
        print(f"[KEY] {key} shape={shapes[key]}")

    print("[LOAD] Loading all checkpoint tensors into CPU memory...", flush=True)
    state = load_file(str(path), device="cpu")
    dtype_counts = Counter(str(t.dtype).replace("torch.", "") for t in state.values())
    finite = all(bool(torch.isfinite(t).all().item()) for t in state.values() if t.is_floating_point())
    loaded_bytes = sum(t.numel() * t.element_size() for t in state.values())
    print(
        f"[LOADED] tensors={len(state)} bytes_mib={loaded_bytes / (1024 ** 2):.1f} "
        f"dtypes={dict(dtype_counts)} finite={finite}"
    )

    shape_pairs = 0
    pair_mismatches = 0
    for key in lora_a:
        stem = re.sub(r"(lora_A|lora_down|\.down\.).*$", "", key, flags=re.I)
        candidates = [other for other in lora_b if other.startswith(stem)]
        if candidates:
            shape_pairs += 1
            a_shape, b_shape = shapes[key], shapes[candidates[0]]
            if len(a_shape) < 2 or len(b_shape) < 2 or a_shape[-2] != b_shape[-1]:
                pair_mismatches += 1

    print(f"[PAIRING] candidate_pairs={shape_pairs} shape_mismatch={pair_mismatches}")
    status = "PASS_SAFE_TENSORS_LOAD" if len(state) == len(keys) and finite else "FAIL_SAFE_TENSORS_LOAD"
    print(f"[RESULT] {status} (checkpoint loaded on CPU; GGUF target mapping not tested)")
    del state


def main() -> None:
    path = choose_lora()
    inspect_lora(path)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        if __import__("os").environ.get("KREA_DEBUG_TRACEBACK") == "1":
            traceback.print_exc()
        sys.exit(1)
