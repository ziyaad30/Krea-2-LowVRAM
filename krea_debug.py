"""Krea 2 Turbo integrated text-to-DiT diagnostic. Run this file in PyCharm."""

from __future__ import annotations

import os
import sys
import traceback

from krea_text_encoder import encode_conditioning_isolated


def main():
    print("[START] Krea 2 Turbo integrated text-to-DiT diagnostic", flush=True)
    qwen_taps = encode_conditioning_isolated()
    # Import Torch/Krea diagnostics only after the isolated llama.cpp worker exits.
    from debug import benchmark_shared_projection_execution, benchmark_dit_stack
    print(
        f"[PIPELINE] stage=qwen_complete taps_shape={qwen_taps.shape} "
        "llama_cpp_unloaded=True",
        flush=True,
    )
    caption_conditioning = benchmark_shared_projection_execution(qwen_taps)
    del qwen_taps
    print(f"[PIPELINE] stage=caption_ready shape={caption_conditioning.shape}", flush=True)
    benchmark_dit_stack(caption_conditioning)
    del caption_conditioning
    print("[RESULT] KREA_TEXT_TO_DIT_DIAGNOSTIC_COMPLETE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}", flush=True)
        if os.environ.get("KREA_DEBUG_TRACEBACK") == "1":
            traceback.print_exc()
        sys.exit(1)
