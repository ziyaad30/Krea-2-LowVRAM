"""Standalone Qwen3-VL GGUF text-encoder diagnostic.

Run this file directly from PyCharm. It loads the configured GGUF with the
same low-level llama.cpp API used by the existing encoder integration.
No tensors or embeddings are written to disk.
"""

from __future__ import annotations

import ctypes
import gc
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import llama_cpp


MODEL_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\text_encoders\Qwen3VL-4B-Instruct-Q4_K_M.gguf"
)
TEST_PROMPT = "A small red bird sitting on a branch in soft morning light."
MAX_TOKENS = 256


def _api_names():
    names = set(dir(llama_cpp))
    try:
        import llama_cpp.llama_cpp as binding
        names.update(dir(binding))
    except Exception:
        binding = llama_cpp
    candidates = sorted(
        name for name in names
        if "layer" in name.lower()
        or "embedding" in name.lower()
        or "output" in name.lower()
        or "hidden" in name.lower()
    )
    return binding, candidates


def _set_if_present(obj, name, value):
    if hasattr(obj, name):
        setattr(obj, name, value)
        return True
    return False


def _copy_embedding(pointer, width):
    if pointer is None:
        raise RuntimeError("llama_get_embeddings_ith returned NULL")
    try:
        return np.ctypeslib.as_array(pointer, shape=(width,)).copy()
    except Exception as exc:
        raise RuntimeError(
            f"Could not copy embedding pointer ({type(pointer).__name__}): {exc}"
        ) from exc


def run():
    print("[START] Qwen3-VL low-level GGUF encoder diagnostic", flush=True)
    print(f"[FILE] exists={MODEL_PATH.is_file()} name={MODEL_PATH.name}", flush=True)
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(str(MODEL_PATH))

    binding, candidates = _api_names()
    print(f"[API] layer_output_candidates={','.join(candidates[:20]) or 'none'}", flush=True)

    model = vocab = ctx = None
    started = time.perf_counter()
    try:
        model_params = llama_cpp.llama_model_default_params()
        _set_if_present(model_params, "n_gpu_layers", -1)
        model = llama_cpp.llama_model_load_from_file(
            str(MODEL_PATH).encode("utf-8"), model_params
        )
        if model is None:
            raise RuntimeError("llama_model_load_from_file returned NULL")

        vocab = llama_cpp.llama_model_get_vocab(model)
        if vocab is None:
            raise RuntimeError("llama_model_get_vocab returned NULL")

        cparams = llama_cpp.llama_context_default_params()
        _set_if_present(cparams, "n_ctx", MAX_TOKENS)
        _set_if_present(cparams, "n_batch", MAX_TOKENS)
        _set_if_present(cparams, "n_ubatch", MAX_TOKENS)
        _set_if_present(cparams, "embeddings", True)
        # No pooling: retain one output embedding per token.
        _set_if_present(cparams, "pooling_type", 0)
        ctx = llama_cpp.llama_new_context_with_model(model, cparams)
        if ctx is None:
            raise RuntimeError("llama_new_context_with_model returned NULL")

        n_embd = int(llama_cpp.llama_n_embd(model))
        n_vocab = int(llama_cpp.llama_vocab_n_tokens(vocab)) if hasattr(
            llama_cpp, "llama_vocab_n_tokens"
        ) else -1

        prompt = TEST_PROMPT.encode("utf-8")
        token_buffer = (llama_cpp.llama_token * MAX_TOKENS)()
        n_tokens = int(llama_cpp.llama_tokenize(
            vocab, prompt, len(prompt), token_buffer, MAX_TOKENS, True, False
        ))
        if n_tokens <= 0:
            raise RuntimeError(f"llama_tokenize returned {n_tokens}")

        batch = llama_cpp.llama_batch_get_one(token_buffer, n_tokens)
        decode_rc = int(llama_cpp.llama_decode(ctx, batch))
        if decode_rc != 0:
            raise RuntimeError(f"llama_decode returned {decode_rc}")

        embeddings = []
        getter = getattr(llama_cpp, "llama_get_embeddings_ith", None)
        if getter is None:
            getter = getattr(binding, "llama_get_embeddings_ith", None)
        if getter is None:
            raise RuntimeError("llama_get_embeddings_ith is unavailable")

        for token_index in range(n_tokens):
            pointer = getter(ctx, token_index)
            embeddings.append(_copy_embedding(pointer, n_embd))

        result = np.stack(embeddings).astype(np.float32, copy=False)
        finite = bool(np.isfinite(result).all())
        elapsed = time.perf_counter() - started

        print(
            f"[ENCODER] tokens={n_tokens} width={n_embd} "
            f"shape={result.shape} finite={finite} "
            f"min={float(result.min()):.5g} max={float(result.max()):.5g}",
            flush=True,
        )
        print(
            f"[RESULT] {'PASS' if finite else 'FAIL'}_FINAL_TOKEN_EMBEDDINGS "
            f"decode=llama_decode vocab={n_vocab} elapsed_s={elapsed:.1f} "
            f"layer_tap_api_candidates={len(candidates)}",
            flush=True,
        )
        del result, embeddings
        if not finite:
            raise RuntimeError("Final token embeddings contain NaN or Inf")

    finally:
        if ctx is not None:
            free_ctx = getattr(llama_cpp, "llama_free", None)
            if free_ctx is not None:
                free_ctx(ctx)
        if model is not None:
            free_model = getattr(llama_cpp, "llama_model_free", None)
            if free_model is not None:
                free_model(model)
        gc.collect()


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}", flush=True)
        if os.environ.get("KREA_DEBUG_TRACEBACK") == "1":
            traceback.print_exc()
        sys.exit(1)
