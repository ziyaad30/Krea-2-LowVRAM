"""Isolated Qwen3-VL encoder used by the Krea debug pipeline.

The worker runs in a spawned child process so llama.cpp and its CUDA DLLs are
fully unloaded when the process exits. Only the small conditioning array is
sent back to the parent; no intermediate tensors are written to disk.
"""

from __future__ import annotations

import ctypes
import gc
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import multiprocessing as mp


MODEL_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\text_encoders\Qwen3VL-4B-Instruct-Q4_K_M.gguf"
)
TEST_PROMPT = "A small red bird sitting on a branch in soft morning light."
MAX_TOKENS = 8192



_LOG_CALLBACK = None


def _disable_llama_cpp_logging():
    """Disable native llama.cpp log output, not just Python stderr."""
    global _LOG_CALLBACK
    setter = getattr(llama_cpp, "llama_log_set", None)
    if setter is None:
        try:
            import llama_cpp.llama_cpp as binding
            setter = getattr(binding, "llama_log_set", None)
        except Exception:
            setter = None
    if setter is None:
        print("[LOG] llama_cpp_verbose=off native_callback=unavailable", flush=True)
        return False
    callback_type = ctypes.CFUNCTYPE(
        None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p
    )
    _LOG_CALLBACK = callback_type(lambda level, message, user_data: None)
    try:
        setter(_LOG_CALLBACK, None)
        print("[LOG] llama_cpp_verbose=off native_callback=installed", flush=True)
        return True
    except Exception as exc:
        _LOG_CALLBACK = None
        print(
            f"[LOG] llama_cpp_verbose=off native_callback=failed "
            f"reason={type(exc).__name__}",
            flush=True,
        )
        return False


def _describe_layer_api(binding):
    fn = getattr(binding, "llama_get_layer_output", None)
    if fn is None:
        fn = getattr(llama_cpp, "llama_get_layer_output", None)
    if fn is None:
        print("[LAYER_API] present=False", flush=True)
        return
    try:
        import inspect
        signature = str(inspect.signature(fn))
    except Exception:
        signature = "unavailable"
    argtypes = getattr(fn, "argtypes", None)
    argnames = (
        ",".join(getattr(x, "__name__", str(x)) for x in argtypes)
        if argtypes else "unspecified"
    )
    doc = (getattr(fn, "__doc__", None) or "").strip().splitlines()
    docline = doc[0][:100] if doc else "none"
    print(
        f"[LAYER_API] present=True signature={signature[:120]} "
        f"argtypes={argnames[:120]} doc={docline}",
        flush=True,
    )



def _print_native_build_location(binding):
    import os
    import llama_cpp
    module_path = getattr(binding, "__file__", None) or getattr(llama_cpp, "__file__", None)
    native_path = None
    for owner in (binding, llama_cpp):
        for attr in ("_lib", "lib", "llama_cpp"):
            obj = getattr(owner, attr, None)
            name = getattr(obj, "_name", None)
            if name:
                native_path = name
                break
        if native_path:
            break
    print(
        f"[NATIVE] python_module={os.path.abspath(module_path) if module_path else 'unknown'} "
        f"library={os.path.abspath(native_path) if native_path and os.path.exists(native_path) else native_path or 'not_exposed'}",
        flush=True,
    )



def _print_native_build_metadata(binding):
    import hashlib
    import importlib.metadata
    import os
    from pathlib import Path

    library = None
    for owner in (binding, llama_cpp):
        for attr in ("_lib", "lib", "llama_cpp"):
            obj = getattr(owner, attr, None)
            name = getattr(obj, "_name", None)
            if name:
                library = Path(name)
                break
        if library:
            break

    try:
        package_version = importlib.metadata.version("llama-cpp-python")
    except Exception:
        package_version = getattr(llama_cpp, "__version__", "unknown")

    system_info = "unavailable"
    info_fn = getattr(binding, "llama_print_system_info", None)
    if info_fn is None:
        info_fn = getattr(llama_cpp, "llama_print_system_info", None)
    if info_fn is not None:
        try:
            raw = info_fn()
            system_info = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
            system_info = " ".join(system_info.split())[:220]
        except Exception as exc:
            system_info = f"error:{type(exc).__name__}"

    if library and library.is_file():
        digest = hashlib.sha256()
        with library.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        stat = library.stat()
        print(
            f"[BUILD] package={package_version} dll_bytes={stat.st_size} "
            f"dll_sha256={digest.hexdigest()} system={system_info}",
            flush=True,
        )
    else:
        print(
            f"[BUILD] package={package_version} dll=unresolved system={system_info}",
            flush=True,
        )

    try:
        import importlib.metadata as metadata
        dist = metadata.distribution("llama-cpp-python")
        direct_url = dist.read_text("direct_url.json")
        if direct_url:
            import json
            data = json.loads(direct_url)
            url = data.get("url", "unknown")
            commit = data.get("vcs_info", {}).get("commit_id", "unknown")
            print(f"[BUILD_SOURCE] url={url} commit={commit}", flush=True)
        else:
            print("[BUILD_SOURCE] direct_url=not_recorded", flush=True)
    except Exception:
        print("[BUILD_SOURCE] metadata=unavailable", flush=True)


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





_KREA_HF_LAYERS = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)
_KREA_TENSOR_NAMES = tuple(f"l_out-{layer - 1}" for layer in _KREA_HF_LAYERS)
_KREA_HIDDEN_WIDTH = 2560


def _resolve_ggml_callback_symbols(binding):
    """Resolve GGML C symbols from the installed llama/ggml DLLs."""
    handles = []
    libraries = []
    native = getattr(binding, "_lib", None)
    if native is not None:
        libraries.append(native)

    package_dir = Path(getattr(binding, "__file__", "")).parent
    lib_dir = package_dir / "lib"
    if lib_dir.is_dir():
        for dll in lib_dir.glob("*.dll"):
            try:
                handle = ctypes.CDLL(str(dll))
                handles.append(handle)
                libraries.append(handle)
            except OSError:
                pass

    found = {}
    for name in ("ggml_get_name", "ggml_nbytes", "ggml_backend_tensor_get"):
        for library in libraries:
            try:
                found[name] = getattr(library, name)
                break
            except AttributeError:
                continue

    if "ggml_get_name" in found:
        found["ggml_get_name"].argtypes = [ctypes.c_void_p]
        found["ggml_get_name"].restype = ctypes.c_char_p
    if "ggml_nbytes" in found:
        found["ggml_nbytes"].argtypes = [ctypes.c_void_p]
        found["ggml_nbytes"].restype = ctypes.c_size_t
    if "ggml_backend_tensor_get" in found:
        found["ggml_backend_tensor_get"].argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t
        ]
        found["ggml_backend_tensor_get"].restype = None

    return found, handles


def _install_krea_layer_callback(cparams, binding):
    """Install a GGML post-eval callback and return its retained state."""
    callback_type = getattr(binding, "ggml_backend_sched_eval_callback", None)
    if callback_type is None or not hasattr(cparams, "cb_eval"):
        print("[CALLBACK_API] available=False reason=cb_eval_binding_missing", flush=True)
        return None

    symbols, handles = _resolve_ggml_callback_symbols(binding)
    required = ("ggml_get_name", "ggml_nbytes", "ggml_backend_tensor_get")
    missing_symbols = [name for name in required if name not in symbols]
    if missing_symbols:
        print(
            f"[CALLBACK_API] available=False missing={','.join(missing_symbols)}",
            flush=True,
        )
        return None

    captured = {}
    errors = []

    def _capture(tensor_ptr, ask, user_data):
        if not tensor_ptr or ask:
            return True
        try:
            tensor = ctypes.c_void_p(tensor_ptr)
            raw_name = symbols["ggml_get_name"](tensor)
            name = raw_name.decode("utf-8", "replace") if raw_name else ""
            if name not in _KREA_TENSOR_NAMES:
                return True

            n_bytes = int(symbols["ggml_nbytes"](tensor))
            if n_bytes <= 0 or n_bytes % ctypes.sizeof(ctypes.c_float):
                errors.append(f"{name}:invalid_nbytes={n_bytes}")
                return True

            count = n_bytes // ctypes.sizeof(ctypes.c_float)
            buffer = (ctypes.c_float * count)()
            symbols["ggml_backend_tensor_get"](
                tensor, ctypes.cast(buffer, ctypes.c_void_p), 0, n_bytes
            )
            values = np.ctypeslib.as_array(buffer).copy()
            if values.size % _KREA_HIDDEN_WIDTH:
                errors.append(f"{name}:elements={values.size}")
                return True
            captured[name] = values.reshape(-1, _KREA_HIDDEN_WIDTH)
        except Exception as exc:
            errors.append(type(exc).__name__)
        return True

    callback_ref = callback_type(_capture)
    try:
        cparams.cb_eval = callback_ref
        cparams.cb_eval_user_data = None
    except Exception as exc:
        print(
            f"[CALLBACK_API] available=False reason={type(exc).__name__}",
            flush=True,
        )
        return None

    print(
        f"[CALLBACK_API] available=True targets={len(_KREA_TENSOR_NAMES)} "
        f"symbols={len(required)}",
        flush=True,
    )
    return {
        "callback": callback_ref,
        "captured": captured,
        "errors": errors,
        "dll_handles": handles,
    }


def _report_krea_layer_capture(state, expected_tokens):
    if state is None:
        print("[CAPTURE] status=UNAVAILABLE", flush=True)
        return False

    captured = state["captured"]
    found = [name for name in _KREA_TENSOR_NAMES if name in captured]
    shapes_ok = all(
        captured[name].ndim == 2
        and captured[name].shape == (expected_tokens, _KREA_HIDDEN_WIDTH)
        for name in found
    )
    finite = all(np.isfinite(captured[name]).all() for name in found)
    missing = len(_KREA_TENSOR_NAMES) - len(found)
    errors = len(state["errors"])
    passed = len(found) == len(_KREA_TENSOR_NAMES) and shapes_ok and finite and errors == 0
    shape_text = ",".join(
        f"{captured[name].shape[0]}x{captured[name].shape[1]}" for name in found[:2]
    ) or "none"
    print(
        f"[CAPTURE] found={len(found)}/12 missing={missing} "
        f"shape_ok={shapes_ok} finite={finite} errors={errors} "
        f"sample_shape={shape_text}",
        flush=True,
    )
    print(
        f"[RESULT] {'PASS' if passed else 'CHECK'}_KREA_LAYER_CALLBACK",
        flush=True,
    )
    return passed


def _probe_layer_output(binding, ctx, expected_tokens, expected_width, reference):
    """Probe the custom llama_get_layer_output ABI used by the user's H3 code."""
    fn = getattr(binding, "llama_get_layer_output", None)
    if fn is None:
        fn = getattr(llama_cpp, "llama_get_layer_output", None)
    if fn is None:
        print("[LAYER_OUTPUT] available=False", flush=True)
        return False

    token_count = ctypes.c_int32(0)
    embedding_width = ctypes.c_int32(0)
    try:
        pointer = fn(
            ctx,
            ctypes.byref(token_count),
            ctypes.byref(embedding_width),
        )
        count = int(token_count.value)
        width = int(embedding_width.value)
        if not pointer or count <= 0 or width <= 0:
            print(
                f"[LAYER_OUTPUT] available=True valid=False "
                f"tokens={count} width={width}",
                flush=True,
            )
            return False

        raw = ctypes.cast(
            pointer,
            ctypes.POINTER(ctypes.c_float * (count * width)),
        ).contents
        array = np.ctypeslib.as_array(raw).copy().reshape(count, width)
        finite = bool(np.isfinite(array).all())
        shape_match = count == expected_tokens and width == expected_width
        max_diff = (
            float(np.max(np.abs(array - reference)))
            if shape_match else float("nan")
        )
        print(
            f"[LAYER_OUTPUT] available=True tokens={count} width={width} "
            f"shape_match={shape_match} finite={finite} "
            f"max_diff_vs_ith={max_diff:.6g} "
            f"layer_index_argument=False",
            flush=True,
        )
        return bool(shape_match and finite)
    except Exception as exc:
        print(
            f"[LAYER_OUTPUT] available=True call_ok=False "
            f"error={type(exc).__name__}:{str(exc)[:120]}",
            flush=True,
        )
        return False



def _inspect_layer24_source_checkout():
    """Inspect the source checkout used by the original layer-24 wheel build."""
    root = Path(
        r"C:\\Users\\User\\PycharmProjects\\TTS_Final\\llama-cpp-python-layer-test"
    )
    vendor = root / "vendor" / "llama.cpp"
    if not root.is_dir():
        print(f"[SOURCE_CHECKOUT] exists=False expected={root}", flush=True)
        return

    def git(*args):
        try:
            result = subprocess.run(
                ["git", "-C", str(root), *args],
                capture_output=True, text=True, timeout=8, check=False,
            )
            return result.stdout.strip() if result.returncode == 0 else "unavailable"
        except Exception:
            return "unavailable"

    head = git("rev-parse", "--short", "HEAD")
    status = git("status", "--short")
    submodule = git("submodule", "status", "vendor/llama.cpp")
    print(
        f"[SOURCE_CHECKOUT] exists=True head={head} "
        f"dirty={'yes' if status else 'no_or_unavailable'} "
        f"submodule={submodule[:100] or 'unavailable'}",
        flush=True,
    )

    hits = []
    for base in (vendor / "src", vendor / "include", root / "llama_cpp"):
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if path.suffix.lower() not in (".c", ".cc", ".cpp", ".h", ".hpp", ".py"):
                continue
            try:
                with path.open("r", encoding="utf-8", errors="ignore") as stream:
                    for line_no, line in enumerate(stream, 1):
                        if "llama_get_layer_output" in line or "block-24 hidden states" in line:
                            hits.append(f"{path.relative_to(root)}:{line_no}")
                            if len(hits) >= 8:
                                break
            except OSError:
                pass
            if len(hits) >= 8:
                break
        if len(hits) >= 8:
            break
    print(
        f"[SOURCE_HITS] count={len(hits)} "
        f"locations={';'.join(hits) if hits else 'none'}",
        flush=True,
    )


def _encode_conditioning(prompt=None):
    global llama_cpp
    import llama_cpp
    print("[START] Qwen3-VL low-level GGUF encoder diagnostic", flush=True)
    print(f"[FILE] exists={MODEL_PATH.is_file()} name={MODEL_PATH.name}", flush=True)
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(str(MODEL_PATH))

    _disable_llama_cpp_logging()
    binding, candidates = _api_names()
    _describe_layer_api(binding)
    _print_native_build_location(binding)
    _print_native_build_metadata(binding)
    _inspect_layer24_source_checkout()
    print(f"[API] layer_output_candidates={','.join(candidates[:20]) or 'none'}", flush=True)

    model = vocab = ctx = None
    started = time.perf_counter()
    try:
        from management.settings import QWEN_TEXT_ENCODER_N_GPU_LAYERS

        model_params = llama_cpp.llama_model_default_params()
        _set_if_present(model_params, "n_gpu_layers", QWEN_TEXT_ENCODER_N_GPU_LAYERS)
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
        callback_state = _install_krea_layer_callback(cparams, binding)
        ctx = llama_cpp.llama_new_context_with_model(model, cparams)
        if ctx is None:
            raise RuntimeError("llama_new_context_with_model returned NULL")

        n_embd = int(llama_cpp.llama_n_embd(model))
        n_vocab = int(llama_cpp.llama_vocab_n_tokens(vocab)) if hasattr(
            llama_cpp, "llama_vocab_n_tokens"
        ) else -1

        # Match the Krea 2 Qwen3-VL chat template used by its text encoder.
        system_prefix = (
            "<|im_start|>system\\n"
            "Describe the image by detailing the color, shape, size, texture, quantity, text, "
            "spatial relationships of the objects and background:<|im_end|>\\n"
            "<|im_start|>user\\n"
        )
        formatted_prompt = (
            system_prefix + (prompt or TEST_PROMPT) + "<|im_end|>\\n"
            "<|im_start|>assistant\\n"
        )
        prompt_bytes = formatted_prompt.encode("utf-8")
        prefix_bytes = system_prefix.encode("utf-8")
        token_buffer = (llama_cpp.llama_token * MAX_TOKENS)()
        prefix_buffer = (llama_cpp.llama_token * MAX_TOKENS)()
        n_tokens = int(llama_cpp.llama_tokenize(
            vocab, prompt_bytes, len(prompt_bytes), token_buffer,
            MAX_TOKENS, False, True
        ))
        prefix_tokens = int(llama_cpp.llama_tokenize(
            vocab, prefix_bytes, len(prefix_bytes), prefix_buffer,
            MAX_TOKENS, False, True
        ))
        if n_tokens <= 0 or prefix_tokens <= 0:
            raise RuntimeError(
                f"llama_tokenize returned full={n_tokens} prefix={prefix_tokens}"
            )
        prefix_matches = list(token_buffer[:prefix_tokens]) == list(prefix_buffer[:prefix_tokens])
        print(
            f"[KREA_PROMPT] full_tokens={n_tokens} prefix_tokens={prefix_tokens} "
            f"prefix_match={prefix_matches} prompt_chars={len(formatted_prompt)}",
            flush=True,
        )
        if not prefix_matches:
            raise RuntimeError("Krea system-prefix tokenization does not match full prompt")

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
        layer_output_ok = _probe_layer_output(
            binding, ctx, n_tokens, n_embd, result
        )
        capture_ok = _report_krea_layer_capture(callback_state, n_tokens)
        if capture_ok:
            stacked = np.stack(
                [callback_state["captured"][name] for name in _KREA_TENSOR_NAMES],
                axis=1,
            )
            conditioned = np.ascontiguousarray(stacked[prefix_tokens:])
            conditioning_finite = bool(np.isfinite(conditioned).all())
            print(
                f"[KREA_CONDITIONING] raw={stacked.shape} "
                f"prefix_removed={prefix_tokens} output={conditioned.shape} "
                f"finite={conditioning_finite}",
                flush=True,
            )
            print(
                f"[RESULT] {'PASS' if conditioning_finite and conditioned.shape[1:] == (12, 2560) else 'FAIL'}_KREA_PROMPT_CONDITIONING",
                flush=True,
            )
            del stacked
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
            f"layer_tap_api_candidates={len(candidates)} "
            f"custom_layer_output={'PASS' if layer_output_ok else 'NO_MATCH'}",
            flush=True,
        )
        del result, embeddings
        if not finite:
            raise RuntimeError("Final token embeddings contain NaN or Inf")

        # Release llama.cpp's CUDA context and model before loading Krea weights.
        if ctx is not None:
            free_ctx = getattr(llama_cpp, "llama_free", None)
            if free_ctx is not None:
                free_ctx(ctx)
            ctx = None
        if model is not None:
            free_model = getattr(llama_cpp, "llama_model_free", None)
            if free_model is not None:
                free_model(model)
            model = None
        vocab = None
        gc.collect()
        print("[LLAMA_RELEASE] context_freed=True model_freed=True gc=done", flush=True)

        if not (capture_ok and conditioning_finite and conditioned.shape[1:] == (12, 2560)):
            raise RuntimeError("Real Qwen conditioning invalid; Krea pipeline was not started")
        print(
            f"[ENCODER_RESULT] conditioning_shape={conditioned.shape} "
            f"finite={conditioning_finite} status=READY_FOR_KREA",
            flush=True,
        )
        return np.ascontiguousarray(conditioned)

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


def _encoder_process_entry(connection, prompt):
    """Child-process entry: llama_cpp exists only in this disposable process."""
    try:
        conditioning = _encode_conditioning(prompt)
        connection.send(("ok", conditioning))
    except Exception as exc:
        connection.send(("error", f"{type(exc).__name__}: {exc}"))
        if os.environ.get("KREA_DEBUG_TRACEBACK") == "1":
            traceback.print_exc()
        raise
    finally:
        connection.close()


def encode_conditioning_isolated(prompt=None):
    """Run Qwen in a spawned process and return taps after llama.cpp is unloaded."""
    context = mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=_encoder_process_entry, args=(child, prompt), name="KreaQwenEncoder")
    process.start()
    child.close()
    try:
        if not parent.poll(3600):
            process.terminate()
            process.join()
            raise TimeoutError("Qwen encoder worker exceeded 3600 seconds")
        status, payload = parent.recv()
    finally:
        parent.close()
    process.join()
    if status != "ok":
        raise RuntimeError(f"Qwen encoder worker failed: {payload}")
    if process.exitcode != 0:
        raise RuntimeError(f"Qwen encoder worker exited with code {process.exitcode}")
    print(
        f"[LLAMA_PROCESS_EXIT] worker_exitcode={process.exitcode} "
        "llama_cpp_process_destroyed=True",
        flush=True,
    )
    return payload


if __name__ == "__main__":
    try:
        result = encode_conditioning_isolated()
        print(f"[RESULT] PASS_ISOLATED_QWEN_ENCODER shape={result.shape}", flush=True)
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}", flush=True)
        if os.environ.get("KREA_DEBUG_TRACEBACK") == "1":
            traceback.print_exc()
        sys.exit(1)
