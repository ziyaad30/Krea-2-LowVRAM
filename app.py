"""Flask web interface for Krea 2 Turbo. Run this file from PyCharm."""
from __future__ import annotations

import logging
import subprocess
import threading
import time

import psutil
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory

from krea_generator import GenerationCancelled, generate_image

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

app = Flask(__name__)
_state_lock = threading.Lock()
_generation_lock = threading.Lock()
_cancel_event = threading.Event()
_state = {
    "running": False, "stage": "idle", "message": "Ready to create",
    "step": 0, "total_steps": 0, "denoising_completed": 0, "total_blocks": 0,
    "current_step": 0, "current_block": 0, "image": None, "error": None,
    "started_at": None, "elapsed_s": 0, "block_times": [], "eta_s": None,
}


def update_state(values):
    with _state_lock:
        if values.get("stage") == "denoising" and values.get("block_elapsed_s") is not None:
            times = _state.setdefault("block_times", [])
            times.append(float(values["block_elapsed_s"]))
            del times[:-8]
            completed = int(values.get("denoising_completed", _state.get("denoising_completed", 0)))
            total = int(values.get("total_blocks", _state.get("total_blocks", 0)))
            average = sum(times) / len(times)
            _state["eta_s"] = round(average * max(0, total - completed) + 2.0, 1)
        if values.get("stage") == "complete":
            _state["eta_s"] = 0.0
        _state.update(values)
        if _state.get("started_at"):
            _state["elapsed_s"] = round(time.time() - _state["started_at"], 1)

def generation_worker(config):
    if not _generation_lock.acquire(blocking=False):
        update_state({"running": False, "stage": "error", "error": "A generation is already running."})
        return
    try:
        _cancel_event.clear()
        update_state({
            "running": True, "stage": "starting", "message": "Preparing generation…",
            "step": 0, "total_steps": config["steps"],
            "denoising_completed": 0, "total_blocks": config["steps"] * 28,
            "current_step": 0, "current_block": 0,
            "image": None, "error": None, "started_at": time.time(),
            "elapsed_s": 0, "block_times": [], "eta_s": None,
        })
        image_path = generate_image(**config, progress=update_state, cancel_check=_cancel_event.is_set)
        update_state({"running": False, "stage": "complete", "message": "Generation complete",
                      "image": f"/outputs/{Path(image_path).name}"})
    except GenerationCancelled:
        update_state({"running": False, "stage": "cancelled", "message": "Generation cancelled",
                      "error": None, "eta_s": None})
    except Exception as exc:
        update_state({"running": False, "stage": "error",
                      "message": "Generation stopped", "error": f"{type(exc).__name__}: {exc}"})
    finally:
        _cancel_event.clear()
        _generation_lock.release()

@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/resources")
def resources():
    memory = psutil.virtual_memory()
    result = {
        "ram_used_gb": round((memory.total - memory.available) / (1024 ** 3), 1),
        "ram_total_gb": round(memory.total / (1024 ** 3), 1),
        "ram_percent": memory.percent,
        "gpu_used_gb": None, "gpu_total_gb": None, "gpu_percent": None,
        "gpu_util_percent": None, "gpu_available": False,
    }
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if completed.returncode == 0 and completed.stdout.strip():
            used, total, utilization = (float(value.strip()) for value in completed.stdout.strip().splitlines()[0].split(","))
            result.update({
                "gpu_used_gb": round(used / 1024, 2),
                "gpu_total_gb": round(total / 1024, 2),
                "gpu_percent": round(used / total * 100, 1) if total else 0,
                "gpu_util_percent": round(utilization, 1),
                "gpu_available": True,
            })
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return jsonify(result)


@app.get("/api/status")
def status():
    with _state_lock:
        snapshot = dict(_state)
    if snapshot.get("started_at") and snapshot["running"]:
        snapshot["elapsed_s"] = round(time.time() - snapshot["started_at"], 1)
    snapshot.pop("block_times", None)
    return jsonify(snapshot)


@app.post("/api/cancel")
def cancel_generation():
    if not _state.get("running"):
        return jsonify({"error": "No generation is running."}), 409
    _cancel_event.set()
    update_state({"stage": "cancelling", "message": "Cancelling after the current denoising block…"})
    return jsonify({"accepted": True})


@app.post("/api/generate")
def start_generation():
    data = request.get_json(silent=True) or {}
    prompt = str(data.get("prompt", "")).strip()
    try:
        steps = int(data.get("steps", 8))
        width = int(data.get("width", 256))
        height = int(data.get("height", 256))
        trim_block = int(data.get("trim_block", 7))
        seed = int(data.get("seed", -1))
        use_mystic_lora = data.get("use_mystic_lora", False)
    except (TypeError, ValueError):
        return jsonify({"error": "Steps, dimensions, trim block and seed must be whole numbers."}), 400
    if not prompt:
        return jsonify({"error": "Enter a prompt first."}), 400
    if steps <= 0:
        return jsonify({"error": "Steps must be greater than zero."}), 400
    if trim_block <= 0:
        return jsonify({"error": "Trim block interval must be greater than zero."}), 400
    if seed < -1:
        return jsonify({"error": "Seed must be -1 (random) or a non-negative integer."}), 400
    if not isinstance(use_mystic_lora, bool):
        return jsonify({"error": "Mystic LoRA selection must be true or false."}), 400
    if use_mystic_lora:
        from management.settings import MYSTIC_LORA_PATH
        if not Path(MYSTIC_LORA_PATH).is_file():
            return jsonify({"error": f"Mystic LoRA file not found: {MYSTIC_LORA_PATH}"}), 400
    if width <= 0 or height <= 0 or width % 16 or height % 16:
        return jsonify({"error": "Width and height must be positive multiples of 16."}), 400
    if (width // 8) % 2 or (height // 8) % 2:
        return jsonify({"error": "Dimensions must produce even VAE latent dimensions."}), 400
    if _state["running"]:
        return jsonify({"error": "A generation is already running."}), 409
    config = {"prompt": prompt, "steps": steps, "width": width, "height": height, "trim_block": trim_block, "seed": seed, "use_mystic_lora": use_mystic_lora}
    thread = threading.Thread(target=generation_worker, args=(config,), daemon=True)
    thread.start()
    return jsonify({"accepted": True})


@app.get("/outputs/<path:filename>")
def output_file(filename):
    return send_from_directory(OUTPUTS, filename)


if __name__ == "__main__":
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    print("[START] Krea 2 Studio — http://127.0.0.1:7860", flush=True)
    app.run(host="127.0.0.1", port=7860, debug=False, threaded=True, use_reloader=False)
