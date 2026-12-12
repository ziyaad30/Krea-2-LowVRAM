"""Flask web interface for Krea 2 Turbo. Run this file from PyCharm."""
from __future__ import annotations

import threading
import time
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory

from krea_debug import generate_image

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

app = Flask(__name__)
_state_lock = threading.Lock()
_generation_lock = threading.Lock()
_state = {
    "running": False, "stage": "idle", "message": "Ready to create",
    "step": 0, "total_steps": 0, "image": None, "error": None,
    "started_at": None, "elapsed_s": 0, "step_times": [], "eta_s": None,
}


def update_state(values):
    with _state_lock:
        if values.get("stage") == "sampling" and values.get("step_elapsed_s") is not None:
            times = _state.setdefault("step_times", [])
            times.append(float(values["step_elapsed_s"]))
            del times[:-3]
            completed = int(values.get("step", 0))
            total = int(values.get("total_steps", _state.get("total_steps", 0)))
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
        update_state({
            "running": True, "stage": "starting", "message": "Preparing generation…",
            "step": 0, "total_steps": config["steps"], "image": None,
            "error": None, "started_at": time.time(), "elapsed_s": 0, "step_times": [], "eta_s": None,
        })
        image_path = generate_image(**config, progress=update_state)
        update_state({"running": False, "stage": "complete", "message": "Generation complete",
                      "image": f"/outputs/{Path(image_path).name}"})
    except Exception as exc:
        update_state({"running": False, "stage": "error",
                      "message": "Generation stopped", "error": f"{type(exc).__name__}: {exc}"})
    finally:
        _generation_lock.release()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def status():
    with _state_lock:
        snapshot = dict(_state)
    if snapshot.get("started_at") and snapshot["running"]:
        snapshot["elapsed_s"] = round(time.time() - snapshot["started_at"], 1)
    snapshot.pop("step_times", None)
    return jsonify(snapshot)


@app.post("/api/generate")
def start_generation():
    data = request.get_json(silent=True) or {}
    prompt = str(data.get("prompt", "")).strip()
    try:
        steps = int(data.get("steps", 8))
        width = int(data.get("width", 256))
        height = int(data.get("height", 256))
        trim_block = int(data.get("trim_block", 7))
    except (TypeError, ValueError):
        return jsonify({"error": "Steps, dimensions and trim block must be whole numbers."}), 400
    if not prompt:
        return jsonify({"error": "Enter a prompt first."}), 400
    if steps <= 0:
        return jsonify({"error": "Steps must be greater than zero."}), 400
    if trim_block <= 0:
        return jsonify({"error": "Trim block interval must be greater than zero."}), 400
    if width <= 0 or height <= 0 or width % 16 or height % 16:
        return jsonify({"error": "Width and height must be positive multiples of 16."}), 400
    if (width // 8) % 2 or (height // 8) % 2:
        return jsonify({"error": "Dimensions must produce even VAE latent dimensions."}), 400
    if _state["running"]:
        return jsonify({"error": "A generation is already running."}), 409
    config = {"prompt": prompt, "steps": steps, "width": width, "height": height, "trim_block": trim_block}
    thread = threading.Thread(target=generation_worker, args=(config,), daemon=True)
    thread.start()
    return jsonify({"accepted": True})


@app.get("/outputs/<path:filename>")
def output_file(filename):
    return send_from_directory(OUTPUTS, filename)


if __name__ == "__main__":
    print("[START] Krea 2 Studio — http://127.0.0.1:7860", flush=True)
    app.run(host="127.0.0.1", port=7860, debug=False, threaded=True, use_reloader=False)
