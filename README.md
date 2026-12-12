# Krea 2 LowVRAM Studio

Standalone Flask UI for local Krea 2 Turbo text-to-image generation.

## Launch

Open `app.py` in PyCharm and press **Run**. Then open:

`http://127.0.0.1:7860`

No command-line prompts or arguments are required. The browser UI controls prompt, dimensions, and inference steps and displays live generation progress and the resulting image.

## Runtime

- Qwen3-VL prompt encoding runs in its isolated worker; the worker exits before the parent imports Torch/CUDA.
- Krea 2 Turbo DiT runs through the standalone GGUF path.
- Final decode uses the standalone FP32 Qwen-Image VAE.
- Generated PNGs are saved under `outputs/`; intermediate latents remain in memory.
- Text-to-image only in this UI. Existing image-to-image work is kept separate and untouched.

## Requirements

Install the packages in `requirements.txt` into the existing CUDA-enabled Python environment. Keep the installed PyTorch build; do not replace it with a CPU-only build.

### 1280×720 — 8-step generation result

![Krea 2 generation result](outputs/krea_t2i_1797069305_1280x720_8steps.png)

**Elapsed:** 13:44
**Resolution:** 1280×720
**Steps:** 8
**GPU:** NVIDIA GTX 1650 4GB
