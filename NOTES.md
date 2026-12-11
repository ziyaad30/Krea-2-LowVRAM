# Krea 2 LowVRAM — project notes

## Current scope

Start with the standalone Qwen-Image VAE used by Krea 2 Turbo. The existing
Qwen3-VL 4B text-encoder integration is already working in the user's
environment; preserve and reuse it rather than rebuilding the text encoder.

## Local model paths

The Qwen-Image VAE checkpoint is located at:

`C:\Users\User\PycharmProjects\pythonProject\models\vae\qwen_image_vae.safetensors`

The path is defined as `QWEN_IMAGE_VAE_PATH` in
`management/settings.py`. Keep machine-specific paths in that settings
module rather than scattering them through the engine.

## VAE configuration

The architecture and latent-normalization values are stored in
`engine/qwen_image_vae_config.py` as `QWEN_IMAGE_VAE_CONFIG`. A separate
downloaded `config.json` is not required for this project.

Important interface details:
- VAE latent channel count: `z_dim = 16`.
- Spatial compression: expected Qwen-Image VAE behavior is 8x; verify against
  the actual checkpoint and implementation.
- `latents_mean` and `latents_std` are 16-channel values and must be applied
  exactly as required by the Krea transformer pipeline.
- Preserve the source spelling `temperal_downsample`.

## First milestone — VAE only

1. Load the standalone Qwen-Image VAE checkpoint with the matching architecture.
2. Encode a real test image.
3. Keep the latent in RAM only; do not write intermediate latent files.
4. Decode it and compare reconstruction visually and numerically.
5. Measure encode/decode time, CPU RAM, and CUDA VRAM.
6. Verify the exact latent normalization/denormalization convention used by
   Krea before connecting VAE latents to the transformer.

A successful image round-trip alone does not prove transformer-compatible
latent normalization.

## Project constraints

- Keep diagnostics in one reusable root `debug.py`; extend it as needed.
- Keep this notes file updated with discoveries, decisions, tests, failures,
  timings, memory use, and next steps.
- Keep the project small; do not create disposable test scripts.
- Do not write intermediate latent/debug tensors to disk.
- Do not impose arbitrary fixed sampler-step limits.
- Do not modify the separate H3 project/repository.
- Clearly distinguish inspected facts from tests actually executed.
