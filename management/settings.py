"""Local model paths for the Krea 2 LowVRAM project."""

from pathlib import Path

# Qwen-Image VAE checkpoint used by Krea 2 Turbo.
QWEN_IMAGE_VAE_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\vae\qwen_image_vae.safetensors"
)

# Quantized Krea 2 Turbo diffusion transformer.
KREA_TRANSFORMER_GGUF_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\Krea-2-Turbo-Q4_K_M.gguf"
)


# Optional Mystic Krea 2 LoRA. It is never opened unless enabled in Studio.
MYSTIC_LORA_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\loras\Mystic.safetensors"
)
MYSTIC_LORA_STRENGTH = 1.0
