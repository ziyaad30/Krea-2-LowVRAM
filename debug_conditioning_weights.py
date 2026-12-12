"""Audit Krea 2 text-conditioning weights in the transformer GGUF.

Run directly from PyCharm. Metadata only: tensor payloads are not dequantized
or copied, and no files are written.
"""
from pathlib import Path
import re

from gguf import GGUFReader
from management.settings import KREA_TRANSFORMER_GGUF_PATH


def main():
    path = Path(KREA_TRANSFORMER_GGUF_PATH)
    if not path.is_file():
        raise FileNotFoundError(path)

    reader = GGUFReader(str(path), mode="r")
    shared = [t for t in reader.tensors if not re.match(r"^blocks\.\d+\.", t.name)]
    pattern = re.compile(r"text|caption|fusion|refiner|txt|layer|embed|project", re.I)
    selected = [t for t in shared if pattern.search(t.name)]

    print("[START] Krea text-conditioning GGUF weight audit")
    print(f"[FILE] {path.name}")
    print(f"[SHARED] total={len(shared)} text_related={len(selected)}")
    for tensor in selected:
        shape = tuple(int(v) for v in tensor.shape)
        print(f"[WEIGHT] {tensor.name} shape={shape} type={tensor.tensor_type.name} bytes={int(tensor.n_bytes)}")
    print(f"[RESULT] {'PASS' if selected else 'CHECK_NAMES'}_TEXT_WEIGHT_INVENTORY")
    del reader


if __name__ == "__main__":
    main()
