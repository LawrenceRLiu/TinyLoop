"""The single weight artifact used by the runtime and benchmark harness."""

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILENAME = "Inkling-2-Mini-UD-Q4_K_M.gguf"
CHECKPOINT = ROOT / "baselines/models" / FILENAME
REVISION = "8078d149286eec7193795413b9e0643da6d11fa1"
IDENTITY = f"unsloth/Inkling-2-Mini-GGUF/{FILENAME}@{REVISION}"
SHA256 = "78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae"


def verify(path=CHECKPOINT):
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError(
            f"Wrong checkpoint at {path}: expected {SHA256}, found {digest}"
        )
    return digest
