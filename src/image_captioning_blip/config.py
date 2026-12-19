"""Configuration and hardware resolution helpers for BLIP captioning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DEFAULT_MODEL_ID = "Salesforce/blip-image-captioning-base"

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff", ".tif"}
)


@dataclass(frozen=True)
class CaptionConfig:
    """Runtime settings for BLIP image captioning."""

    model_id: str = DEFAULT_MODEL_ID
    device: str = "auto"
    max_new_tokens: int = 50
    num_beams: int = 3

    def __post_init__(self) -> None:
        if not self.model_id or not self.model_id.strip():
            raise ValueError("model_id must be a non-empty string.")
        if not self.device or not self.device.strip():
            raise ValueError("device must be a non-empty string.")
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1.")
        if self.num_beams < 1:
            raise ValueError("num_beams must be at least 1.")


def resolve_device(requested: str, torch_module: Any | None = None) -> str:
    """Resolve 'auto' to the best available compute device (cuda -> mps -> cpu)."""
    normalized = requested.strip().lower()
    if normalized != "auto":
        return requested.strip()

    if torch_module is None:
        import torch as torch_module

    if hasattr(torch_module, "cuda") and torch_module.cuda.is_available():
        return "cuda"

    mps_backend = getattr(getattr(torch_module, "backends", None), "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return "mps"

    return "cpu"


def resolve_dtype(device: str, torch_module: Any | None = None) -> Any:
    """Select float16 on CUDA for speed/memory efficiency and float32 elsewhere."""
    if torch_module is None:
        import torch as torch_module

    if device.strip().lower().startswith("cuda"):
        return torch_module.float16
    return torch_module.float32
