"""Local image captioning using Salesforce BLIP."""

from .config import DEFAULT_MODEL_ID, SUPPORTED_IMAGE_EXTENSIONS, CaptionConfig
from .engine import BlipCaptioner, CaptionResult, load_image

__all__ = [
    "BlipCaptioner",
    "CaptionConfig",
    "CaptionResult",
    "DEFAULT_MODEL_ID",
    "SUPPORTED_IMAGE_EXTENSIONS",
    "load_image",
]

__version__ = "0.2.0"
