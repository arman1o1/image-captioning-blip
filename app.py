"""Backward-compatible Gradio launch entrypoint (`python app.py`)."""

from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path
from typing import Any

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from image_captioning_blip.engine import BlipCaptioner  # noqa: E402
from image_captioning_blip.ui import build_demo, caption_for_ui  # noqa: E402

_DEFAULT_CAPTIONER: BlipCaptioner | None = None
_CAPTIONER_LOCK = threading.Lock()


def get_captioner() -> BlipCaptioner:
    """Return a lazily initialized process-wide BLIP captioner."""
    global _DEFAULT_CAPTIONER
    if _DEFAULT_CAPTIONER is None:
        with _CAPTIONER_LOCK:
            if _DEFAULT_CAPTIONER is None:
                _DEFAULT_CAPTIONER = BlipCaptioner()
    return _DEFAULT_CAPTIONER


def captioner(
    image: Any,
    prompt: str = "",
    max_new_tokens: int = 50,
    num_beams: int = 3,
) -> str:
    """Generate a caption for an uploaded image (backward-compatible helper)."""
    return caption_for_ui(
        image,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
        captioner=get_captioner(),
    )


def create_demo() -> Any:
    """Create the Gradio demo interface without eagerly loading model weights."""
    return build_demo(get_captioner())


def main() -> None:
    """Launch the local Gradio web interface."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    demo = create_demo()
    demo.launch()


if __name__ == "__main__":
    main()
