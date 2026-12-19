"""Gradio web interface for BLIP image captioning."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from .config import SUPPORTED_IMAGE_EXTENSIONS
from .engine import BlipCaptioner

logger = logging.getLogger(__name__)


def discover_example_paths(examples_dir: Path | None = None) -> list[Path]:
    """Locate bundled example images without depending on the current working directory."""
    candidates: list[Path] = []
    if examples_dir is not None:
        candidates.append(Path(examples_dir))
    else:
        repo_root = Path(__file__).resolve().parents[2]
        candidates.extend([repo_root / "examples", Path.cwd() / "examples"])

    for directory in candidates:
        if directory.is_dir():
            paths = sorted(
                path
                for path in directory.iterdir()
                if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            )
            if paths:
                return paths
    return []


def caption_for_ui(
    image: Any,
    prompt: str = "",
    max_new_tokens: int = 50,
    num_beams: int = 3,
    *,
    captioner: BlipCaptioner,
) -> str:
    """Safe Gradio callback that returns a caption string or user-friendly error message."""
    if image is None:
        return "No image provided."

    try:
        result = captioner.caption(
            image,
            prompt=prompt or None,
            max_new_tokens=int(max_new_tokens),
            num_beams=int(num_beams),
        )
        return result.caption
    except Exception as exc:
        logger.exception("Failed to generate caption in Gradio UI")
        return f"Error processing image: {exc}"


def build_demo(
    captioner: BlipCaptioner | None = None,
    *,
    examples_dir: Path | None = None,
    gradio_module: Any | None = None,
) -> Any:
    """Build the Gradio Interface for interactive image captioning."""
    gr = gradio_module
    if gr is None:
        import gradio as gr

    active_captioner = captioner or BlipCaptioner()
    cfg = active_captioner.config
    example_paths = discover_example_paths(examples_dir)
    examples = (
        [[str(path), "", cfg.max_new_tokens, cfg.num_beams] for path in example_paths]
        if example_paths
        else None
    )

    def _predict(image: Any, prompt: str, max_new_tokens: int, num_beams: int) -> str:
        return caption_for_ui(
            image,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            captioner=active_captioner,
        )

    return gr.Interface(
        fn=_predict,
        inputs=[
            gr.Image(type="pil", label="Upload Image"),
            gr.Textbox(
                label="Optional Prompt Prefix",
                placeholder="e.g. a photography of",
                lines=1,
            ),
            gr.Slider(
                minimum=10,
                maximum=128,
                value=cfg.max_new_tokens,
                step=1,
                label="Max New Tokens",
            ),
            gr.Slider(
                minimum=1,
                maximum=8,
                value=cfg.num_beams,
                step=1,
                label="Beam Search Width",
            ),
        ],
        outputs=gr.Textbox(label="Generated Caption", lines=2),
        title="Image Captioning using BLIP",
        description=(
            "Upload an image to generate an automatic or prompt-guided caption using "
            f"Salesforce BLIP ({cfg.model_id})."
        ),
        flagging_mode="never",
        examples=examples,
    )
