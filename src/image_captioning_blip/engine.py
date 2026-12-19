"""Lazy-loading Salesforce BLIP image captioning engine."""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from .config import DEFAULT_MODEL_ID, CaptionConfig, resolve_device, resolve_dtype

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CaptionResult:
    """Structured result for a single generated image caption."""

    caption: str
    source: str | None = None
    prompt: str | None = None
    model_id: str = DEFAULT_MODEL_ID
    device: str = "cpu"

    def to_dict(self) -> dict[str, str | None]:
        """Serialize the caption result for JSON output."""
        return {
            "caption": self.caption,
            "source": self.source,
            "prompt": self.prompt,
            "model_id": self.model_id,
            "device": self.device,
        }


def load_image(image: Image.Image | str | Path | None) -> tuple[Image.Image, str | None]:
    """Validate and load an image from a PIL object or filesystem path as RGB."""
    if image is None:
        raise ValueError("No image provided.")

    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        with Image.open(path) as opened:
            return opened.convert("RGB"), str(path)

    if isinstance(image, Image.Image):
        rgb = image.convert("RGB") if image.mode != "RGB" else image
        source = getattr(image, "filename", None) or None
        return rgb, source

    raise TypeError(f"Unsupported image input type: {type(image).__name__}")


def _validate_generation_params(max_new_tokens: int, num_beams: int) -> None:
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be at least 1.")
    if num_beams < 1:
        raise ValueError("num_beams must be at least 1.")


def _move_inputs_to_device(inputs: Any, device: str, dtype: Any | None) -> dict[str, Any]:
    """Move processor tensor outputs to the target device and dtype when supported."""
    moved: dict[str, Any] = {}
    for key, value in dict(inputs).items():
        if hasattr(value, "to"):
            if (
                key == "pixel_values"
                and dtype is not None
                and device.strip().lower().startswith("cuda")
            ):
                moved[key] = value.to(device=device, dtype=dtype)
            else:
                moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


class BlipCaptioner:
    """Thread-safe, lazy-loading wrapper around Salesforce BLIP captioning models."""

    def __init__(
        self,
        config: CaptionConfig | None = None,
        *,
        processor: Any | None = None,
        model: Any | None = None,
        torch_module: Any | None = None,
    ) -> None:
        self.config = config or CaptionConfig()
        self._processor = processor
        self._model = model
        self._torch = torch_module
        self._device: str | None = None
        self._dtype: Any | None = None
        self._load_lock = threading.Lock()

        if self._processor is not None and self._model is not None:
            if self._torch is not None or self.config.device.strip().lower() != "auto":
                self._device = resolve_device(self.config.device, self._torch)
            else:
                self._device = "cpu"
            if self._torch is not None:
                self._dtype = resolve_dtype(self._device, self._torch)

    @property
    def is_loaded(self) -> bool:
        """Return True once the processor and model are initialized."""
        return self._processor is not None and self._model is not None

    @property
    def device(self) -> str:
        """Return the resolved compute device (or configured value before load)."""
        return self._device or self.config.device

    def load(self) -> None:
        """Load the BLIP processor and model on first use."""
        if self.is_loaded:
            return

        with self._load_lock:
            if self.is_loaded:
                return

            if self._torch is None:
                import torch as torch_module

                self._torch = torch_module

            from transformers import BlipForConditionalGeneration, BlipProcessor

            device = resolve_device(self.config.device, self._torch)
            dtype = resolve_dtype(device, self._torch)

            logger.info("Loading BLIP model '%s' on device '%s'...", self.config.model_id, device)
            processor = BlipProcessor.from_pretrained(self.config.model_id)
            model = BlipForConditionalGeneration.from_pretrained(
                self.config.model_id,
                dtype=dtype,
            )
            model.to(device)
            model.eval()

            self._processor = processor
            self._model = model
            self._device = device
            self._dtype = dtype
            logger.info("BLIP model loaded successfully.")

    def _inference_context(self) -> contextlib.AbstractContextManager[Any]:
        if self._torch is not None and hasattr(self._torch, "inference_mode"):
            return self._torch.inference_mode()
        return contextlib.nullcontext()

    def caption(
        self,
        image: Image.Image | str | Path | None,
        *,
        prompt: str | None = None,
        max_new_tokens: int | None = None,
        num_beams: int | None = None,
    ) -> CaptionResult:
        """Generate a caption for a single image (optionally guided by a prompt prefix)."""
        tokens = self.config.max_new_tokens if max_new_tokens is None else max_new_tokens
        beams = self.config.num_beams if num_beams is None else num_beams
        _validate_generation_params(tokens, beams)

        rgb_image, source = load_image(image)
        self.load()

        clean_prompt = prompt.strip() if prompt and prompt.strip() else None
        if clean_prompt is not None:
            raw_inputs = self._processor(images=rgb_image, text=clean_prompt, return_tensors="pt")
        else:
            raw_inputs = self._processor(images=rgb_image, return_tensors="pt")

        device = self._device or "cpu"
        inputs = _move_inputs_to_device(raw_inputs, device, self._dtype)

        with self._inference_context():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=tokens,
                num_beams=beams,
            )

        if output_ids is None or len(output_ids) == 0:
            raise RuntimeError("Model returned no output tokens.")

        text = str(self._processor.decode(output_ids[0], skip_special_tokens=True)).strip()
        if not text:
            raise RuntimeError("Model generated an empty caption.")

        return CaptionResult(
            caption=text,
            source=source,
            prompt=clean_prompt,
            model_id=self.config.model_id,
            device=device,
        )

    def caption_batch(
        self,
        images: Sequence[Image.Image | str | Path],
        *,
        prompt: str | None = None,
        max_new_tokens: int | None = None,
        num_beams: int | None = None,
    ) -> list[CaptionResult]:
        """Generate captions for a sequence of images in a single batched forward pass."""
        if not images:
            return []

        tokens = self.config.max_new_tokens if max_new_tokens is None else max_new_tokens
        beams = self.config.num_beams if num_beams is None else num_beams
        _validate_generation_params(tokens, beams)

        loaded = [load_image(img) for img in images]
        rgb_images = [item[0] for item in loaded]
        sources = [item[1] for item in loaded]

        self.load()

        clean_prompt = prompt.strip() if prompt and prompt.strip() else None
        if clean_prompt is not None:
            raw_inputs = self._processor(
                images=rgb_images,
                text=[clean_prompt] * len(rgb_images),
                return_tensors="pt",
                padding=True,
            )
        else:
            raw_inputs = self._processor(images=rgb_images, return_tensors="pt")

        device = self._device or "cpu"
        inputs = _move_inputs_to_device(raw_inputs, device, self._dtype)

        with self._inference_context():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=tokens,
                num_beams=beams,
            )

        if output_ids is None or len(output_ids) == 0:
            raise RuntimeError("Model returned no output tokens.")

        if hasattr(self._processor, "batch_decode"):
            decoded = self._processor.batch_decode(output_ids, skip_special_tokens=True)
        else:
            decoded = [self._processor.decode(seq, skip_special_tokens=True) for seq in output_ids]

        results: list[CaptionResult] = []
        for source, raw_text in zip(sources, decoded, strict=True):
            text = str(raw_text).strip()
            if not text:
                raise RuntimeError(f"Model generated an empty caption for {source or 'image'}.")
            results.append(
                CaptionResult(
                    caption=text,
                    source=source,
                    prompt=clean_prompt,
                    model_id=self.config.model_id,
                    device=device,
                )
            )
        return results
