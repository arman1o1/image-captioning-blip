"""Offline unit tests for BlipCaptioner and image loading."""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from image_captioning_blip.config import CaptionConfig
from image_captioning_blip.engine import BlipCaptioner, load_image


class FakeTensor:
    """Minimal tensor stub that records `.to(...)` calls."""

    def __init__(self, payload: Any) -> None:
        self.payload = payload
        self.to_calls: list[tuple[Any, Any]] = []

    def to(self, device: Any = None, dtype: Any = None) -> FakeTensor:
        self.to_calls.append((device, dtype))
        return self


class FakeProcessor:
    """Stub BLIP processor recording inputs and decoding fake token sequences."""

    def __init__(self, captions: list[str]) -> None:
        self.captions = captions
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> dict[str, FakeTensor]:
        self.calls.append(kwargs)
        return {"pixel_values": FakeTensor("pixels"), "input_ids": FakeTensor("ids")}

    def decode(self, token_ids: Any, skip_special_tokens: bool = True) -> str:
        assert skip_special_tokens is True
        return self.captions[int(token_ids[0])]

    def batch_decode(self, sequences: Any, skip_special_tokens: bool = True) -> list[str]:
        assert skip_special_tokens is True
        return [self.captions[int(seq[0])] for seq in sequences]


class FakeTokenBatch:
    """Tensor-like generate output whose truthiness fails like multi-element PyTorch tensors."""

    def __init__(self, rows: list[list[int]]) -> None:
        self._rows = rows

    def __bool__(self) -> bool:
        raise RuntimeError("Boolean value of Tensor with more than one value is ambiguous")

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx: int) -> list[int]:
        return self._rows[idx]

    def __iter__(self) -> Any:
        return iter(self._rows)


class FakeModel:
    """Stub BLIP model recording generate arguments."""

    def __init__(self, output_count: int = 1) -> None:
        self.output_count = output_count
        self.generate_calls: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> FakeTokenBatch:
        self.generate_calls.append(kwargs)
        return FakeTokenBatch([[idx, 1] for idx in range(self.output_count)])


def _fake_torch() -> SimpleNamespace:
    return SimpleNamespace(
        float16="float16",
        float32="float32",
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        inference_mode=contextlib.nullcontext,
    )


def test_load_image_converts_rgba_and_paths_to_rgb(tmp_path: Path) -> None:
    rgba = Image.new("RGBA", (16, 16), (255, 0, 0, 128))
    converted, source = load_image(rgba)
    assert converted.mode == "RGB"
    assert source is None

    img_path = tmp_path / "gray.png"
    Image.new("L", (16, 16), 120).save(img_path)
    from_path, path_source = load_image(img_path)
    assert from_path.mode == "RGB"
    assert path_source == str(img_path)


def test_load_image_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No image provided"):
        load_image(None)

    with pytest.raises(FileNotFoundError, match="Image file not found"):
        load_image(tmp_path / "does_not_exist.jpg")

    with pytest.raises(TypeError, match="Unsupported image input type"):
        load_image(12345)  # type: ignore[arg-type]


def test_captioner_is_lazy_by_default() -> None:
    captioner = BlipCaptioner()
    assert captioner.is_loaded is False
    assert captioner.device == "auto"


def test_unconditional_and_conditional_captioning() -> None:
    processor = FakeProcessor(["a golden retriever sitting on grass"])
    model = FakeModel(output_count=1)
    captioner = BlipCaptioner(
        CaptionConfig(device="cpu", max_new_tokens=32, num_beams=4),
        processor=processor,
        model=model,
        torch_module=_fake_torch(),
    )

    sample = Image.new("RGB", (32, 32), (10, 20, 30))
    res_uncond = captioner.caption(sample)
    assert res_uncond.caption == "a golden retriever sitting on grass"
    assert res_uncond.prompt is None
    assert "text" not in processor.calls[0]
    assert model.generate_calls[0]["max_new_tokens"] == 32
    assert model.generate_calls[0]["num_beams"] == 4

    res_cond = captioner.caption(sample, prompt="  a photography of  ", max_new_tokens=20)
    assert res_cond.prompt == "a photography of"
    assert processor.calls[1]["text"] == "a photography of"
    assert model.generate_calls[1]["max_new_tokens"] == 20


def test_caption_batch_handles_multiple_images_and_empty_input(tmp_path: Path) -> None:
    img_a = tmp_path / "a.png"
    img_b = tmp_path / "b.png"
    Image.new("RGB", (16, 16), (255, 0, 0)).save(img_a)
    Image.new("RGB", (16, 16), (0, 255, 0)).save(img_b)

    processor = FakeProcessor(["a red square", "a green square"])
    model = FakeModel(output_count=2)
    captioner = BlipCaptioner(
        CaptionConfig(device="cpu"),
        processor=processor,
        model=model,
        torch_module=_fake_torch(),
    )

    assert captioner.caption_batch([]) == []

    results = captioner.caption_batch([img_a, img_b], prompt="an image of")
    assert [r.caption for r in results] == ["a red square", "a green square"]
    assert [r.source for r in results] == [str(img_a), str(img_b)]
    assert processor.calls[0]["text"] == ["an image of", "an image of"]
    assert processor.calls[0]["padding"] is True


def test_caption_rejects_empty_model_output() -> None:
    processor = FakeProcessor(["   "])
    model = FakeModel(output_count=1)
    captioner = BlipCaptioner(
        CaptionConfig(device="cpu"),
        processor=processor,
        model=model,
        torch_module=_fake_torch(),
    )

    with pytest.raises(RuntimeError, match="empty caption"):
        captioner.caption(Image.new("RGB", (8, 8)))


def test_load_uses_transformers_dtype_kwarg(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class FakeBlipProcessor:
        @classmethod
        def from_pretrained(cls, model_id: str) -> SimpleNamespace:
            return SimpleNamespace(model_id=model_id)

    class FakeBlipModel:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> FakeBlipModel:
            captured["model_id"] = model_id
            captured["kwargs"] = kwargs
            return cls()

        def to(self, device: str) -> FakeBlipModel:
            captured["device"] = device
            return self

        def eval(self) -> None:
            captured["eval"] = True

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            BlipForConditionalGeneration=FakeBlipModel,
            BlipProcessor=FakeBlipProcessor,
        ),
    )

    captioner = BlipCaptioner(CaptionConfig(device="cuda:0"), torch_module=_fake_torch())
    captioner.load()
    assert captured["kwargs"] == {"dtype": "float16"}
    assert captured["device"] == "cuda:0"
    assert captured["eval"] is True


def test_move_inputs_casts_pixel_values_for_uppercase_cuda() -> None:
    processor = FakeProcessor(["a dog"])
    model = FakeModel(output_count=1)
    captioner = BlipCaptioner(
        CaptionConfig(device="CUDA:0"),
        processor=processor,
        model=model,
        torch_module=_fake_torch(),
    )
    captioner.caption(Image.new("RGB", (8, 8)))
    call = model.generate_calls[0]
    assert call["pixel_values"].to_calls == [("CUDA:0", "float16")]
    assert call["input_ids"].to_calls == [("CUDA:0", None)]
