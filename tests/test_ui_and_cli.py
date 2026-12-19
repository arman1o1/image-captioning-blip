"""Tests for Gradio UI builder, CLI subcommands, and backward-compatible app.py."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from image_captioning_blip import cli
from image_captioning_blip.cli import collect_image_paths, main
from image_captioning_blip.engine import BlipCaptioner, CaptionResult
from image_captioning_blip.ui import build_demo, caption_for_ui, discover_example_paths


class StubCaptioner(BlipCaptioner):
    """Lightweight captioner stub that avoids touching torch/transformers."""

    def __init__(self, reply: str = "a test caption", fail: bool = False) -> None:
        super().__init__()
        self.reply = reply
        self.fail = fail
        self.last_kwargs: dict[str, Any] = {}

    def caption(self, image: Any, **kwargs: Any) -> CaptionResult:
        self.last_kwargs = kwargs
        if self.fail:
            raise RuntimeError("boom")
        return CaptionResult(
            caption=self.reply,
            source=str(image) if isinstance(image, Path) else None,
        )

    def caption_batch(self, images: Any, **kwargs: Any) -> list[CaptionResult]:
        self.last_kwargs = kwargs
        if self.fail:
            raise RuntimeError("boom")
        return [
            CaptionResult(
                caption=f"{self.reply} ({Path(img).name})",
                source=str(img),
                prompt=kwargs.get("prompt"),
            )
            for img in images
        ]


def test_discover_example_paths_finds_bundled_images() -> None:
    paths = discover_example_paths()
    names = [p.name for p in paths]
    assert "cat.jpg" in names
    assert "dog.jpg" in names
    assert "galaxy_space_universe_all.jpg" in names


def test_caption_for_ui_handles_none_success_and_error() -> None:
    stub = StubCaptioner(reply="a cute cat")
    assert caption_for_ui(None, captioner=stub) == "No image provided."

    img = Image.new("RGB", (16, 16))
    result = caption_for_ui(
        img,
        prompt="photo of",
        max_new_tokens=30,
        num_beams=2,
        captioner=stub,
    )
    assert result == "a cute cat"
    assert stub.last_kwargs == {"prompt": "photo of", "max_new_tokens": 30, "num_beams": 2}

    failing = StubCaptioner(fail=True)
    assert caption_for_ui(img, captioner=failing) == "Error processing image: boom"


def test_build_demo_wires_inputs_and_examples() -> None:
    captured: dict[str, Any] = {}

    def fake_interface(**kwargs: Any) -> SimpleNamespace:
        captured.update(kwargs)
        return SimpleNamespace(**kwargs)

    fake_gr = SimpleNamespace(
        Interface=fake_interface,
        Image=lambda **kw: ("Image", kw),
        Textbox=lambda **kw: ("Textbox", kw),
        Slider=lambda **kw: ("Slider", kw),
    )

    stub = StubCaptioner(reply="a fluffy dog")
    demo = build_demo(stub, gradio_module=fake_gr)
    assert demo.flagging_mode == "never"
    assert len(demo.inputs) == 4
    assert demo.examples is not None
    assert len(demo.examples) == 3
    assert all(len(row) == 4 for row in demo.examples)
    assert demo.fn(Image.new("RGB", (8, 8)), "", 50, 3) == "a fluffy dog"


def test_collect_image_paths_deduplicates_and_filters(tmp_path: Path) -> None:
    img1 = tmp_path / "one.jpg"
    img2 = tmp_path / "nested" / "two.png"
    ignored = tmp_path / "notes.txt"
    img2.parent.mkdir()
    img1.write_bytes(b"fake")
    img2.write_bytes(b"fake")
    ignored.write_text("ignore me", encoding="utf-8")

    shallow = collect_image_paths([tmp_path])
    assert shallow == [img1]

    deep = collect_image_paths([tmp_path, img1], recursive=True)
    assert deep == [img2, img1]

    with pytest.raises(FileNotFoundError):
        collect_image_paths([tmp_path / "missing.jpg"])


def test_cli_caption_text_and_json_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    img = tmp_path / "sample.png"
    Image.new("RGB", (12, 12)).save(img)

    stub = StubCaptioner(reply="a blue sky")
    exit_code = main(["caption", str(img), "--prompt", "view of"], captioner=stub)
    assert exit_code == 0
    out = capsys.readouterr().out.strip()
    assert out == f"{img}: a blue sky (sample.png)"

    exit_code_json = main(["caption", str(img), "--json"], captioner=stub)
    assert exit_code_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 1
    assert payload[0]["caption"] == "a blue sky (sample.png)"
    assert payload[0]["source"] == str(img)


def test_cli_caption_returns_nonzero_on_empty_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = main(["caption", str(tmp_path)], captioner=StubCaptioner())
    assert exit_code == 1
    assert "No supported image files found." in capsys.readouterr().err


def test_cli_serve_invokes_demo_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    launch_kwargs: dict[str, Any] = {}

    class FakeDemo:
        def launch(self, **kwargs: Any) -> None:
            launch_kwargs.update(kwargs)

    monkeypatch.setattr(cli, "build_demo", lambda _cap: FakeDemo())
    exit_code = main(
        ["serve", "--host", "0.0.0.0", "--port", "8080", "--share"],
        captioner=StubCaptioner(),
    )
    assert exit_code == 0
    assert launch_kwargs == {"server_name": "0.0.0.0", "server_port": 8080, "share": True}


def test_root_app_imports_lazily_without_loading_model() -> None:
    app_module = importlib.import_module("app")
    assert app_module._DEFAULT_CAPTIONER is None
    assert app_module.captioner(None) == "No image provided."
