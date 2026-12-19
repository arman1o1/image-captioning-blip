"""Tests for configuration validation and device/dtype resolution."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from image_captioning_blip.config import (
    DEFAULT_MODEL_ID,
    CaptionConfig,
    resolve_device,
    resolve_dtype,
)


def _fake_torch(*, cuda: bool = False, mps: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        float16="torch.float16",
        float32="torch.float32",
        cuda=SimpleNamespace(is_available=lambda: cuda),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
    )


def test_default_config_values() -> None:
    cfg = CaptionConfig()
    assert cfg.model_id == DEFAULT_MODEL_ID
    assert cfg.device == "auto"
    assert cfg.max_new_tokens == 50
    assert cfg.num_beams == 3


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"model_id": ""}, "model_id"),
        ({"model_id": "   "}, "model_id"),
        ({"device": ""}, "device"),
        ({"max_new_tokens": 0}, "max_new_tokens"),
        ({"num_beams": 0}, "num_beams"),
    ],
)
def test_config_validation_rejects_invalid_values(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        CaptionConfig(**kwargs)  # type: ignore[arg-type]


def test_resolve_device_priority() -> None:
    assert resolve_device("auto", _fake_torch(cuda=True, mps=True)) == "cuda"
    assert resolve_device("auto", _fake_torch(cuda=False, mps=True)) == "mps"
    assert resolve_device("auto", _fake_torch(cuda=False, mps=False)) == "cpu"
    assert resolve_device("cuda:1", _fake_torch(cuda=False, mps=False)) == "cuda:1"


def test_resolve_dtype_for_devices() -> None:
    fake_torch = _fake_torch()
    assert resolve_dtype("cuda", fake_torch) == "torch.float16"
    assert resolve_dtype("cuda:0", fake_torch) == "torch.float16"
    assert resolve_dtype("cpu", fake_torch) == "torch.float32"
    assert resolve_dtype("mps", fake_torch) == "torch.float32"
