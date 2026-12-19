# Image Captioning with BLIP

[![CI](https://github.com/arman1o1/image-captioning-blip/actions/workflows/ci.yml/badge.svg)](https://github.com/arman1o1/image-captioning-blip/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-yellow?style=flat-square&logo=huggingface&logoColor=black)
![Gradio](https://img.shields.io/badge/Gradio-UI-orange?style=flat-square&logo=gradio&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

A lightweight, local image captioning package, CLI, and Gradio web app powered by **Salesforce BLIP** (`Salesforce/blip-image-captioning-base`). Supports both unconditional captioning and conditional prompt-guided captioning, single-image and batched directory workflows, and automatic CPU/CUDA/MPS device selection.

## Demo

![App Demo Interface](demo.png)

## Features

- **Unified CLI + Gradio UI:** Run batch captioning from the terminal (`blip-caption caption ...`) or launch the interactive browser interface (`blip-caption serve` or `python app.py`).
- **Unconditional & Prompt-Guided Captioning:** Optionally guide generation with a prefix such as `"a photography of"`.
- **Lazy, Thread-Safe Model Loading:** Importing the package or inspecting CLI help never downloads weights until inference actually runs.
- **Hardware-Aware Execution:** Automatically detects `cuda` (with `float16`), `mps`, or `cpu` (`float32`), and normalizes RGBA/grayscale inputs to RGB.
- **Offline Capable:** Runs entirely locally with no API keys after the first Hugging Face weight download.

## Installation

```bash
git clone https://github.com/arman1o1/image-captioning-blip.git
cd image-captioning-blip

python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -e .
```

To include development and test tools (`pytest`, `ruff`):

```bash
pip install -e ".[dev]"
```

You can also install runtime dependencies directly with `pip install -r requirements.txt`.

## Usage

### 1. Gradio Web Interface

Launch via the CLI:

```bash
blip-caption serve --host 127.0.0.1 --port 7860
```

Or via the backward-compatible root script:

```bash
python app.py
```

Open `http://127.0.0.1:7860` in your browser, upload an image (or click one of the bundled examples in `examples/`), and optionally adjust the prompt prefix, `Max New Tokens`, or `Beam Search Width`.

### 2. Command-Line Batch Captioning

Caption a single image:

```bash
blip-caption caption examples/cat.jpg
```

Caption an entire directory with a conditional prompt and JSON output:

```bash
blip-caption caption examples/ --prompt "a photography of" --max-new-tokens 40 --num-beams 4 --json
```

### 3. Python API

```python
from image_captioning_blip import BlipCaptioner, CaptionConfig

captioner = BlipCaptioner(CaptionConfig(device="auto", max_new_tokens=50, num_beams=3))
result = captioner.caption("examples/dog.jpg", prompt="a photo of")
print(result.caption)
```

## Project Structure

```text
image-captioning-blip/
├── .github/workflows/ci.yml
├── app.py                             # Backward-compatible Gradio launch script
├── demo.png                           # UI screenshot
├── examples/                          # Bundled sample images
│   ├── cat.jpg
│   ├── dog.jpg
│   └── galaxy_space_universe_all.jpg
├── pyproject.toml
├── requirements.txt
├── src/image_captioning_blip/
│   ├── __init__.py
│   ├── cli.py                         # `blip-caption` CLI (`caption` and `serve`)
│   ├── config.py                      # Typed config and device/dtype resolution
│   ├── engine.py                      # Lazy-loading BLIP inference engine
│   └── ui.py                          # Gradio Interface factory
└── tests/                             # Offline mocked pytest suite
```

## Development & Testing

The test suite mocks `torch`, `transformers`, and `gradio` so linting and unit tests run offline in seconds without downloading model weights:

```bash
ruff check src tests app.py
ruff format --check src tests app.py
pytest -v
```

## License

- **Repository code:** Licensed under the [MIT License](LICENSE).
- **Pretrained model weights:** [`Salesforce/blip-image-captioning-base`](https://huggingface.co/Salesforce/blip-image-captioning-base) is subject to its upstream model license (BSD-3-Clause / Hugging Face model card terms).
