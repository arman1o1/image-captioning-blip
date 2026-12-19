"""Command-line interface for BLIP image captioning and Gradio serving."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .config import DEFAULT_MODEL_ID, SUPPORTED_IMAGE_EXTENSIONS, CaptionConfig
from .engine import BlipCaptioner
from .ui import build_demo


def collect_image_paths(paths: Sequence[str | Path], *, recursive: bool = False) -> list[Path]:
    """Expand files and directories into a deterministic sorted list of image paths."""
    collected: list[Path] = []
    seen: set[Path] = set()

    for raw_path in paths:
        path = Path(raw_path)
        if not path.exists():
            raise FileNotFoundError(f"Path not found: {path}")

        if path.is_file():
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                collected.append(path)
        elif path.is_dir():
            iterator = path.rglob("*") if recursive else path.iterdir()
            dir_images = sorted(
                candidate
                for candidate in iterator
                if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            )
            for candidate in dir_images:
                resolved = candidate.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    collected.append(candidate)

    return collected


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="blip-caption",
        description="Generate local image captions with Salesforce BLIP or launch the Gradio UI.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable informational logging.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    caption_parser = subparsers.add_parser(
        "caption",
        help="Caption one or more image files or directories.",
    )
    caption_parser.add_argument(
        "paths",
        nargs="+",
        help="Image file path(s) or directory path(s) to caption.",
    )
    caption_parser.add_argument(
        "--prompt",
        default=None,
        help="Optional prompt prefix for conditional captioning (e.g. 'a photography of').",
    )
    caption_parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_ID,
        help=f"Hugging Face BLIP model ID (default: {DEFAULT_MODEL_ID}).",
    )
    caption_parser.add_argument(
        "--device",
        default="auto",
        help="Compute device: auto, cpu, cuda, or mps (default: auto).",
    )
    caption_parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=50,
        help="Maximum tokens to generate per caption (default: 50).",
    )
    caption_parser.add_argument(
        "--num-beams",
        type=int,
        default=3,
        help="Beam search width (default: 3).",
    )
    caption_parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Recursively scan directories for supported image files.",
    )
    caption_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit results as JSON.",
    )

    serve_parser = subparsers.add_parser(
        "serve",
        help="Launch the interactive Gradio web interface.",
    )
    serve_parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_ID,
        help=f"Hugging Face BLIP model ID (default: {DEFAULT_MODEL_ID}).",
    )
    serve_parser.add_argument(
        "--device",
        default="auto",
        help="Compute device: auto, cpu, cuda, or mps (default: auto).",
    )
    serve_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Server bind address (default: 127.0.0.1).",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Server port (default: 7860).",
    )
    serve_parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio share link.",
    )

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    captioner: BlipCaptioner | None = None,
) -> int:
    """Run the blip-caption CLI and return an exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    try:
        if args.command == "caption":
            image_paths = collect_image_paths(args.paths, recursive=args.recursive)
            if not image_paths:
                print("No supported image files found.", file=sys.stderr)
                return 1

            active_captioner = captioner or BlipCaptioner(
                CaptionConfig(
                    model_id=args.model,
                    device=args.device,
                    max_new_tokens=args.max_new_tokens,
                    num_beams=args.num_beams,
                )
            )
            results = active_captioner.caption_batch(
                image_paths,
                prompt=args.prompt,
                max_new_tokens=args.max_new_tokens,
                num_beams=args.num_beams,
            )

            if args.as_json:
                print(json.dumps([item.to_dict() for item in results], indent=2))
            else:
                for item in results:
                    label = item.source or "<image>"
                    print(f"{label}: {item.caption}")
            return 0

        if args.command == "serve":
            active_captioner = captioner or BlipCaptioner(
                CaptionConfig(model_id=args.model, device=args.device)
            )
            demo = build_demo(active_captioner)
            demo.launch(
                server_name=args.host,
                server_port=args.port,
                share=args.share,
            )
            return 0
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
