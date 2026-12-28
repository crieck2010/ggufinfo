"""Command-line interface for ggufinfo."""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional, Tuple

from . import __version__
from .formatters import (
    render_json,
    render_markdown_compare,
    render_markdown_single,
    render_text_compare,
    render_text_single,
)
from .parser import GGUFError, GGUFModelInfo, inspect_gguf
from .vram import KV_BYTES_PER_ELEMENT, VRAMPlan, build_vram_plan


def _parse_ctx_list(raw: str) -> List[int]:
    values: List[int] = []
    for part in raw.split(","):
        token = part.strip().lower()
        if not token:
            continue
        multiplier = 1
        if token.endswith("k"):
            multiplier = 1024
            token = token[:-1]
        try:
            num = int(token) * multiplier
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"Invalid context length '{part.strip()}'. Use integers like 4096,8192 or 4k,32k."
            ) from exc
        if num <= 0:
            raise argparse.ArgumentTypeError(
                f"Context length must be positive, got {num}."
            )
        values.append(num)
    if not values:
        raise argparse.ArgumentTypeError("Provide at least one context length.")
    return values


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ggufinfo",
        description=(
            "Zero-dependency GGUF v2/v3 inspector and VRAM planner for local files "
            "and remote Hugging Face / HTTP URLs (via HTTP Range requests)."
        ),
    )
    parser.add_argument(
        "targets",
        nargs="+",
        metavar="PATH_OR_URL",
        help=(
            "One or more local GGUF paths, HTTP(S) URLs, or hf://owner/repo/file.gguf. "
            "Prefix with 'compare' optionally (e.g. `ggufinfo compare a.gguf b.gguf`)."
        ),
    )
    parser.add_argument(
        "--ctx",
        type=_parse_ctx_list,
        default=None,
        help="Comma-separated context lengths (e.g. 4096,8192,32768 or 4k,32k).",
    )
    parser.add_argument(
        "--kv-type",
        choices=sorted(KV_BYTES_PER_ELEMENT.keys()),
        default="fp16",
        help="KV cache quantization mode for VRAM estimate (default: fp16).",
    )
    parser.add_argument(
        "--gpu-vram",
        type=float,
        default=None,
        help="Check pass/fail fit against this GPU VRAM size in GB (e.g. 24).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output stable schema-documented JSON (ideal for scripts and agents).",
    )
    parser.add_argument(
        "--md",
        "--markdown",
        dest="markdown",
        action="store_true",
        help="Output copy-paste Markdown tables.",
    )
    parser.add_argument(
        "--no-tensors",
        action="store_true",
        help="Skip tensor table parsing for ultra-fast metadata-only inspection.",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color output.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=20.0,
        help="HTTP request timeout in seconds for remote URLs (default: 20).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Include full metadata keys and tensor type breakdown.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    targets: List[str] = list(args.targets)
    if targets and targets[0] == "compare" and len(targets) >= 2:
        targets = targets[1:]
    elif targets and targets[0] == "compare":
        parser.error("`ggufinfo compare` requires at least one GGUF path or URL.")

    if args.json and args.markdown:
        parser.error("Specify only one of --json or --md/--markdown.")

    if args.gpu_vram is not None and args.gpu_vram <= 0:
        parser.error("--gpu-vram must be a positive number of GB.")

    results: List[Tuple[GGUFModelInfo, VRAMPlan]] = []
    for target in targets:
        try:
            info = inspect_gguf(
                target,
                parse_tensors=not args.no_tensors,
                timeout=args.timeout,
            )
            plan = build_vram_plan(
                file_size_bytes=info.file_size_bytes,
                tensor_bytes=info.tensor_bytes,
                header_bytes_read=info.header_bytes_read,
                block_count=info.block_count,
                embedding_length=info.embedding_length,
                head_count=info.head_count,
                head_count_kv=info.head_count_kv,
                key_length=info.key_length,
                value_length=info.value_length,
                context_lengths=args.ctx,
                kv_type=args.kv_type,
                gpu_vram_gb=args.gpu_vram,
            )
            results.append((info, plan))
        except (GGUFError, FileNotFoundError, OSError, ValueError) as exc:
            print(f"ggufinfo: error: {exc}", file=sys.stderr)
            return 1

    use_color = (
        sys.stdout.isatty()
        and not args.no_color
        and "NO_COLOR" not in os.environ
        and not args.json
        and not args.markdown
    )

    if args.json:
        print(render_json(results, verbose=args.verbose))
    elif args.markdown:
        if len(results) == 1:
            print(render_markdown_single(*results[0]))
        else:
            print(render_markdown_compare(results))
    else:
        if len(results) == 1:
            print(
                render_text_single(
                    *results[0], color=use_color, verbose=args.verbose
                )
            )
        else:
            print(render_text_compare(results, color=use_color))

    return 0


if __name__ == "__main__":
    sys.exit(main())
