"""End-to-end CLI tests covering text, JSON, Markdown, compare, and exit codes."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tests.fixtures import build_synthetic_gguf


def test_cli_default_json_md_and_flags(tmp_path: Path, capsys):
    from ggufinfo.cli import main

    f1 = tmp_path / "model-a-Q4_K_M.gguf"
    f1.write_bytes(build_synthetic_gguf(version=3, padding_bytes=1024))

    # Default text with --ctx, --kv-type, --gpu-vram, --no-color
    rc = main([str(f1), "--ctx", "4k,8k", "--kv-type", "q8_0", "--gpu-vram", "16", "--no-color"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Synthetic-Llama-8B-Test" in out
    assert "Q8_0" in out
    assert "FITS" in out

    # JSON output
    rc = main([str(f1), "--json", "--ctx", "8192"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema_version"] == "1.0"
    assert payload["model"]["architecture"] == "llama"
    assert len(payload["vram"]["estimates"]) == 1

    # Markdown output
    rc = main([str(f1), "--md", "--ctx", "4k,8k", "--gpu-vram", "24"])
    assert rc == 0
    md = capsys.readouterr().out
    assert "| Field | Value |" in md
    assert "| 24 GB Check |" in md


def test_cli_compare_multiple_models(tmp_path: Path, capsys):
    from ggufinfo.cli import main

    f1 = tmp_path / "model-a-Q4_K_M.gguf"
    f2 = tmp_path / "model-b-Q8_0.gguf"
    f1.write_bytes(build_synthetic_gguf(version=3))
    f2.write_bytes(build_synthetic_gguf(version=3))

    rc = main(["compare", str(f1), str(f2), "--ctx", "8k", "--no-color"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "ggufinfo compare (2 models)" in out

    rc = main([str(f1), str(f2), "--json", "--ctx", "8k"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["models"]) == 2


def test_cli_exit_codes(tmp_path: Path):
    # Exit code 1: missing file
    proc = subprocess.run(
        [sys.executable, "-m", "ggufinfo", str(tmp_path / "does-not-exist.gguf")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "error:" in proc.stderr

    # Exit code 2: conflicting flags
    proc2 = subprocess.run(
        [sys.executable, "-m", "ggufinfo", "--json", "--md", "x.gguf"],
        capture_output=True,
        text=True,
    )
    assert proc2.returncode == 2
