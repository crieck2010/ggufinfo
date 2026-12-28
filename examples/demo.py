"""Create a synthetic GGUF v3 fixture in a temp dir and run ggufinfo against it."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from ggufinfo.cli import main  # noqa: E402
from tests.fixtures import build_synthetic_gguf  # noqa: E402


def run_demo() -> int:
    with tempfile.TemporaryDirectory() as tmpdir:
        fixture = Path(tmpdir) / "synthetic-llama-8b-Q4_K_M.gguf"
        fixture.write_bytes(build_synthetic_gguf(version=3, padding_bytes=4096))
        print(f"Inspecting synthetic fixture: {fixture.name}\n")
        return main([str(fixture), "--ctx", "4k,8k,16k,32k", "--gpu-vram", "24", "--no-color"])


if __name__ == "__main__":
    raise SystemExit(run_demo())
