# Changelog

All notable changes to `ggufinfo` are documented in this file.

The format follows Keep a Changelog, and this project adheres to Semantic Versioning.

## [0.1.0] - 2026-12-28

### Added
- Pure standard-library GGUF v2 and v3 binary header parser (`src/ggufinfo/parser.py`) supporting all 13 metadata value types including nested arrays and bounded safe skipping of large arrays.
- Remote HTTP Range request reader (`RemoteRangeReader`) supporting `206 Partial Content`, HTTP redirects, `hf://owner/repo/file.gguf` shorthand expansion, Hugging Face `/blob/` to `/resolve/` URL normalization, and explicit rejection of `200 OK` full-file fallbacks.
- Optional bounded tensor table parsing with GGML block-size byte accounting and quantization detection (filename -> `general.file_type` -> dominant tensor type).
- VRAM and KV cache estimator (`src/ggufinfo/vram.py`) with `fp16`, `bf16`, `q8_0`, and `q4_0` KV modes, GPU tier fit table (8 GB to 128 GB Unified), and `--gpu-vram` pass/fail checks.
- CLI (`src/ggufinfo/cli.py`) with ANSI/plain table output, `--json` (schema v1.0), `--md`/`--markdown`, multi-model comparison (`ggufinfo compare ...`), `--ctx`, `--kv-type`, `--gpu-vram`, `--no-tensors`, `--no-color`, `--verbose`, and `--version`.
- Complete test suite (`tests/`), JSON schema documentation (`docs/SCHEMA.md`), `llms.txt`, demo script (`examples/demo.py`), and GitHub Actions CI workflow (Python 3.9-3.13 + ruff).
