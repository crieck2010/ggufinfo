# Contributing to ggufinfo

Thank you for your interest in contributing to `ggufinfo`.

## Core Principles
1. **Zero runtime dependencies**: Everything in `src/ggufinfo/` must use only the Python 3.9+ standard library.
2. **Safe remote reads**: Never silently download a full model file when an HTTP server omits `206 Partial Content` support.
3. **Transparent estimates**: Document all VRAM and KV cache formulas clearly. Do not introduce opaque magic numbers.
4. **Clean tests**: Keep tests fast and offline using synthetic binary GGUF fixtures and local HTTP servers.

## Local Development Setup
```bash
git clone https://github.com/crieck2010/ggufinfo.git
cd ggufinfo
python3 -m pip install -e ".[dev]"
pytest -v
ruff check src tests examples
```

## Submitting a Pull Request
1. Open an issue first for major features or JSON schema changes.
2. Add or update pytest coverage for your change.
3. Update `docs/SCHEMA.md` if you modify `--json` output fields.
4. Keep pull requests focused and include sample CLI output when formatting changes.
