# ggufinfo

Inspect local and remote GGUF model headers in milliseconds without downloading gigabytes, and get exact VRAM fit estimates before you pull.

![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)
![Zero Dependencies](https://img.shields.io/badge/dependencies-0%20(stdlib%20only)-brightgreen)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![GGUF v2/v3](https://img.shields.io/badge/GGUF-v2%20%7C%20v3-orange)

`ggufinfo` is a zero-dependency Python CLI built solely on the standard library. Point it at a local `.gguf` file, an HTTP(S) URL, or an `hf://` shorthand to read only the GGUF header bytes via HTTP Range requests, decode architecture metadata, and plan VRAM across context lengths and KV cache quantizations.

## 5-Second Start

Run instantly with `uvx` or install with `pipx`:

```bash
uvx ggufinfo hf://owner/repo/model-Q4_K_M.gguf
```

```bash
pipx install ggufinfo
ggufinfo ./models/my-model-Q4_K_M.gguf --ctx 4k,8k,32k --gpu-vram 24
```

Or install from source:

```bash
git clone https://github.com/crieck2010/ggufinfo.git
cd ggufinfo
pip install -e .
```

## Sample Output (Synthetic Test Fixture)

The output below is produced verbatim by running `python3 examples/demo.py` against the repository's small synthetic GGUF v3 test fixture (not a downloaded multi-GB model):

```text
ggufinfo - Synthetic-Llama-8B-Test
========================================
  File               synthetic-llama-8b-Q4_K_M.gguf
  Source             Local file
  Size               4.7 KiB
  GGUF Version       v3
  Architecture       llama
  Quantization       Q4_K_M (filename)
  Parameters         546.31M
  Layers             32
  Embedding          4096
  Heads (Q / KV)     32 / 8
  Trained Context    131,072
  Tensors / KVs      4 / 12
  License            apache-2.0

VRAM Estimate (KV Cache: FP16, weights source: tensor_table)
   Context    Weights   KV Cache   Overhead      Total       Check (24 GB)
  ------------------------------------------------------------------------
        4k    0.29 Gi    0.50 Gi    0.50 Gi    1.29 Gi  FITS (+22.71 GiB)
        8k    0.29 Gi    1.00 Gi    0.50 Gi    1.79 Gi  FITS (+22.21 GiB)
       16k    0.29 Gi    2.00 Gi    0.50 Gi    2.79 Gi  FITS (+21.21 GiB)
       32k    0.29 Gi    4.00 Gi    0.50 Gi    4.79 Gi  FITS (+19.21 GiB)

Fits On GPU Tiers (from evaluated contexts)
      8 GB  RTX 4060 / 3060 Ti          FITS  up to 32k ctx
     12 GB  RTX 4070 / 3060 12G         FITS  up to 32k ctx
     16 GB  RTX 4060 Ti 16G / 4080      FITS  up to 32k ctx
     24 GB  RTX 4090 / 3090             FITS  up to 32k ctx
     32 GB  RTX 5090 / M-series 32G     FITS  up to 32k ctx
     48 GB  RTX A6000 / L40S            FITS  up to 32k ctx
     64 GB  Apple Silicon 64G Unified   FITS  up to 32k ctx
    128 GB  Apple Silicon 128G Unified  FITS  up to 32k ctx
```

## Remote Inspection (HTTP Range Requests)

Pass any HTTP(S) GGUF URL or Hugging Face shorthand:

```bash
# Shorthand (expands to https://huggingface.co/.../resolve/main/...)
ggufinfo hf://owner/repo/model-Q4_K_M.gguf

# Hugging Face /blob/ URLs are automatically normalized to /resolve/
ggufinfo https://huggingface.co/owner/repo/blob/main/model-Q4_K_M.gguf

# Metadata-only ultra-fast check (skips tensor table)
ggufinfo hf://owner/repo/model-Q4_K_M.gguf --no-tensors
```

If a remote server responds with `200 OK` instead of `206 Partial Content`, `ggufinfo` closes the connection immediately and exits with code `1` rather than downloading a multi-GB model. For gated Hugging Face repositories, set `HF_TOKEN` in your environment; the token is forwarded only to `huggingface.co` hosts.

## Compare Quantizations Side by Side

```bash
ggufinfo compare model-Q4_K_M.gguf model-Q6_K.gguf model-Q8_0.gguf --ctx 8k
```

You can also pass multiple paths or URLs without the `compare` prefix.

## Agent & Script Friendly Output (`--json` & `--md`)

```bash
# Stable JSON output (documented in docs/SCHEMA.md)
ggufinfo ./model.gguf --json --ctx 8192,32768 --kv-type q8_0

# Copy-paste Markdown table for GitHub issues, Discord, or Reddit
ggufinfo ./model.gguf --md --ctx 4k,8k,32k --gpu-vram 24
```

See [examples/sample_output.json](examples/sample_output.json) for a full JSON example generated from the synthetic test fixture and [docs/SCHEMA.md](docs/SCHEMA.md) for the exact contract.

## VRAM Math Transparency

`ggufinfo` avoids black-box VRAM guesses. Every estimate is computed directly from three explicit terms:

1. **Weights**: Exact sum of tensor payload bytes computed from the GGML block table (when `--no-tensors` is not set and all tensor types are recognized), otherwise `file_size - header_bytes_read`.
2. **KV Cache**:
   `kv_bytes_per_token = block_count * n_kv_heads * (head_dim_k + head_dim_v) * bytes_per_element`
   - `fp16` / `bf16`: `2.0` bytes/element
   - `q8_0`: `34 / 32 = 1.0625` bytes/element
   - `q4_0`: `18 / 32 = 0.5625` bytes/element
   - If `key_length` is omitted, `embedding_length // head_count` is used (or `128` with an explicit note).
3. **Compute & Runtime Overhead**: `max(0.5 GiB, 0.08 * weights_bytes)` as a practical baseline for CUDA/Metal context and activation buffers.

Real runtime usage varies by backend (CUDA, Metal, Vulkan), flash attention settings, batch size (`-b`/`-ub`), and OS display memory.

## Why `ggufinfo` vs Downloading / `gguf-py`?

| Capability | Downloading + Loading | `gguf-py` | `ggufinfo` |
| :--- | :--- | :--- | :--- |
| Runtime dependencies | Framework stack | `numpy`, `pyyaml`, etc. | Zero (Python 3.9+ stdlib) |
| Remote HF header-only inspection | No (downloads full file) | No (local file path) | Yes (HTTP Range / `206` verified) |
| Built-in VRAM & KV cache table | No | No | Yes (`fp16`/`q8_0`/`q4_0`) |
| `--json` schema & `--md` output | No | Script it yourself | Built in |
| Side-by-side quant comparison | Manual | Script it yourself | Built in (`compare`) |

## Exit Codes
- `0`: Success
- `1`: File, network, HTTP Range unsupported, or invalid/truncated GGUF error
- `2`: CLI usage error

## Roadmap
- Optional exact analytical `max_ctx` solver for `--gpu-vram`
- Additional MoE active-vs-total parameter reporting details
- Support for newer GGUF metadata conventions as llama.cpp adds architectures

## Contributing
Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) and run `pytest -v` before opening a pull request.

## License
MIT License. Copyright (c) 2026 Charles Rieck. See [LICENSE](LICENSE).
