# JSON Output Schema (`schema_version: "1.0"`)

When invoked with `--json`:
- **Single target**: Outputs one JSON object with the schema below.
- **Multiple targets / `compare`**: Outputs `{"schema_version": "1.0", "models": [ ... ]}` where each element matches the single-target object.

## Top-Level Fields
| Field | Type | Description |
| :--- | :--- | :--- |
| `schema_version` | string | Fixed schema version (`"1.0"`). |
| `source` | string | Original path, URL, or `hf://` shorthand passed to the CLI. |
| `is_remote` | boolean | True if fetched via HTTP Range requests. |
| `filename` | string | Basename extracted from the path or normalized URL. |
| `file_size_bytes` | int or null | Total file size in bytes (from filesystem or `Content-Range`). |
| `file_size_gib` | float or null | Total file size in GiB (`1024^3` bytes). |
| `gguf_version` | int | Parsed GGUF binary version (`2` or `3`). |
| `tensor_count` | int | Tensor count declared in the GGUF header. |
| `kv_count` | int | Metadata key-value pair count declared in the GGUF header. |
| `io` | object | Header bytes read, total bytes fetched, HTTP request count, percent of file fetched. |
| `model` | object | Normalized architecture, quantization, parameter count, layer/head/context fields. |
| `tensors` | object | Parsed tensor count, total payload bytes (if all tensor types known), quant type counts. |
| `vram` | object | KV mode, weights bytes/source, overhead bytes, per-context estimates, GPU tier fit table. |
| `notes` | array[string] | Non-fatal notes (e.g., URL normalization or skipped tensor table). |
| `metadata` | object (optional) | Included only when `--verbose` is passed. |
| `truncated_arrays` | object (optional) | Map of key name to full element count for large arrays skipped for safety (only with `--verbose`). |

## `vram` Object Fields
- `kv_type`: `"fp16"`, `"bf16"`, `"q8_0"`, or `"q4_0"`.
- `weights_bytes` / `weights_gib`: Model weight payload estimate.
- `weights_source`: `"tensor_table"`, `"file_size_minus_header"`, or `"unavailable"`.
- `overhead_bytes` / `overhead_gib`: `max(0.5 GiB, 0.08 * weights_bytes)`.
- `kv_bytes_per_token`: Bytes per token across all layers (`null` if header lacks dimensions).
- `kv_assumed`: True if `head_dim` defaulted to `128`.
- `gpu_vram_check_gb`: Float from `--gpu-vram`, or `null`.
- `estimates`: Array of `{ctx, weights_gib, kv_cache_gib, overhead_gib, total_gib, gpu_check_fits, gpu_check_headroom_gib}`.
- `gpu_tiers`: Array of `{vram_gb, label, fits_model, max_ctx, headroom_at_min_ctx_gib}`.
