"""VRAM and KV cache memory estimation for GGUF models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

DEFAULT_CONTEXT_LENGTHS: Tuple[int, ...] = (
    2048,
    4096,
    8192,
    16384,
    32768,
    65536,
    131072,
)

# Effective bytes per KV element:
# fp16 / bf16: 2 bytes/elem
# q8_0: 34 bytes per 32-elem block = 1.0625 bytes/elem
# q4_0: 18 bytes per 32-elem block = 0.5625 bytes/elem
KV_BYTES_PER_ELEMENT: Dict[str, float] = {
    "fp16": 2.0,
    "bf16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q4_0": 18.0 / 32.0,
}

# Common GPU VRAM / Unified Memory reference tiers (GB, label)
GPU_TIERS: Tuple[Tuple[float, str], ...] = (
    (8.0, "RTX 4060 / 3060 Ti"),
    (12.0, "RTX 4070 / 3060 12G"),
    (16.0, "RTX 4060 Ti 16G / 4080"),
    (24.0, "RTX 4090 / 3090"),
    (32.0, "RTX 5090 / M-series 32G"),
    (48.0, "RTX A6000 / L40S"),
    (64.0, "Apple Silicon 64G Unified"),
    (128.0, "Apple Silicon 128G Unified"),
)

GIB = 1024 ** 3
BASE_OVERHEAD_BYTES = int(0.5 * GIB)  # 0.5 GiB baseline CUDA/Metal/context overhead
COMPUTE_BUFFER_FRACTION = 0.08  # 8% of model weights for compute/activation buffers


@dataclass
class ContextEstimate:
    """Memory breakdown for a single context length."""

    ctx: int
    weights_gib: float
    kv_cache_gib: float
    overhead_gib: float
    total_gib: float
    gpu_check_fits: Optional[bool] = None
    gpu_check_headroom_gib: Optional[float] = None


@dataclass
class GPUFitTier:
    """Maximum context length from the evaluated grid that fits on a GPU tier."""

    vram_gb: float
    label: str
    fits_model: bool
    max_ctx: Optional[int]
    headroom_at_min_ctx_gib: float


@dataclass
class VRAMPlan:
    """Complete VRAM planning report for a GGUF model."""

    kv_type: str
    weights_bytes: int
    weights_source: str
    overhead_bytes: int
    kv_bytes_per_token: Optional[float]
    kv_assumed: bool
    estimates: List[ContextEstimate]
    gpu_tiers: List[GPUFitTier]
    gpu_vram_check_gb: Optional[float] = None


def estimate_weights_bytes(
    *,
    file_size_bytes: Optional[int],
    tensor_bytes: Optional[int],
    header_bytes_read: int,
) -> Tuple[int, str]:
    """Return estimated model weight payload bytes and source label."""
    if tensor_bytes is not None and tensor_bytes > 0:
        return tensor_bytes, "tensor_table"
    if file_size_bytes is not None and file_size_bytes > 0:
        payload = max(0, file_size_bytes - header_bytes_read)
        return payload, "file_size_minus_header"
    return 0, "unavailable"


def estimate_overhead_bytes(weights_bytes: int) -> int:
    """Estimate compute/activation and runtime context overhead bytes."""
    if weights_bytes <= 0:
        return BASE_OVERHEAD_BYTES
    return max(BASE_OVERHEAD_BYTES, int(weights_bytes * COMPUTE_BUFFER_FRACTION))


def estimate_kv_bytes_per_token(
    *,
    block_count: Optional[int],
    embedding_length: Optional[int],
    head_count: Optional[int],
    head_count_kv: Optional[int],
    key_length: Optional[int],
    value_length: Optional[int],
    kv_type: str,
) -> Tuple[Optional[float], bool]:
    """Return KV cache bytes per token across all layers, and whether assumed."""
    if kv_type not in KV_BYTES_PER_ELEMENT:
        raise ValueError(
            f"Unsupported kv_type '{kv_type}'. Choose from: {', '.join(KV_BYTES_PER_ELEMENT)}"
        )
    if not block_count or block_count <= 0:
        return None, False

    assumed = False
    n_kv = head_count_kv if (head_count_kv and head_count_kv > 0) else head_count
    if not n_kv or n_kv <= 0:
        return None, False

    if key_length and key_length > 0:
        dim_k = key_length
    elif embedding_length and head_count and head_count > 0:
        dim_k = embedding_length // head_count
    else:
        dim_k = 128
        assumed = True

    if value_length and value_length > 0:
        dim_v = value_length
    else:
        dim_v = dim_k

    bytes_per_elem = KV_BYTES_PER_ELEMENT[kv_type]
    per_token = float(block_count) * float(n_kv) * float(dim_k + dim_v) * bytes_per_elem
    return per_token, assumed


def build_vram_plan(
    *,
    file_size_bytes: Optional[int],
    tensor_bytes: Optional[int],
    header_bytes_read: int,
    block_count: Optional[int],
    embedding_length: Optional[int],
    head_count: Optional[int],
    head_count_kv: Optional[int],
    key_length: Optional[int],
    value_length: Optional[int],
    context_lengths: Optional[List[int]] = None,
    kv_type: str = "fp16",
    gpu_vram_gb: Optional[float] = None,
) -> VRAMPlan:
    """Compute VRAM estimates across context lengths and GPU tiers."""
    kv_type_norm = kv_type.lower()
    weights_bytes, weights_source = estimate_weights_bytes(
        file_size_bytes=file_size_bytes,
        tensor_bytes=tensor_bytes,
        header_bytes_read=header_bytes_read,
    )
    overhead_bytes = estimate_overhead_bytes(weights_bytes)
    kv_per_tok, kv_assumed = estimate_kv_bytes_per_token(
        block_count=block_count,
        embedding_length=embedding_length,
        head_count=head_count,
        head_count_kv=head_count_kv,
        key_length=key_length,
        value_length=value_length,
        kv_type=kv_type_norm,
    )

    ctxs = sorted(set(context_lengths if context_lengths else DEFAULT_CONTEXT_LENGTHS))
    weights_gib = weights_bytes / GIB
    overhead_gib = overhead_bytes / GIB

    estimates: List[ContextEstimate] = []
    for ctx in ctxs:
        kv_bytes = (kv_per_tok * ctx) if kv_per_tok is not None else 0.0
        kv_gib = kv_bytes / GIB
        total_gib = weights_gib + kv_gib + overhead_gib
        fits: Optional[bool] = None
        headroom: Optional[float] = None
        if gpu_vram_gb is not None:
            headroom = gpu_vram_gb - total_gib
            fits = headroom >= 0.0
        estimates.append(
            ContextEstimate(
                ctx=ctx,
                weights_gib=round(weights_gib, 3),
                kv_cache_gib=round(kv_gib, 3),
                overhead_gib=round(overhead_gib, 3),
                total_gib=round(total_gib, 3),
                gpu_check_fits=fits,
                gpu_check_headroom_gib=round(headroom, 3) if headroom is not None else None,
            )
        )

    tiers: List[GPUFitTier] = []
    for vram_gb, label in GPU_TIERS:
        fitting_ctxs = [e.ctx for e in estimates if e.total_gib <= vram_gb]
        headroom_min = (vram_gb - estimates[0].total_gib) if estimates else vram_gb
        tiers.append(
            GPUFitTier(
                vram_gb=vram_gb,
                label=label,
                fits_model=bool(fitting_ctxs),
                max_ctx=max(fitting_ctxs) if fitting_ctxs else None,
                headroom_at_min_ctx_gib=round(headroom_min, 2),
            )
        )

    return VRAMPlan(
        kv_type=kv_type_norm,
        weights_bytes=weights_bytes,
        weights_source=weights_source,
        overhead_bytes=overhead_bytes,
        kv_bytes_per_token=kv_per_tok,
        kv_assumed=kv_assumed,
        estimates=estimates,
        gpu_tiers=tiers,
        gpu_vram_check_gb=gpu_vram_gb,
    )
