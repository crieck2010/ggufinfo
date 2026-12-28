"""Programmatic synthetic GGUF v2 and v3 binary builders for tests and demos."""

from __future__ import annotations

import struct
from typing import Any, List, Tuple

from ggufinfo.parser import (
    GGUF_MAGIC,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_BOOL,
    GGUF_TYPE_FLOAT32,
    GGUF_TYPE_FLOAT64,
    GGUF_TYPE_INT8,
    GGUF_TYPE_INT16,
    GGUF_TYPE_INT32,
    GGUF_TYPE_INT64,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT8,
    GGUF_TYPE_UINT16,
    GGUF_TYPE_UINT32,
    GGUF_TYPE_UINT64,
)


def _pack_string(s: str) -> bytes:
    encoded = s.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _pack_value(value_type: int, value: Any) -> bytes:
    if value_type == GGUF_TYPE_UINT8:
        return struct.pack("<B", value)
    if value_type == GGUF_TYPE_INT8:
        return struct.pack("<b", value)
    if value_type == GGUF_TYPE_UINT16:
        return struct.pack("<H", value)
    if value_type == GGUF_TYPE_INT16:
        return struct.pack("<h", value)
    if value_type == GGUF_TYPE_UINT32:
        return struct.pack("<I", value)
    if value_type == GGUF_TYPE_INT32:
        return struct.pack("<i", value)
    if value_type == GGUF_TYPE_FLOAT32:
        return struct.pack("<f", value)
    if value_type == GGUF_TYPE_BOOL:
        return struct.pack("<B", 1 if value else 0)
    if value_type == GGUF_TYPE_STRING:
        return _pack_string(value)
    if value_type == GGUF_TYPE_UINT64:
        return struct.pack("<Q", value)
    if value_type == GGUF_TYPE_INT64:
        return struct.pack("<q", value)
    if value_type == GGUF_TYPE_FLOAT64:
        return struct.pack("<d", value)
    if value_type == GGUF_TYPE_ARRAY:
        elem_type, items = value
        out = struct.pack("<IQ", elem_type, len(items))
        for item in items:
            out += _pack_value(elem_type, item)
        return out
    raise ValueError(f"Unsupported type {value_type}")


def build_synthetic_gguf(
    *,
    version: int = 3,
    kv_entries: List[Tuple[str, int, Any]] | None = None,
    tensors: List[Tuple[str, Tuple[int, ...], int, int]] | None = None,
    padding_bytes: int = 0,
) -> bytes:
    """Build a valid binary GGUF v2 or v3 header with optional payload padding."""
    if kv_entries is None:
        kv_entries = [
            ("general.architecture", GGUF_TYPE_STRING, "llama"),
            ("general.name", GGUF_TYPE_STRING, "Synthetic-Llama-8B-Test"),
            ("general.size_label", GGUF_TYPE_STRING, "8B"),
            ("general.file_type", GGUF_TYPE_UINT32, 15),  # Q4_K_M
            ("general.license", GGUF_TYPE_STRING, "apache-2.0"),
            ("llama.context_length", GGUF_TYPE_UINT32, 131072),
            ("llama.embedding_length", GGUF_TYPE_UINT32, 4096),
            ("llama.block_count", GGUF_TYPE_UINT32, 32),
            ("llama.feed_forward_length", GGUF_TYPE_UINT32, 14336),
            ("llama.attention.head_count", GGUF_TYPE_UINT32, 32),
            ("llama.attention.head_count_kv", GGUF_TYPE_UINT32, 8),
            ("llama.rope.freq_base", GGUF_TYPE_FLOAT32, 500000.0),
        ]
    if tensors is None:
        tensors = [
            ("token_embd.weight", (4096, 128256), 12, 0),  # Q4_K
            ("blk.0.attn_q.weight", (4096, 4096), 12, 1024),  # Q4_K
            ("blk.0.attn_v.weight", (4096, 1024), 14, 2048),  # Q6_K
            ("blk.0.attn_norm.weight", (4096,), 0, 3072),  # F32
        ]

    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", version, len(tensors), len(kv_entries))

    for key, vtype, value in kv_entries:
        header += _pack_string(key)
        header += struct.pack("<I", vtype)
        header += _pack_value(vtype, value)

    for name, dims, ggml_type, offset in tensors:
        header += _pack_string(name)
        header += struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", ggml_type, offset)

    if padding_bytes > 0:
        header += b"\x00" * padding_bytes
    return bytes(header)


def build_all_types_gguf() -> bytes:
    """Build a GGUF v3 fixture exercising every metadata value type including nested arrays."""
    entries: List[Tuple[str, int, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, "qwen2"),
        ("general.name", GGUF_TYPE_STRING, "All-Types-Fixture"),
        ("test.u8", GGUF_TYPE_UINT8, 255),
        ("test.i8", GGUF_TYPE_INT8, -42),
        ("test.u16", GGUF_TYPE_UINT16, 65000),
        ("test.i16", GGUF_TYPE_INT16, -12345),
        ("test.u32", GGUF_TYPE_UINT32, 4_000_000_000),
        ("test.i32", GGUF_TYPE_INT32, -2_000_000_000),
        ("test.u64", GGUF_TYPE_UINT64, 18_000_000_000_000),
        ("test.i64", GGUF_TYPE_INT64, -9_000_000_000_000),
        ("test.f32", GGUF_TYPE_FLOAT32, 3.5),
        ("test.f64", GGUF_TYPE_FLOAT64, 2.718281828),
        ("test.bool_true", GGUF_TYPE_BOOL, True),
        ("test.bool_false", GGUF_TYPE_BOOL, False),
        ("test.str_array", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, ["alpha", "beta", "gamma"])),
        (
            "test.nested_array",
            GGUF_TYPE_ARRAY,
            (
                GGUF_TYPE_ARRAY,
                [
                    (GGUF_TYPE_INT32, [1, 2, 3]),
                    (GGUF_TYPE_INT32, [4, 5]),
                ],
            ),
        ),
        ("qwen2.block_count", GGUF_TYPE_UINT32, 28),
        ("qwen2.embedding_length", GGUF_TYPE_UINT32, 3584),
        ("qwen2.attention.head_count", GGUF_TYPE_UINT32, 28),
        ("qwen2.attention.head_count_kv", GGUF_TYPE_UINT32, 4),
    ]
    return build_synthetic_gguf(version=3, kv_entries=entries, tensors=[])
