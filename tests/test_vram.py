"""Tests for VRAM and KV cache memory estimation."""

from __future__ import annotations

import pytest

from ggufinfo.vram import GIB, build_vram_plan, estimate_kv_bytes_per_token


def test_kv_bytes_per_token_llama3_8b():
    # Llama 3 8B: 32 layers, 8 kv heads, head_dim 128
    # fp16: 32 * 8 * (128 + 128) * 2 = 131,072 bytes/token
    kv_fp16, assumed = estimate_kv_bytes_per_token(
        block_count=32,
        embedding_length=4096,
        head_count=32,
        head_count_kv=8,
        key_length=128,
        value_length=128,
        kv_type="fp16",
    )
    assert assumed is False
    assert kv_fp16 == pytest.approx(131_072.0)

    kv_q8, _ = estimate_kv_bytes_per_token(
        block_count=32,
        embedding_length=4096,
        head_count=32,
        head_count_kv=8,
        key_length=128,
        value_length=128,
        kv_type="q8_0",
    )
    kv_q4, _ = estimate_kv_bytes_per_token(
        block_count=32,
        embedding_length=4096,
        head_count=32,
        head_count_kv=8,
        key_length=128,
        value_length=128,
        kv_type="q4_0",
    )
    assert kv_q4 < kv_q8 < kv_fp16


def test_build_vram_plan_and_gpu_check():
    weights = int(4.6 * GIB)
    plan = build_vram_plan(
        file_size_bytes=weights + 4096,
        tensor_bytes=weights,
        header_bytes_read=4096,
        block_count=32,
        embedding_length=4096,
        head_count=32,
        head_count_kv=8,
        key_length=None,
        value_length=None,
        context_lengths=[4096, 8192, 32768],
        kv_type="fp16",
        gpu_vram_gb=8.0,
    )
    assert plan.weights_source == "tensor_table"
    assert len(plan.estimates) == 3
    # 4.6 + 0.5 overhead + 0.5 KV = 5.6 GiB -> fits 8 GB
    assert plan.estimates[0].gpu_check_fits is True
    # 4.6 + 0.5 overhead + 4.0 KV = 9.1 GiB -> over 8 GB
    assert plan.estimates[2].gpu_check_fits is False
    assert plan.estimates[2].gpu_check_headroom_gib < 0
