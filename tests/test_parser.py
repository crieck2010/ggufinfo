"""Tests for pure-stdlib GGUF v2/v3 parser and remote HTTP Range reader."""

from __future__ import annotations

import http.server
import re
import threading
from pathlib import Path
from typing import Tuple

import pytest

from ggufinfo.parser import (
    GGUF_TYPE_FLOAT32,
    GGUF_TYPE_STRING,
    InvalidGGUFError,
    RangeNotSupportedError,
    TruncatedFileError,
    inspect_gguf,
    normalize_target_url,
)
from tests.fixtures import build_all_types_gguf, build_synthetic_gguf


def _start_range_server(
    payload: bytes,
    *,
    support_range: bool = True,
    redirect_once: bool = False,
) -> Tuple[http.server.ThreadingHTTPServer, str, list]:
    requests_log: list = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_GET(self):
            requests_log.append((self.path, self.headers.get("Range")))
            if redirect_once and self.path == "/redirect-model.gguf":
                self.send_response(302)
                self.send_header("Location", "/model-Q4_K_M.gguf")
                self.end_headers()
                return

            if not support_range:
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            range_hdr = self.headers.get("Range")
            if range_hdr:
                match = re.match(r"bytes=(\d+)-(\d*)", range_hdr)
                assert match is not None
                start = int(match.group(1))
                end = int(match.group(2)) if match.group(2) else len(payload) - 1
                end = min(end, len(payload) - 1)
                if start >= len(payload):
                    self.send_response(416)
                    self.end_headers()
                    return
                chunk = payload[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                return

            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", requests_log


def test_parse_local_v3_and_quant_detection(tmp_path: Path):
    model_file = tmp_path / "demo-llama-8b-Q4_K_M.gguf"
    model_file.write_bytes(build_synthetic_gguf(version=3, padding_bytes=512))

    info = inspect_gguf(str(model_file))
    assert info.version == 3
    assert info.architecture == "llama"
    assert info.model_name == "Synthetic-Llama-8B-Test"
    assert info.quantization == "Q4_K_M"
    assert info.quantization_source == "filename"
    assert info.block_count == 32
    assert info.embedding_length == 4096
    assert info.head_count == 32
    assert info.head_count_kv == 8
    assert info.context_length == 131072
    assert info.tensor_count == 4
    assert info.tensors_parsed == 4
    assert info.tensor_bytes is not None and info.tensor_bytes > 0
    assert info.total_params is not None and info.total_params > 500_000_000
    assert info.quant_breakdown["Q4_K"] == 2
    assert info.quant_breakdown["Q6_K"] == 1
    assert info.quant_breakdown["F32"] == 1


def test_parse_local_v2(tmp_path: Path):
    model_file = tmp_path / "legacy-model.gguf"
    model_file.write_bytes(build_synthetic_gguf(version=2))

    info = inspect_gguf(str(model_file))
    assert info.version == 2
    assert info.quantization == "Q4_K_M"
    assert info.quantization_source == "metadata:general.file_type"


def test_parse_all_metadata_value_types_and_nested_arrays(tmp_path: Path):
    model_file = tmp_path / "all-types.gguf"
    model_file.write_bytes(build_all_types_gguf())

    info = inspect_gguf(str(model_file))
    md = info.metadata
    assert md["test.u8"] == 255
    assert md["test.i8"] == -42
    assert md["test.u16"] == 65000
    assert md["test.i16"] == -12345
    assert md["test.u32"] == 4_000_000_000
    assert md["test.i32"] == -2_000_000_000
    assert md["test.u64"] == 18_000_000_000_000
    assert md["test.i64"] == -9_000_000_000_000
    assert md["test.f32"] == pytest.approx(3.5)
    assert md["test.f64"] == pytest.approx(2.718281828)
    assert md["test.bool_true"] is True
    assert md["test.bool_false"] is False
    assert md["test.str_array"] == ["alpha", "beta", "gamma"]
    assert md["test.nested_array"] == [[1, 2, 3], [4, 5]]


def test_truncated_large_scalar_array_skips_safely(tmp_path: Path):
    large_scores = [0.1] * 3000
    data = build_synthetic_gguf(
        kv_entries=[
            ("general.architecture", GGUF_TYPE_STRING, "llama"),
            ("tokenizer.ggml.scores", 9, (GGUF_TYPE_FLOAT32, large_scores)),
        ],
        tensors=[("blk.0.attn_norm.weight", (4096,), 0, 0)],
    )
    model_file = tmp_path / "large-array.gguf"
    model_file.write_bytes(data)

    info = inspect_gguf(str(model_file), max_array_items=100)
    assert info.truncated_arrays["tokenizer.ggml.scores"] == 3000
    assert info.tensors_parsed == 1
    assert info.total_params == 4096


def test_invalid_magic_and_version_and_truncated(tmp_path: Path):
    bad_magic = tmp_path / "bad_magic.gguf"
    bad_magic.write_bytes(b"NOPE" + b"\x00" * 32)
    with pytest.raises(InvalidGGUFError, match="magic"):
        inspect_gguf(str(bad_magic))

    bad_ver = tmp_path / "bad_ver.gguf"
    bad_ver.write_bytes(build_synthetic_gguf(version=99))
    with pytest.raises(InvalidGGUFError, match="version"):
        inspect_gguf(str(bad_ver))

    trunc = tmp_path / "trunc.gguf"
    trunc.write_bytes(b"GGUF\x03\x00\x00\x00\x01")
    with pytest.raises(TruncatedFileError):
        inspect_gguf(str(trunc))


def test_remote_range_request_with_redirect(tmp_path: Path):
    # Simulate a 2 MiB remote file; parser should only fetch header chunk
    payload = build_synthetic_gguf(version=3, padding_bytes=2 * 1024 * 1024)
    server, base_url, log = _start_range_server(
        payload, support_range=True, redirect_once=True
    )
    try:
        info = inspect_gguf(f"{base_url}/redirect-model.gguf", chunk_size=32 * 1024)
        assert info.is_remote is True
        assert info.file_size_bytes == len(payload)
        assert info.bytes_fetched < len(payload)
        assert info.http_requests >= 1
        assert info.model_name == "Synthetic-Llama-8B-Test"
        assert len(log) >= 2  # initial redirect + redirected Range fetch
    finally:
        server.shutdown()


def test_remote_200_fallback_rejected():
    payload = build_synthetic_gguf(version=3, padding_bytes=1024)
    server, base_url, _ = _start_range_server(payload, support_range=False)
    try:
        with pytest.raises(RangeNotSupportedError, match="200 OK"):
            inspect_gguf(f"{base_url}/model-Q4_K_M.gguf")
    finally:
        server.shutdown()


def test_normalize_target_url():
    url, notes = normalize_target_url("hf://bartowski/Llama-3-8B-GGUF/model-Q4_K_M.gguf")
    assert url == "https://huggingface.co/bartowski/Llama-3-8B-GGUF/resolve/main/model-Q4_K_M.gguf"
    assert notes

    blob_url, blob_notes = normalize_target_url(
        "https://huggingface.co/owner/repo/blob/main/model.gguf"
    )
    assert blob_url == "https://huggingface.co/owner/repo/resolve/main/model.gguf"
    assert blob_notes
