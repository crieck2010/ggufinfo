"""Pure-stdlib GGUF v2/v3 binary header parser with HTTP Range support."""

from __future__ import annotations

import io
import os
import re
import struct
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)

# GGUF metadata value type IDs (GGML spec)
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_SCALAR_STRUCTS: Dict[int, struct.Struct] = {
    GGUF_TYPE_UINT8: struct.Struct("<B"),
    GGUF_TYPE_INT8: struct.Struct("<b"),
    GGUF_TYPE_UINT16: struct.Struct("<H"),
    GGUF_TYPE_INT16: struct.Struct("<h"),
    GGUF_TYPE_UINT32: struct.Struct("<I"),
    GGUF_TYPE_INT32: struct.Struct("<i"),
    GGUF_TYPE_FLOAT32: struct.Struct("<f"),
    GGUF_TYPE_BOOL: struct.Struct("<B"),
    GGUF_TYPE_UINT64: struct.Struct("<Q"),
    GGUF_TYPE_INT64: struct.Struct("<q"),
    GGUF_TYPE_FLOAT64: struct.Struct("<d"),
}

_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")

# GGML tensor type ID -> (name, block_elements, block_bytes)
GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
}

# llama.cpp general.file_type mapping
FTYPE_NAMES: Dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    4: "Q4_1_SOME_F16",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    21: "Q2_K_S",
    22: "IQ3_XS",
    23: "IQ3_XXS",
    24: "IQ1_S",
    25: "IQ4_NL",
    26: "IQ3_S",
    27: "IQ3_M",
    28: "IQ2_S",
    29: "IQ2_M",
    30: "IQ4_XS",
    31: "IQ1_M",
    32: "BF16",
}

_FILENAME_QUANT_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    r"IQ[1-4]_[A-Z]+|"
    r"Q[2-8]_K_[SML]|"
    r"Q[2-8]_K|"
    r"Q[458]_[01]|"
    r"BF16|FP16|F16|F32|FP32"
    r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# Safety limits to guard against corrupt headers / massive OOM allocations
MAX_STRING_BYTES = 16 * 1024 * 1024  # 16 MiB per string
MAX_METADATA_KEYS = 100_000
MAX_TENSORS_DEFAULT = 50_000
DEFAULT_ARRAY_LIMIT = 2_048
DEFAULT_REMOTE_CHUNK_SIZE = 1024 * 1024  # 1 MiB


class GGUFError(Exception):
    """Base error for ggufinfo parsing and I/O failures."""


class InvalidGGUFError(GGUFError):
    """Raised when input is not a valid or supported GGUF file."""


class TruncatedFileError(GGUFError):
    """Raised when EOF is reached before the header finishes."""


class RangeNotSupportedError(GGUFError):
    """Raised when a remote server does not honor HTTP Range requests."""


class NetworkError(GGUFError):
    """Raised when a remote HTTP request fails."""


@dataclass
class TensorInfo:
    """Metadata describing a single tensor in the GGUF header."""

    name: str
    dims: Tuple[int, ...]
    ggml_type: int
    type_name: str
    offset: int
    n_elements: int
    n_bytes: Optional[int]


@dataclass
class GGUFModelInfo:
    """Parsed GGUF header summary and normalized architecture attributes."""

    source: str
    is_remote: bool
    filename: str
    file_size_bytes: Optional[int]
    version: int
    tensor_count: int
    kv_count: int
    header_bytes_read: int
    bytes_fetched: int
    http_requests: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    truncated_arrays: Dict[str, int] = field(default_factory=dict)
    tensors_parsed: int = 0
    tensor_bytes: Optional[int] = None
    total_params: Optional[int] = None
    quant_breakdown: Dict[str, int] = field(default_factory=dict)
    architecture: Optional[str] = None
    model_name: Optional[str] = None
    size_label: Optional[str] = None
    quantization: str = "Unknown"
    quantization_source: str = "unknown"
    file_type_id: Optional[int] = None
    context_length: Optional[int] = None
    embedding_length: Optional[int] = None
    block_count: Optional[int] = None
    feed_forward_length: Optional[int] = None
    head_count: Optional[int] = None
    head_count_kv: Optional[int] = None
    key_length: Optional[int] = None
    value_length: Optional[int] = None
    rope_freq_base: Optional[float] = None
    expert_count: Optional[int] = None
    expert_used_count: Optional[int] = None
    license: Optional[str] = None
    normalized_url: Optional[str] = None
    notes: List[str] = field(default_factory=list)


class _StrictRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Preserve Range and User-Agent headers cleanly across HTTP redirects."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        new_req = urllib.request.Request(newurl, method=req.get_method())
        for header_name in ("Range", "User-Agent", "Accept"):
            val = req.get_header(header_name)
            if val is not None:
                new_req.add_header(header_name, val)
        # Forward Hugging Face bearer token only to huggingface.co hosts
        auth = req.get_header("Authorization")
        if auth is not None:
            parsed = urllib.parse.urlparse(newurl)
            if parsed.hostname and parsed.hostname.endswith("huggingface.co"):
                new_req.add_header("Authorization", auth)
        return new_req


class _BufferedStreamReader:
    """Wrapper over a local file-like stream that tracks bytes read."""

    def __init__(self, stream: BinaryIO) -> None:
        self._stream = stream
        self.bytes_read = 0

    def read_exact(self, n: int) -> bytes:
        if n == 0:
            return b""
        data = self._stream.read(n)
        if data is None or len(data) < n:
            got = 0 if data is None else len(data)
            raise TruncatedFileError(
                f"Unexpected EOF: expected {n} bytes, got {got} bytes."
            )
        self.bytes_read += n
        return data

    def skip(self, n: int) -> None:
        if n == 0:
            return
        if hasattr(self._stream, "seek") and self._stream.seekable():
            pos = self._stream.tell()
            self._stream.seek(0, io.SEEK_END)
            end = self._stream.tell()
            if pos + n > end:
                raise TruncatedFileError(
                    f"Unexpected EOF while skipping {n} bytes "
                    f"(file has {end - pos} bytes remaining)."
                )
            self._stream.seek(pos + n, io.SEEK_SET)
            self.bytes_read += n
        else:
            remaining = n
            while remaining > 0:
                chunk = min(remaining, 65536)
                self.read_exact(chunk)
                remaining -= chunk


class RemoteRangeReader:
    """Sequential buffered reader backed by HTTP Range requests."""

    def __init__(
        self,
        url: str,
        chunk_size: int = DEFAULT_REMOTE_CHUNK_SIZE,
        timeout: float = 20.0,
        user_agent: str = "ggufinfo/0.1.0",
    ) -> None:
        self.url = url
        self.chunk_size = max(16 * 1024, chunk_size)
        self.timeout = timeout
        self.user_agent = user_agent
        self._opener = urllib.request.build_opener(_StrictRedirectHandler())

        self._pos = 0
        self._buf = b""
        self._buf_start = 0
        self.total_size: Optional[int] = None
        self.bytes_fetched = 0
        self.bytes_read = 0
        self.http_requests = 0

    def _fetch_range(self, start: int, end: int) -> bytes:
        req = urllib.request.Request(self.url, method="GET")
        req.add_header("Range", f"bytes={start}-{end}")
        req.add_header("User-Agent", self.user_agent)
        req.add_header("Accept", "*/*")

        hf_token = os.environ.get("HF_TOKEN")
        parsed = urllib.parse.urlparse(self.url)
        if hf_token and parsed.hostname and parsed.hostname.endswith("huggingface.co"):
            req.add_header("Authorization", f"Bearer {hf_token}")

        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                status = getattr(resp, "status", None) or resp.getcode()
                if status == 200:
                    raise RangeNotSupportedError(
                        "Remote server returned HTTP 200 OK instead of "
                        "206 Partial Content. Refusing to download full file."
                    )
                if status != 206:
                    raise NetworkError(
                        f"Unexpected HTTP status {status} for Range request."
                    )
                content_range = resp.headers.get("Content-Range", "")
                match = re.match(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", content_range)
                if match and match.group(3) != "*":
                    self.total_size = int(match.group(3))
                data = resp.read()
                self.http_requests += 1
                self.bytes_fetched += len(data)
                return data
        except RangeNotSupportedError:
            raise
        except urllib.error.HTTPError as exc:
            if exc.code == 416:
                raise TruncatedFileError(
                    f"Remote server returned 416 Range Not Satisfiable at offset {start}."
                ) from exc
            raise NetworkError(
                f"HTTP error {exc.code} ({exc.reason}) fetching {self.url}"
            ) from exc
        except urllib.error.URLError as exc:
            raise NetworkError(f"Network error fetching {self.url}: {exc.reason}") from exc

    def _ensure_available(self, needed: int) -> None:
        buf_end = self._buf_start + len(self._buf)
        if self._pos >= self._buf_start and self._pos + needed <= buf_end:
            return

        # Fetch from current position onward, using at least chunk_size
        fetch_len = max(self.chunk_size, needed)
        # Keep any already-buffered tail if contiguous
        if self._pos >= self._buf_start and self._pos < buf_end:
            prefix = self._buf[self._pos - self._buf_start :]
            start = buf_end
            remaining = fetch_len - len(prefix)
            end = start + remaining - 1
            if self.total_size is not None and start >= self.total_size:
                raise TruncatedFileError(
                    f"Unexpected EOF at remote byte {self._pos} "
                    f"(file size {self.total_size} bytes)."
                )
            if self.total_size is not None:
                end = min(end, self.total_size - 1)
            chunk = self._fetch_range(start, end)
            self._buf = prefix + chunk
            self._buf_start = self._pos
        else:
            start = self._pos
            end = start + fetch_len - 1
            if self.total_size is not None and start >= self.total_size:
                raise TruncatedFileError(
                    f"Unexpected EOF at remote byte {start} "
                    f"(file size {self.total_size} bytes)."
                )
            if self.total_size is not None:
                end = min(end, self.total_size - 1)
            chunk = self._fetch_range(start, end)
            self._buf = chunk
            self._buf_start = start

        if len(self._buf) < needed:
            raise TruncatedFileError(
                f"Unexpected EOF: expected {needed} bytes at offset {self._pos}, "
                f"got {len(self._buf)} bytes."
            )

    def read_exact(self, n: int) -> bytes:
        if n == 0:
            return b""
        self._ensure_available(n)
        rel = self._pos - self._buf_start
        out = self._buf[rel : rel + n]
        self._pos += n
        self.bytes_read += n
        return out

    def skip(self, n: int) -> None:
        if n == 0:
            return
        if self.total_size is not None and self._pos + n > self.total_size:
            raise TruncatedFileError(
                f"Unexpected EOF while skipping {n} bytes "
                f"(remote file size {self.total_size} bytes)."
            )
        self._pos += n
        self.bytes_read += n


def is_remote_target(target: str) -> bool:
    """Return True if target is an HTTP(S) or hf:// URL."""
    lowered = target.lower()
    return (
        lowered.startswith("http://")
        or lowered.startswith("https://")
        or lowered.startswith("hf://")
    )


def normalize_target_url(target: str) -> Tuple[str, List[str]]:
    """Normalize hf:// shorthand and Hugging Face /blob/ URLs to /resolve/."""
    notes: List[str] = []
    if target.lower().startswith("hf://"):
        rest = target[5:].lstrip("/")
        parts = rest.split("/")
        if len(parts) < 3:
            raise InvalidGGUFError(
                f"Invalid hf:// shorthand '{target}'. "
                "Expected hf://<owner>/<repo>/<filename.gguf>"
            )
        owner, repo = parts[0], parts[1]
        filepath = "/".join(parts[2:])
        normalized = f"https://huggingface.co/{owner}/{repo}/resolve/main/{filepath}"
        notes.append(f"Expanded hf:// shorthand to {normalized}")
        return normalized, notes

    parsed = urllib.parse.urlparse(target)
    if (
        parsed.hostname
        and parsed.hostname.endswith("huggingface.co")
        and "/blob/" in parsed.path
    ):
        new_path = parsed.path.replace("/blob/", "/resolve/", 1)
        normalized = urllib.parse.urlunparse(parsed._replace(path=new_path))
        notes.append("Converted Hugging Face /blob/ URL to /resolve/ URL.")
        return normalized, notes

    return target, notes


def _extract_filename(target: str) -> str:
    if is_remote_target(target):
        path = urllib.parse.urlparse(target).path
        return os.path.basename(urllib.parse.unquote(path)) or target
    return os.path.basename(target) or target


def _read_string(reader: Any) -> str:
    (length,) = _U64.unpack(reader.read_exact(8))
    if length > MAX_STRING_BYTES:
        raise InvalidGGUFError(
            f"String length {length} exceeds safety limit ({MAX_STRING_BYTES} bytes)."
        )
    raw = reader.read_exact(length)
    return raw.decode("utf-8", errors="replace")


def _read_scalar(reader: Any, value_type: int) -> Any:
    st = _SCALAR_STRUCTS.get(value_type)
    if st is None:
        raise InvalidGGUFError(f"Unknown GGUF scalar value type: {value_type}")
    (val,) = st.unpack(reader.read_exact(st.size))
    if value_type == GGUF_TYPE_BOOL:
        return bool(val)
    return val


def _read_value(
    reader: Any,
    value_type: int,
    max_array_items: int,
    key_name: str,
    truncated_arrays: Dict[str, int],
) -> Any:
    if value_type == GGUF_TYPE_STRING:
        return _read_string(reader)
    if value_type == GGUF_TYPE_ARRAY:
        (elem_type,) = _U32.unpack(reader.read_exact(4))
        (count,) = _U64.unpack(reader.read_exact(8))
        if elem_type not in _SCALAR_STRUCTS and elem_type not in (
            GGUF_TYPE_STRING,
            GGUF_TYPE_ARRAY,
        ):
            raise InvalidGGUFError(
                f"Unknown GGUF array element type {elem_type} for key '{key_name}'."
            )
        if count > max_array_items:
            truncated_arrays[key_name] = count
            # O(1) skip for fixed-size scalar arrays
            if elem_type in _SCALAR_STRUCTS:
                elem_size = _SCALAR_STRUCTS[elem_type].size
                sample_count = min(count, 8)
                sample = [
                    _read_scalar(reader, elem_type) for _ in range(sample_count)
                ]
                reader.skip((count - sample_count) * elem_size)
                return {
                    "__truncated__": True,
                    "count": count,
                    "elem_type": elem_type,
                    "sample": sample,
                }
            # Strings or nested arrays: parse and retain only a small sample
            sample = []
            for idx in range(count):
                val = _read_value(
                    reader, elem_type, max_array_items, key_name, truncated_arrays
                )
                if idx < 8:
                    sample.append(val)
            return {
                "__truncated__": True,
                "count": count,
                "elem_type": elem_type,
                "sample": sample,
            }
        return [
            _read_value(reader, elem_type, max_array_items, key_name, truncated_arrays)
            for _ in range(count)
        ]
    return _read_scalar(reader, value_type)


def _tensor_nbytes(n_elements: int, ggml_type: int) -> Optional[int]:
    spec = GGML_TYPES.get(ggml_type)
    if spec is None:
        return None
    _, block_elems, block_bytes = spec
    n_blocks = (n_elements + block_elems - 1) // block_elems
    return n_blocks * block_bytes


def _detect_quantization(
    filename: str,
    file_type_id: Optional[int],
    quant_breakdown: Dict[str, int],
) -> Tuple[str, str]:
    match = _FILENAME_QUANT_RE.search(filename)
    if match:
        q = match.group(1).upper()
        if q == "FP16":
            q = "F16"
        elif q == "FP32":
            q = "F32"
        return q, "filename"

    if file_type_id is not None and file_type_id in FTYPE_NAMES:
        return FTYPE_NAMES[file_type_id], "metadata:general.file_type"

    if quant_breakdown:
        dominant = max(quant_breakdown.items(), key=lambda item: item[1])[0]
        return dominant, "tensors:dominant_type"

    return "Unknown", "unknown"


def _parse_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def _parse_float(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def parse_gguf_stream(
    reader: Any,
    *,
    source: str,
    is_remote: bool,
    file_size_bytes: Optional[int],
    parse_tensors: bool = True,
    max_tensors: int = MAX_TENSORS_DEFAULT,
    max_array_items: int = DEFAULT_ARRAY_LIMIT,
    normalized_url: Optional[str] = None,
    notes: Optional[List[str]] = None,
) -> GGUFModelInfo:
    """Parse a GGUF v2/v3 header from a reader implementing read_exact/skip."""
    magic = reader.read_exact(4)
    if magic != GGUF_MAGIC:
        raise InvalidGGUFError(
            f"Invalid GGUF magic {magic!r}; expected {GGUF_MAGIC!r}."
        )

    (version,) = _U32.unpack(reader.read_exact(4))
    if version not in SUPPORTED_VERSIONS:
        raise InvalidGGUFError(
            f"Unsupported GGUF version {version}; supported versions: {SUPPORTED_VERSIONS}."
        )

    (tensor_count,) = _U64.unpack(reader.read_exact(8))
    (kv_count,) = _U64.unpack(reader.read_exact(8))

    if kv_count > MAX_METADATA_KEYS:
        raise InvalidGGUFError(
            f"Metadata KV count {kv_count} exceeds safety limit ({MAX_METADATA_KEYS})."
        )

    metadata: Dict[str, Any] = {}
    truncated_arrays: Dict[str, int] = {}
    for _ in range(kv_count):
        key = _read_string(reader)
        (value_type,) = _U32.unpack(reader.read_exact(4))
        metadata[key] = _read_value(
            reader, value_type, max_array_items, key, truncated_arrays
        )

    out_notes = list(notes or [])
    tensors_parsed = 0
    tensor_bytes_total: Optional[int] = None
    total_params: Optional[int] = None
    quant_breakdown: Dict[str, int] = {}

    if parse_tensors and tensor_count > 0:
        if tensor_count > max_tensors:
            out_notes.append(
                f"Skipped tensor table ({tensor_count} tensors exceeds limit {max_tensors})."
            )
        else:
            params_acc = 0
            bytes_acc = 0
            bytes_complete = True
            for _ in range(tensor_count):
                _t_name = _read_string(reader)
                (n_dims,) = _U32.unpack(reader.read_exact(4))
                if n_dims > 8:
                    raise InvalidGGUFError(
                        f"Tensor '{_t_name}' has suspicious rank n_dims={n_dims}."
                    )
                dims = struct.unpack(f"<{n_dims}Q", reader.read_exact(8 * n_dims))
                (ggml_type,) = _U32.unpack(reader.read_exact(4))
                (_offset,) = _U64.unpack(reader.read_exact(8))
                n_elems = 1
                for d in dims:
                    n_elems *= d
                params_acc += n_elems
                t_bytes = _tensor_nbytes(n_elems, ggml_type)
                if t_bytes is None:
                    bytes_complete = False
                else:
                    bytes_acc += t_bytes
                spec = GGML_TYPES.get(ggml_type)
                t_type_name = spec[0] if spec else f"TYPE_{ggml_type}"
                quant_breakdown[t_type_name] = quant_breakdown.get(t_type_name, 0) + 1
                tensors_parsed += 1
            total_params = params_acc
            if bytes_complete:
                tensor_bytes_total = bytes_acc

    arch = metadata.get("general.architecture")
    if not isinstance(arch, str):
        arch = None
    prefix = f"{arch}." if arch else ""

    model_name = metadata.get("general.name")
    size_label = metadata.get("general.size_label")
    file_type_id = _parse_int(metadata.get("general.file_type"))
    license_val = metadata.get("general.license")

    filename = _extract_filename(normalized_url or source)
    quantization, quant_source = _detect_quantization(
        filename, file_type_id, quant_breakdown
    )

    bytes_fetched = getattr(reader, "bytes_fetched", reader.bytes_read)
    http_requests = getattr(reader, "http_requests", 0)
    resolved_file_size = (
        file_size_bytes
        if file_size_bytes is not None
        else getattr(reader, "total_size", None)
    )

    return GGUFModelInfo(
        source=source,
        is_remote=is_remote,
        filename=filename,
        file_size_bytes=resolved_file_size,
        version=version,
        tensor_count=tensor_count,
        kv_count=kv_count,
        header_bytes_read=reader.bytes_read,
        bytes_fetched=bytes_fetched,
        http_requests=http_requests,
        metadata=metadata,
        truncated_arrays=truncated_arrays,
        tensors_parsed=tensors_parsed,
        tensor_bytes=tensor_bytes_total,
        total_params=total_params,
        quant_breakdown=quant_breakdown,
        architecture=arch,
        model_name=model_name if isinstance(model_name, str) else None,
        size_label=size_label if isinstance(size_label, str) else None,
        quantization=quantization,
        quantization_source=quant_source,
        file_type_id=file_type_id,
        context_length=_parse_int(metadata.get(f"{prefix}context_length")),
        embedding_length=_parse_int(metadata.get(f"{prefix}embedding_length")),
        block_count=_parse_int(metadata.get(f"{prefix}block_count")),
        feed_forward_length=_parse_int(metadata.get(f"{prefix}feed_forward_length")),
        head_count=_parse_int(metadata.get(f"{prefix}attention.head_count")),
        head_count_kv=_parse_int(metadata.get(f"{prefix}attention.head_count_kv")),
        key_length=_parse_int(metadata.get(f"{prefix}attention.key_length")),
        value_length=_parse_int(metadata.get(f"{prefix}attention.value_length")),
        rope_freq_base=_parse_float(metadata.get(f"{prefix}rope.freq_base")),
        expert_count=_parse_int(metadata.get(f"{prefix}expert_count")),
        expert_used_count=_parse_int(metadata.get(f"{prefix}expert_used_count")),
        license=license_val if isinstance(license_val, str) else None,
        normalized_url=normalized_url,
        notes=out_notes,
    )


def inspect_gguf(
    target: str,
    *,
    parse_tensors: bool = True,
    max_tensors: int = MAX_TENSORS_DEFAULT,
    max_array_items: int = DEFAULT_ARRAY_LIMIT,
    chunk_size: int = DEFAULT_REMOTE_CHUNK_SIZE,
    timeout: float = 20.0,
) -> GGUFModelInfo:
    """Inspect a local GGUF file path or remote HTTP(S)/hf:// URL."""
    if is_remote_target(target):
        url, notes = normalize_target_url(target)
        reader = RemoteRangeReader(url, chunk_size=chunk_size, timeout=timeout)
        return parse_gguf_stream(
            reader,
            source=target,
            is_remote=True,
            file_size_bytes=None,
            parse_tensors=parse_tensors,
            max_tensors=max_tensors,
            max_array_items=max_array_items,
            normalized_url=url if url != target else None,
            notes=notes,
        )

    if not os.path.exists(target):
        raise FileNotFoundError(f"GGUF file not found: {target}")
    if os.path.isdir(target):
        raise InvalidGGUFError(f"Path is a directory, not a GGUF file: {target}")
    file_size = os.path.getsize(target)
    with open(target, "rb") as fh:
        stream_reader = _BufferedStreamReader(fh)
        return parse_gguf_stream(
            stream_reader,
            source=target,
            is_remote=False,
            file_size_bytes=file_size,
            parse_tensors=parse_tensors,
            max_tensors=max_tensors,
            max_array_items=max_array_items,
        )
