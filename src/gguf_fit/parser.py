"""Zero-download GGUF v2/v3 header parser supporting local files and HTTP Range requests."""

from __future__ import annotations

import io
import os
import re
import struct
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Dict, Optional

GGUF_MAGIC = b"GGUF"

# GGUF Metadata Value Type IDs (per ggml/gguf spec)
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

SCALAR_FORMATS: Dict[int, tuple[str, int]] = {
    GGUF_TYPE_UINT8: ("<B", 1),
    GGUF_TYPE_INT8: ("<b", 1),
    GGUF_TYPE_UINT16: ("<H", 2),
    GGUF_TYPE_INT16: ("<h", 2),
    GGUF_TYPE_UINT32: ("<I", 4),
    GGUF_TYPE_INT32: ("<i", 4),
    GGUF_TYPE_FLOAT32: ("<f", 4),
    GGUF_TYPE_BOOL: ("<?", 1),
    GGUF_TYPE_UINT64: ("<Q", 8),
    GGUF_TYPE_INT64: ("<q", 8),
    GGUF_TYPE_FLOAT64: ("<d", 8),
}

# Common llama.cpp general.file_type enum names
FILE_TYPE_NAMES: Dict[int, str] = {
    0: "ALL_F32",
    1: "MOSTLY_F16",
    2: "MOSTLY_Q4_0",
    3: "MOSTLY_Q4_1",
    7: "MOSTLY_Q8_0",
    8: "MOSTLY_Q5_0",
    9: "MOSTLY_Q5_1",
    10: "MOSTLY_Q2_K",
    11: "MOSTLY_Q3_K_S",
    12: "MOSTLY_Q3_K_M",
    13: "MOSTLY_Q3_K_L",
    14: "MOSTLY_Q4_K_S",
    15: "MOSTLY_Q4_K_M",
    16: "MOSTLY_Q5_K_S",
    17: "MOSTLY_Q5_K_M",
    18: "MOSTLY_Q6_K",
    19: "MOSTLY_IQ2_XXS",
    20: "MOSTLY_IQ2_XS",
    21: "MOSTLY_Q2_K_S",
    22: "MOSTLY_IQ3_XS",
    23: "MOSTLY_IQ3_XXS",
    24: "MOSTLY_IQ1_S",
    25: "MOSTLY_IQ4_NL",
    26: "MOSTLY_IQ3_S",
    27: "MOSTLY_IQ3_M",
    28: "MOSTLY_IQ2_S",
    29: "MOSTLY_IQ2_M",
    30: "MOSTLY_IQ4_XS",
    31: "MOSTLY_IQ1_M",
    32: "MOSTLY_BF16",
}


class GGUFParseError(ValueError):
    """Raised when a GGUF file header cannot be parsed."""


@dataclass
class GGUFModelInfo:
    source: str
    file_size_bytes: int
    version: int
    tensor_count: int
    architecture: str
    name: str
    quantization: str
    n_layers: int
    n_embd: int
    n_head: int
    n_head_kv: int
    head_dim_k: int
    head_dim_v: int
    context_length: int
    expert_count: int = 0
    expert_used_count: int = 0
    split_count: int = 1
    bytes_fetched: int = 0
    raw_metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_moe(self) -> bool:
        return self.expert_count > 1

    @property
    def file_size_gb(self) -> float:
        return self.file_size_bytes / (1024.0 ** 3)


def normalize_url(source: str) -> str:
    """Convert Hugging Face blob URLs or hf:// shorthands into direct resolve URLs."""
    if source.startswith("hf://"):
        # Format: hf://owner/repo/path/to/file.gguf
        parts = source[5:].split("/", 2)
        if len(parts) == 3:
            owner, repo, filepath = parts
            return f"https://huggingface.co/{owner}/{repo}/resolve/main/{filepath}"
    if "huggingface.co/" in source and "/blob/" in source:
        return source.replace("/blob/", "/resolve/", 1)
    return source


def is_remote_url(source: str) -> bool:
    return source.startswith(("http://", "https://", "hf://"))


class HTTPRangeReader:
    """Seekable, chunk-buffered HTTP Range reader for zero-download remote parsing."""

    def __init__(self, url: str, chunk_size: int = 262144, token: Optional[str] = None, timeout: int = 20):
        self.url = url
        self.chunk_size = chunk_size
        self.token = token or os.environ.get("HF_TOKEN")
        self.timeout = timeout
        self.pos = 0
        self.total_size: Optional[int] = None
        self.bytes_fetched = 0
        self._buf = b""
        self._buf_start = 0

    def _headers(self, start: int, end: int) -> Dict[str, str]:
        headers = {
            "Range": f"bytes={start}-{end}",
            "User-Agent": "gguf-fit/0.1.0",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _fetch(self, start: int, min_length: int) -> None:
        fetch_len = max(self.chunk_size, min_length)
        end = start + fetch_len - 1
        if self.total_size is not None:
            end = min(end, self.total_size - 1)
            if start >= self.total_size:
                self._buf = b""
                self._buf_start = start
                return

        req = urllib.request.Request(self.url, headers=self._headers(start, end))
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = resp.read()
                self.bytes_fetched += len(data)
                content_range = resp.headers.get("Content-Range")
                if content_range and "/" in content_range:
                    total_str = content_range.rsplit("/", 1)[-1].strip()
                    if total_str.isdigit():
                        self.total_size = int(total_str)
                elif self.total_size is None:
                    content_length = resp.headers.get("Content-Length")
                    if content_length and content_length.isdigit():
                        self.total_size = int(content_length)
                self._buf = data
                self._buf_start = start
        except urllib.error.HTTPError as exc:
            raise GGUFParseError(f"HTTP {exc.code} while fetching {self.url}: {exc.reason}") from exc
        except urllib.error.URLError as exc:
            raise GGUFParseError(f"Network error while fetching {self.url}: {exc.reason}") from exc

    def read(self, n: int) -> bytes:
        if n <= 0:
            return b""
        chunks = []
        remaining = n
        while remaining > 0:
            buf_end = self._buf_start + len(self._buf)
            if not (self._buf_start <= self.pos < buf_end):
                self._fetch(self.pos, remaining)
                buf_end = self._buf_start + len(self._buf)
                if not self._buf:
                    break
            offset = self.pos - self._buf_start
            take = min(remaining, len(self._buf) - offset)
            chunks.append(self._buf[offset : offset + take])
            self.pos += take
            remaining -= take
        return b"".join(chunks)

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            if self.total_size is None:
                self._fetch(0, 1)
            self.pos = (self.total_size or 0) + offset
        return self.pos


def _read_exact(stream: Any, n: int) -> bytes:
    data = stream.read(n)
    if len(data) < n:
        raise GGUFParseError(f"Unexpected EOF: expected {n} bytes, got {len(data)}")
    return data


def _read_string(stream: Any) -> str:
    (length,) = struct.unpack("<Q", _read_exact(stream, 8))
    if length > 10_000_000:
        raise GGUFParseError(f"Unreasonable GGUF string length: {length}")
    raw = _read_exact(stream, length)
    return raw.decode("utf-8", errors="replace")


def _skip_value(stream: Any, val_type: int) -> None:
    """Skip large metadata values (like tokenizer vocab arrays) without allocating memory."""
    if val_type in SCALAR_FORMATS:
        _, size = SCALAR_FORMATS[val_type]
        stream.seek(size, io.SEEK_CUR)
    elif val_type == GGUF_TYPE_STRING:
        (length,) = struct.unpack("<Q", _read_exact(stream, 8))
        stream.seek(length, io.SEEK_CUR)
    elif val_type == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(stream, 12))
        if elem_type in SCALAR_FORMATS:
            _, size = SCALAR_FORMATS[elem_type]
            stream.seek(size * count, io.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_value(stream, elem_type)
    else:
        raise GGUFParseError(f"Unknown GGUF value type: {val_type}")


def _read_value(stream: Any, val_type: int, keep: bool = True) -> Any:
    if not keep:
        _skip_value(stream, val_type)
        return None
    if val_type in SCALAR_FORMATS:
        fmt, size = SCALAR_FORMATS[val_type]
        return struct.unpack(fmt, _read_exact(stream, size))[0]
    if val_type == GGUF_TYPE_STRING:
        return _read_string(stream)
    if val_type == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(stream, 12))
        # Avoid loading huge arrays into memory
        if count > 1024:
            if elem_type in SCALAR_FORMATS:
                _, size = SCALAR_FORMATS[elem_type]
                stream.seek(size * count, io.SEEK_CUR)
            else:
                for _ in range(count):
                    _skip_value(stream, elem_type)
            return f"<array[{count}]>"
        return [_read_value(stream, elem_type, keep=True) for _ in range(count)]
    raise GGUFParseError(f"Unknown GGUF value type: {val_type}")


def _infer_quant_from_filename(source: str) -> str:
    match = re.search(r"((?:IQ|Q)[1-8]_[A-Z0-9_]+|F16|BF16|F32)", source, re.IGNORECASE)
    return match.group(1).upper() if match else "UNKNOWN"


def parse_gguf_stream(stream: Any, source: str, file_size_bytes: int) -> GGUFModelInfo:
    """Parse GGUF header metadata from any seekable binary stream."""
    magic = _read_exact(stream, 4)
    if magic != GGUF_MAGIC:
        raise GGUFParseError(f"Invalid GGUF magic bytes: {magic!r} (expected b'GGUF')")

    version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(stream, 20))
    if version not in (2, 3):
        raise GGUFParseError(f"Unsupported GGUF version: {version} (supported: 2, 3)")

    metadata: Dict[str, Any] = {}
    for _ in range(kv_count):
        key = _read_string(stream)
        (val_type,) = struct.unpack("<I", _read_exact(stream, 4))
        # Skip bulky tokenizer arrays to minimize HTTP Range requests
        keep = not key.startswith("tokenizer.")
        val = _read_value(stream, val_type, keep=keep)
        if keep:
            metadata[key] = val

    arch = str(metadata.get("general.architecture", "llama"))
    name = str(metadata.get("general.name", Path(source).stem))

    file_type_id = metadata.get("general.file_type")
    if isinstance(file_type_id, int) and file_type_id in FILE_TYPE_NAMES:
        quant = FILE_TYPE_NAMES[file_type_id].replace("MOSTLY_", "").replace("ALL_", "")
    else:
        quant = _infer_quant_from_filename(source)

    n_layers = int(metadata.get(f"{arch}.block_count", 0))
    n_embd = int(metadata.get(f"{arch}.embedding_length", 0))
    n_head = int(metadata.get(f"{arch}.attention.head_count", 0))
    n_head_kv = int(metadata.get(f"{arch}.attention.head_count_kv", n_head))
    default_head_dim = (n_embd // n_head) if n_head > 0 else 128
    head_dim_k = int(metadata.get(f"{arch}.attention.key_length", default_head_dim))
    head_dim_v = int(metadata.get(f"{arch}.attention.value_length", head_dim_k))
    context_length = int(metadata.get(f"{arch}.context_length", 4096))
    expert_count = int(metadata.get(f"{arch}.expert_count", 0))
    expert_used_count = int(metadata.get(f"{arch}.expert_used_count", 0))
    split_count = int(metadata.get("split.count", 1))

    if n_layers <= 0 or n_embd <= 0:
        raise GGUFParseError(
            f"Incomplete architecture metadata for '{arch}': block_count={n_layers}, embedding_length={n_embd}"
        )

    bytes_fetched = getattr(stream, "bytes_fetched", 0)
    return GGUFModelInfo(
        source=source,
        file_size_bytes=file_size_bytes,
        version=version,
        tensor_count=tensor_count,
        architecture=arch,
        name=name,
        quantization=quant,
        n_layers=n_layers,
        n_embd=n_embd,
        n_head=n_head,
        n_head_kv=n_head_kv,
        head_dim_k=head_dim_k,
        head_dim_v=head_dim_v,
        context_length=context_length,
        expert_count=expert_count,
        expert_used_count=expert_used_count,
        split_count=split_count,
        bytes_fetched=bytes_fetched,
        raw_metadata=metadata,
    )


def load_gguf_info(source: str, token: Optional[str] = None) -> GGUFModelInfo:
    """Load GGUF metadata from either a local path or a remote HTTP/HF URL."""
    if is_remote_url(source):
        url = normalize_url(source)
        reader = HTTPRangeReader(url=url, token=token)
        # Trigger initial range fetch to discover total file size
        info = parse_gguf_stream(reader, source=url, file_size_bytes=0)
        info.file_size_bytes = reader.total_size or 0
        info.bytes_fetched = reader.bytes_fetched
        return info

    path = Path(source).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Local GGUF file not found: {path}")
    file_size = path.stat().st_size
    with open(path, "rb") as f:
        return parse_gguf_stream(f, source=str(path), file_size_bytes=file_size)
