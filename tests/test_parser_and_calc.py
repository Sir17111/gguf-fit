"""Unit tests for GGUF binary header parsing, KV cache math, and fit recommendations."""

import io
import struct

import pytest

from gguf_fit.calculator import FitStatus, calculate_fit, estimate_kv_cache_gb
from gguf_fit.hardware import GPUInfo, HardwareProfile
from gguf_fit.parser import (
    GGUF_MAGIC,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_FLOAT32,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    GGUFParseError,
    normalize_url,
    parse_gguf_stream,
)


def _pack_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _build_synthetic_gguf(kv_items: list[tuple[str, int, object]]) -> bytes:
    buf = bytearray()
    buf += GGUF_MAGIC
    buf += struct.pack("<IQQ", 3, 100, len(kv_items))
    for key, vtype, val in kv_items:
        buf += _pack_string(key)
        buf += struct.pack("<I", vtype)
        if vtype == GGUF_TYPE_STRING:
            buf += _pack_string(str(val))
        elif vtype == GGUF_TYPE_UINT32:
            buf += struct.pack("<I", int(val))
        elif vtype == GGUF_TYPE_ARRAY:
            elem_type, elems = val
            buf += struct.pack("<IQ", elem_type, len(elems))
            for e in elems:
                if elem_type == GGUF_TYPE_FLOAT32:
                    buf += struct.pack("<f", float(e))
                elif elem_type == GGUF_TYPE_STRING:
                    buf += _pack_string(str(e))
    return bytes(buf)


def test_normalize_url():
    assert normalize_url("hf://bartowski/Llama-3-8B-GGUF/Llama-3-8B-Q4_K_M.gguf") == (
        "https://huggingface.co/bartowski/Llama-3-8B-GGUF/resolve/main/Llama-3-8B-Q4_K_M.gguf"
    )
    assert normalize_url("https://huggingface.co/user/repo/blob/main/model.gguf") == (
        "https://huggingface.co/user/repo/resolve/main/model.gguf"
    )


def test_parse_synthetic_gguf_skips_tokenizer():
    raw = _build_synthetic_gguf(
        [
            ("general.architecture", GGUF_TYPE_STRING, "qwen2"),
            ("general.name", GGUF_TYPE_STRING, "Qwen2.5-7B-Instruct"),
            ("general.file_type", GGUF_TYPE_UINT32, 15),  # Q4_K_M
            ("qwen2.block_count", GGUF_TYPE_UINT32, 28),
            ("qwen2.embedding_length", GGUF_TYPE_UINT32, 3584),
            ("qwen2.attention.head_count", GGUF_TYPE_UINT32, 28),
            ("qwen2.attention.head_count_kv", GGUF_TYPE_UINT32, 4),
            ("qwen2.context_length", GGUF_TYPE_UINT32, 32768),
            ("tokenizer.ggml.scores", GGUF_TYPE_ARRAY, (GGUF_TYPE_FLOAT32, [0.1] * 5000)),
        ]
    )
    info = parse_gguf_stream(io.BytesIO(raw), source="qwen2.5-7b-q4_k_m.gguf", file_size_bytes=int(4.7 * 1024**3))
    assert info.architecture == "qwen2"
    assert info.quantization == "Q4_K_M"
    assert info.n_layers == 28
    assert info.n_head_kv == 4
    assert info.head_dim_k == 128
    assert "tokenizer.ggml.scores" not in info.raw_metadata


def test_invalid_magic_raises():
    with pytest.raises(GGUFParseError):
        parse_gguf_stream(io.BytesIO(b"NOPE0000"), source="bad.gguf", file_size_bytes=8)


def test_fit_full_gpu_hybrid_and_oom():
    raw = _build_synthetic_gguf(
        [
            ("general.architecture", GGUF_TYPE_STRING, "llama"),
            ("general.name", GGUF_TYPE_STRING, "Test-14B"),
            ("general.file_type", GGUF_TYPE_UINT32, 30),  # IQ4_XS
            ("llama.block_count", GGUF_TYPE_UINT32, 40),
            ("llama.embedding_length", GGUF_TYPE_UINT32, 5120),
            ("llama.attention.head_count", GGUF_TYPE_UINT32, 40),
            ("llama.attention.head_count_kv", GGUF_TYPE_UINT32, 8),
            ("llama.context_length", GGUF_TYPE_UINT32, 32768),
        ]
    )
    # 8.5 GiB model
    model = parse_gguf_stream(io.BytesIO(raw), source="test-14b-iq4_xs.gguf", file_size_bytes=int(8.5 * 1024**3))

    # KV cache at 8192 ctx f16: 8192 * 40 * 8 * 256 * 2 bytes = 1.25 GiB
    kv_gb = estimate_kv_cache_gb(model, context_size=8192, kv_quant="f16")
    assert 1.20 < kv_gb < 1.30

    # 12 GB GPU -> FULL_GPU
    hw_12g = HardwareProfile("Linux", 32.0, 24.0, [GPUInfo("RTX 4070", 12.0, 11.8)])
    res_full = calculate_fit(model, hw_12g, context_size=8192, kv_quant="f16")
    assert res_full.status == FitStatus.FULL_GPU
    assert res_full.recommended_ngl == 99

    # 8 GB GPU + 16 GB RAM -> HYBRID
    hw_8g = HardwareProfile("Windows", 16.0, 12.0, [GPUInfo("RTX 5070 Laptop", 8.0, 7.8)])
    res_hybrid = calculate_fit(model, hw_8g, context_size=8192, kv_quant="q8_0")
    assert res_hybrid.status == FitStatus.HYBRID
    assert 15 <= res_hybrid.recommended_ngl < 40
    assert "-ctk q8_0 -ctv q8_0" in res_hybrid.command

    # 4 GB GPU + 4 GB RAM -> OOM
    hw_tiny = HardwareProfile("Linux", 4.0, 3.0, [GPUInfo("Tiny GPU", 4.0, 3.5)])
    res_oom = calculate_fit(model, hw_tiny, context_size=8192, kv_quant="f16")
    assert res_oom.status == FitStatus.OOM
