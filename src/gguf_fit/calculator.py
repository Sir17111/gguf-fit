"""Memory footprint calculator (weights + KV cache + compute buffer) and llama.cpp advisor."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict

from .hardware import HardwareProfile
from .parser import GGUFModelInfo

GIB = 1024.0 ** 3

# Exact bytes per element for llama.cpp KV cache quantization types
KV_CACHE_BPE: Dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34.0 / 32.0,  # 1.0625 bytes/elem
    "q4_0": 18.0 / 32.0,  # 0.5625 bytes/elem
}


class FitStatus(str, Enum):
    FULL_GPU = "FULL_GPU"
    HYBRID = "HYBRID"
    CPU_ONLY = "CPU_ONLY"
    OOM = "OOM"


@dataclass
class FitResult:
    status: FitStatus
    context_size: int
    kv_quant: str
    weights_gb: float
    kv_cache_gb: float
    overhead_gb: float
    total_required_gb: float
    recommended_ngl: int
    max_layers: int
    vram_used_gb: float
    ram_used_gb: float
    command: str
    note: str


def estimate_kv_cache_gb(model: GGUFModelInfo, context_size: int, kv_quant: str = "f16") -> float:
    """Calculate exact KV cache footprint in GiB for MHA/GQA models."""
    kv_key = kv_quant.lower()
    if kv_key not in KV_CACHE_BPE:
        raise ValueError(f"Unsupported KV cache type '{kv_quant}'. Choose from: {list(KV_CACHE_BPE)}")
    bpe = KV_CACHE_BPE[kv_key]
    bytes_per_token = model.n_layers * model.n_head_kv * (model.head_dim_k + model.head_dim_v) * bpe
    return (context_size * bytes_per_token) / GIB


def estimate_overhead_gb(context_size: int, is_moe: bool = False) -> float:
    """Estimate CUDA/Metal runtime context + llama.cpp compute graph scratchpad in GiB."""
    base = 0.45
    ctx_buffer = min(1.5, 0.06 * (context_size / 4096.0))
    moe_extra = 0.25 if is_moe else 0.0
    return round(base + ctx_buffer + moe_extra, 2)


def calculate_fit(
    model: GGUFModelInfo,
    hw: HardwareProfile,
    context_size: int = 8192,
    kv_quant: str = "f16",
    safety_margin_gb: float = 0.35,
) -> FitResult:
    """Compute memory breakdown, optimal -ngl layer offload count, and llama-server command."""
    weights_gb = model.file_size_gb
    kv_gb = estimate_kv_cache_gb(model, context_size=context_size, kv_quant=kv_quant)
    overhead_gb = estimate_overhead_gb(context_size=context_size, is_moe=model.is_moe)
    total_required_gb = weights_gb + kv_gb + overhead_gb

    usable_vram = max(0.0, hw.usable_vram_gb - safety_margin_gb)
    usable_ram = max(0.0, hw.ram_available_gb - 1.0)  # Keep 1 GiB for OS stability

    # Total offloadable blocks in llama.cpp: n_layers transformer blocks + 1 output head
    max_layers = model.n_layers + 1
    model_arg = Path(model.source).name if not model.source.startswith("http") else Path(model.source.split("?")[0]).name

    def _build_cmd(ngl: int) -> str:
        parts = [
            "llama-server",
            f"-m {model_arg}",
            f"-ngl {ngl}",
            f"-c {context_size}",
            "-fa",
        ]
        if kv_quant.lower() != "f16":
            parts.append(f"-ctk {kv_quant.lower()} -ctv {kv_quant.lower()}")
        return " ".join(parts)

    # Case 1: Fits completely in VRAM
    if usable_vram > 0 and total_required_gb <= usable_vram:
        return FitResult(
            status=FitStatus.FULL_GPU,
            context_size=context_size,
            kv_quant=kv_quant.lower(),
            weights_gb=round(weights_gb, 2),
            kv_cache_gb=round(kv_gb, 2),
            overhead_gb=round(overhead_gb, 2),
            total_required_gb=round(total_required_gb, 2),
            recommended_ngl=99,
            max_layers=max_layers,
            vram_used_gb=round(total_required_gb, 2),
            ram_used_gb=0.0,
            command=_build_cmd(99),
            note="Fits completely in GPU VRAM with headroom for full-speed inference.",
        )

    # Case 2: Hybrid GPU + System RAM offload
    # Transformer blocks account for ~92% of file size; embeddings/head ~8%
    per_layer_gb = (weights_gb * 0.92) / max(1, model.n_layers)
    vram_for_weights = usable_vram - kv_gb - overhead_gb

    if usable_vram > 0 and vram_for_weights >= per_layer_gb:
        offload_layers = min(model.n_layers, int(vram_for_weights // per_layer_gb))
        vram_weights_gb = offload_layers * per_layer_gb
        ram_weights_gb = max(0.0, weights_gb - vram_weights_gb)

        if ram_weights_gb <= usable_ram:
            vram_used = vram_weights_gb + kv_gb + overhead_gb
            note = (
                f"Offload {offload_layers}/{model.n_layers} layers to GPU; "
                f"remaining {ram_weights_gb:.1f} GiB spills to system RAM."
            )
            if model.is_moe:
                note += " (MoE model: consider llama.cpp -ot flags to keep attention on GPU and experts in RAM.)"
            return FitResult(
                status=FitStatus.HYBRID,
                context_size=context_size,
                kv_quant=kv_quant.lower(),
                weights_gb=round(weights_gb, 2),
                kv_cache_gb=round(kv_gb, 2),
                overhead_gb=round(overhead_gb, 2),
                total_required_gb=round(total_required_gb, 2),
                recommended_ngl=offload_layers,
                max_layers=max_layers,
                vram_used_gb=round(vram_used, 2),
                ram_used_gb=round(ram_weights_gb, 2),
                command=_build_cmd(offload_layers),
                note=note,
            )

    # Case 3: CPU-only (fits in system RAM)
    if total_required_gb <= usable_ram:
        return FitResult(
            status=FitStatus.CPU_ONLY,
            context_size=context_size,
            kv_quant=kv_quant.lower(),
            weights_gb=round(weights_gb, 2),
            kv_cache_gb=round(kv_gb, 2),
            overhead_gb=round(overhead_gb, 2),
            total_required_gb=round(total_required_gb, 2),
            recommended_ngl=0,
            max_layers=max_layers,
            vram_used_gb=0.0,
            ram_used_gb=round(total_required_gb, 2),
            command=_build_cmd(0),
            note="Not enough free VRAM for KV cache + layers; running fully on CPU RAM.",
        )

    # Case 4: OOM
    return FitResult(
        status=FitStatus.OOM,
        context_size=context_size,
        kv_quant=kv_quant.lower(),
        weights_gb=round(weights_gb, 2),
        kv_cache_gb=round(kv_gb, 2),
        overhead_gb=round(overhead_gb, 2),
        total_required_gb=round(total_required_gb, 2),
        recommended_ngl=0,
        max_layers=max_layers,
        vram_used_gb=0.0,
        ram_used_gb=0.0,
        command=_build_cmd(0),
        note=(
            f"Requires {total_required_gb:.1f} GiB, exceeding available VRAM ({hw.usable_vram_gb:.1f} GiB) "
            f"+ RAM ({hw.ram_available_gb:.1f} GiB). Try a smaller quantization (e.g. IQ4_XS), "
            f"lower --ctx, or --kv q8_0."
        ),
    )
