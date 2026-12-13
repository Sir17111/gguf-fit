# gguf-fit

[![CI](https://github.com/Sir17111/gguf-fit/actions/workflows/ci.yml/badge.svg)](https://github.com/Sir17111/gguf-fit/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Zero-download GGUF VRAM/RAM estimator and `llama.cpp` flag generator.**

Stop downloading 20 GB GGUF files just to find out they OOM on your GPU. `gguf-fit` uses **HTTP Range requests** to stream only the tiny binary header (typically < 256 KiB) directly from Hugging Face, calculates exact model weights + KV cache + runtime overhead for your hardware, and prints the optimal `llama-server` command (`-ngl`, `-c`, `-ctk/-ctv`).

## Features

- **Zero-Download Remote Inspection**: Reads GGUF v2/v3 metadata directly from Hugging Face URLs or `hf://` shorthands without downloading the model weights.
- **Exact KV Cache Math**: Accounts for GQA/MHA head counts (`attention.head_count_kv`), custom key/value head dimensions, and KV cache quantization (`f16`, `q8_0`, `q4_0`).
- **MoE-Aware**: Detects Mixture-of-Experts (`expert_count`, `expert_used_count`) and flags hybrid offload caveats.
- **Cross-Platform Hardware Detection**: Automatically detects NVIDIA VRAM (`nvidia-smi` on Linux, Windows, and WSL2), Apple Silicon Unified Memory, and host RAM—or lets you simulate any target GPU with `--vram` and `--ram`.
- **Actionable Output**: Outputs a clean terminal breakdown (or `--json` for scripts) plus a copy-pasteable `llama-server` command.

## Installation

```bash
pip install gguf-fit
```

Or install from source:

```bash
git clone https://github.com/Sir17111/gguf-fit.git
cd gguf-fit
pip install -e .
```

## Quick Start

### Check a remote Hugging Face GGUF (no download required)

```bash
gguf-fit check hf://bartowski/Qwen2.5-14B-Instruct-GGUF/Qwen2.5-14B-Instruct-Q4_K_M.gguf --ctx 16384 --kv q8_0
```

You can also pass standard Hugging Face `blob` or `resolve` URLs, or a local `.gguf` file path:

```bash
gguf-fit check ./models/qwen-35b-a3b-iq4_xs.gguf --ctx 32768
```

### Simulate different hardware

```bash
gguf-fit check hf://bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/Meta-Llama-3.1-8B-Instruct-Q6_K.gguf --vram 8 --ram 16 --ctx 8192
```

### Inspect detected local hardware

```bash
gguf-fit hw
```

### JSON output for automation

```bash
gguf-fit check ./model.gguf --ctx 8192 --json
```

> **Gated models**: Set `HF_TOKEN=hf_...` in your environment or pass `--token hf_...`.

## How It Works

1. Opens a seekable `HTTPRangeReader` that requests small chunks (256 KiB) via the `Range: bytes=start-end` header and reads total file size from `Content-Range`.
2. Parses the GGUF v2/v3 binary header and skips bulky `tokenizer.*` arrays via byte-offset seeking to keep network transfer minimal.
3. Computes:
   - **Weights**: Exact file size from `Content-Range` or local filesystem.
   - **KV Cache**: `ctx * n_layers * n_head_kv * (head_dim_k + head_dim_v) * bytes_per_elem`.
   - **Compute Buffer**: Runtime context + graph scratchpad estimate.
4. Determines whether the workload fits in `FULL_GPU`, `HYBRID (GPU + RAM)`, `CPU_ONLY`, or `OOM`, and computes the optimal `-ngl` layer offload count.

## Development

```bash
pip install -e ".[dev]"
pytest -v
ruff check src tests
```

## License

MIT
