"""Command-line interface for gguf-fit."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from . import __version__
from .calculator import FitResult, FitStatus, KV_CACHE_BPE, calculate_fit
from .hardware import HardwareProfile, detect_hardware
from .parser import GGUFModelInfo, GGUFParseError, load_gguf_info

console = Console()


def _status_badge(status: FitStatus) -> str:
    return {
        FitStatus.FULL_GPU: "[bold green]FULL GPU[/bold green]",
        FitStatus.HYBRID: "[bold yellow]HYBRID (GPU + RAM)[/bold yellow]",
        FitStatus.CPU_ONLY: "[bold cyan]CPU ONLY[/bold cyan]",
        FitStatus.OOM: "[bold red]OOM (DOES NOT FIT)[/bold red]",
    }[status]


def _render_report(model: GGUFModelInfo, hw: HardwareProfile, result: FitResult) -> None:
    arch_desc = f"{model.architecture} ({model.n_layers}L, {model.n_head}H / {model.n_head_kv}KV)"
    if model.is_moe:
        arch_desc += f" | MoE {model.expert_count}x (active {model.expert_used_count})"

    header_lines = [
        f"[bold]Model:[/bold] {model.name}  [dim]({model.quantization}, {model.file_size_gb:.2f} GiB)[/dim]",
        f"[bold]Arch:[/bold]  {arch_desc}  |  Max Ctx: {model.context_length:,}",
        f"[bold]Host:[/bold]  {hw.gpu_summary}  |  RAM: {hw.ram_available_gb:.1f} / {hw.ram_total_gb:.1f} GiB",
    ]
    if model.bytes_fetched > 0:
        header_lines.append(
            f"[dim]Remote header read via HTTP Range: {model.bytes_fetched / 1024:.1f} KiB downloaded[/dim]"
        )
    if model.split_count > 1:
        header_lines.append(
            f"[yellow]Warning: Split GGUF detected (1 of {model.split_count} shards). "
            f"Size shown is for this shard only.[/yellow]"
        )

    console.print(Panel("\n".join(header_lines), title=f"gguf-fit v{__version__}", border_style="blue"))

    table = Table(show_header=True, header_style="bold magenta", expand=True)
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_column("Notes", style="dim")

    table.add_row("Verdict", _status_badge(result.status), result.note)
    table.add_row("Model Weights", f"{result.weights_gb:.2f} GiB", f"Quant: {model.quantization}")
    table.add_row(
        "KV Cache",
        f"{result.kv_cache_gb:.2f} GiB",
        f"ctx={result.context_size:,}, type={result.kv_quant}",
    )
    table.add_row("Compute Overhead", f"{result.overhead_gb:.2f} GiB", "CUDA/Metal runtime + graph buffer")
    table.add_row("[bold]Total Footprint[/bold]", f"[bold]{result.total_required_gb:.2f} GiB[/bold]", "")
    table.add_row("Recommended -ngl", f"{result.recommended_ngl}", f"Max layers: {result.max_layers}")
    table.add_row("Est. VRAM / RAM", f"{result.vram_used_gb:.2f} / {result.ram_used_gb:.2f} GiB", "GPU / Host")

    console.print(table)
    console.print(
        Panel(
            f"[bold green]{result.command}[/bold green]",
            title="Suggested llama.cpp Command",
            border_style="green" if result.status != FitStatus.OOM else "red",
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gguf-fit",
        description="Zero-download GGUF VRAM/RAM estimator and llama.cpp flag generator.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="subcommand")

    check_p = subparsers.add_parser(
        "check",
        help="Inspect a local .gguf file or remote Hugging Face URL and estimate memory fit.",
    )
    check_p.add_argument("source", help="Local path, https://huggingface.co/... URL, or hf://owner/repo/file.gguf")
    check_p.add_argument("-c", "--ctx", type=int, default=8192, help="Target context length (default: 8192)")
    check_p.add_argument(
        "--kv",
        choices=list(KV_CACHE_BPE.keys()),
        default="f16",
        help="KV cache quantization type (default: f16)",
    )
    check_p.add_argument("--vram", type=float, default=None, help="Override available GPU VRAM in GiB")
    check_p.add_argument("--ram", type=float, default=None, help="Override available system RAM in GiB")
    check_p.add_argument("--token", type=str, default=None, help="Hugging Face token for gated repos (or HF_TOKEN env)")
    check_p.add_argument("--json", action="store_true", dest="as_json", help="Output result as JSON")

    subparsers.add_parser("hw", help="Display detected local GPU VRAM and system RAM.")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "hw":
        hw = detect_hardware()
        console.print(f"[bold]OS:[/bold]  {hw.os_name}")
        console.print(f"[bold]GPU:[/bold] {hw.gpu_summary}")
        console.print(f"[bold]RAM:[/bold] {hw.ram_available_gb:.2f} GiB available / {hw.ram_total_gb:.2f} GiB total")
        return 0

    if args.subcommand == "check":
        try:
            model = load_gguf_info(args.source, token=args.token)
        except (FileNotFoundError, GGUFParseError) as exc:
            console.print(f"[bold red]Error:[/bold red] {exc}")
            return 1

        hw = detect_hardware(override_vram_gb=args.vram, override_ram_gb=args.ram)
        result = calculate_fit(model=model, hw=hw, context_size=args.ctx, kv_quant=args.kv)

        if args.as_json:
            payload = {
                "model": {
                    "name": model.name,
                    "architecture": model.architecture,
                    "quantization": model.quantization,
                    "file_size_gb": round(model.file_size_gb, 3),
                    "n_layers": model.n_layers,
                    "n_head": model.n_head,
                    "n_head_kv": model.n_head_kv,
                    "is_moe": model.is_moe,
                    "bytes_fetched": model.bytes_fetched,
                },
                "hardware": {
                    "gpu": hw.gpu_summary,
                    "usable_vram_gb": hw.usable_vram_gb,
                    "ram_available_gb": hw.ram_available_gb,
                },
                "fit": {
                    "status": result.status.value,
                    "context_size": result.context_size,
                    "kv_quant": result.kv_quant,
                    "weights_gb": result.weights_gb,
                    "kv_cache_gb": result.kv_cache_gb,
                    "overhead_gb": result.overhead_gb,
                    "total_required_gb": result.total_required_gb,
                    "recommended_ngl": result.recommended_ngl,
                    "vram_used_gb": result.vram_used_gb,
                    "ram_used_gb": result.ram_used_gb,
                    "command": result.command,
                },
            }
            print(json.dumps(payload, indent=2))
        else:
            _render_report(model, hw, result)
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
