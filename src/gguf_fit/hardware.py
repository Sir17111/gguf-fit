"""Cross-platform GPU VRAM and system RAM detection."""

from __future__ import annotations

import os
import platform
import subprocess
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class GPUInfo:
    name: str
    vram_total_gb: float
    vram_free_gb: float


@dataclass
class HardwareProfile:
    os_name: str
    ram_total_gb: float
    ram_available_gb: float
    gpus: List[GPUInfo]
    is_unified_memory: bool = False

    @property
    def total_vram_gb(self) -> float:
        if self.is_unified_memory:
            # macOS Metal typically allows ~75% of unified memory for GPU workloads
            return round(self.ram_total_gb * 0.75, 2)
        return round(sum(g.vram_total_gb for g in self.gpus), 2)

    @property
    def usable_vram_gb(self) -> float:
        if self.is_unified_memory:
            return round(self.ram_available_gb * 0.75, 2)
        return round(sum(g.vram_free_gb for g in self.gpus), 2)

    @property
    def gpu_summary(self) -> str:
        if self.is_unified_memory:
            return f"Apple Silicon Unified Memory ({self.total_vram_gb:.1f} GB GPU budget)"
        if not self.gpus:
            return "No NVIDIA GPU detected (CPU-only)"
        if len(self.gpus) == 1:
            g = self.gpus[0]
            return f"{g.name} ({g.vram_total_gb:.1f} GB VRAM)"
        return f"{len(self.gpus)}x GPUs ({self.total_vram_gb:.1f} GB total VRAM)"


def _detect_nvidia_gpus() -> List[GPUInfo]:
    """Query NVIDIA GPUs via nvidia-smi (works on Linux, Windows, and WSL2)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return []

    gpus: List[GPUInfo] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            name = parts[0]
            total_mib = float(parts[1])
            free_mib = float(parts[2])
            gpus.append(
                GPUInfo(
                    name=name,
                    vram_total_gb=round(total_mib / 1024.0, 2),
                    vram_free_gb=round(free_mib / 1024.0, 2),
                )
            )
        except ValueError:
            continue
    return gpus


def _detect_ram_gb() -> tuple[float, float]:
    """Detect total and available system RAM in GiB without external dependencies."""
    system = platform.system()

    if system == "Linux":
        try:
            meminfo: dict[str, int] = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if ":" in line:
                        key, val = line.split(":", 1)
                        tokens = val.strip().split()
                        if tokens and tokens[0].isdigit():
                            meminfo[key] = int(tokens[0])  # in KiB
            total_gb = meminfo.get("MemTotal", 0) / (1024.0 * 1024.0)
            avail_gb = meminfo.get("MemAvailable", meminfo.get("MemFree", 0)) / (1024.0 * 1024.0)
            if total_gb > 0:
                return round(total_gb, 2), round(avail_gb, 2)
        except OSError:
            pass

    elif system == "Darwin":
        try:
            total_bytes = int(
                subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3).strip()
            )
            total_gb = total_bytes / (1024.0 ** 3)
            # Conservative estimate for available RAM on macOS
            return round(total_gb, 2), round(total_gb * 0.80, 2)
        except (subprocess.SubprocessError, ValueError, OSError):
            pass

    elif system == "Windows":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_gb = stat.ullTotalPhys / (1024.0 ** 3)
                avail_gb = stat.ullAvailPhys / (1024.0 ** 3)
                return round(total_gb, 2), round(avail_gb, 2)
        except Exception:
            pass

    # Fallback via POSIX sysconf if available
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            total_gb = (pages * page_size) / (1024.0 ** 3)
            return round(total_gb, 2), round(total_gb * 0.75, 2)
        except (ValueError, OSError):
            pass

    return 16.0, 12.0


def detect_hardware(
    override_vram_gb: Optional[float] = None,
    override_ram_gb: Optional[float] = None,
) -> HardwareProfile:
    """Detect local hardware or apply user-specified VRAM/RAM overrides."""
    system = platform.system()
    machine = platform.machine().lower()
    ram_total, ram_avail = _detect_ram_gb()

    if override_ram_gb is not None:
        ram_total = override_ram_gb
        ram_avail = override_ram_gb

    if override_vram_gb is not None:
        gpus = (
            [GPUInfo(name="Custom GPU", vram_total_gb=override_vram_gb, vram_free_gb=override_vram_gb)]
            if override_vram_gb > 0
            else []
        )
        return HardwareProfile(
            os_name=system,
            ram_total_gb=ram_total,
            ram_available_gb=ram_avail,
            gpus=gpus,
            is_unified_memory=False,
        )

    is_apple_silicon = system == "Darwin" and machine in ("arm64", "aarch64")
    gpus = [] if is_apple_silicon else _detect_nvidia_gpus()

    return HardwareProfile(
        os_name=system,
        ram_total_gb=ram_total,
        ram_available_gb=ram_avail,
        gpus=gpus,
        is_unified_memory=is_apple_silicon,
    )
