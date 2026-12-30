"""Zero-dependency NVIDIA CUDA & host memory profiler.

Directly queries NVIDIA's signed CUDA driver library (`nvcuda.dll` on Windows,
`libcuda.so.1` on Linux) via ``ctypes`` to capture:
- Exact GPU architecture, SM count, L2 cache, bus width, and clocks
- Real allocatable CUDA VRAM via ``cuMemGetInfo`` (capturing WDDM/context overhead)
- Measured Device-to-Device (VRAM) bandwidth and Pinned Host<->Device PCIe bandwidth

Falls back gracefully to ``nvidia-smi`` and CPU-only profiles when CUDA is absent.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GPUProfile:
    """Measured or queried NVIDIA GPU hardware specifications."""

    name: str
    vendor: str
    compute_capability: str
    sm_count: int
    total_vram_mib: float
    usable_vram_mib: float
    driver_context_overhead_mib: float
    memory_bus_width_bits: int
    memory_clock_mhz: float
    gpu_max_clock_mhz: float
    l2_cache_mib: float
    shared_mem_per_sm_kib: float
    theoretical_vram_bw_gbs: float
    measured_vram_bw_gbs: float
    measured_pcie_h2d_gbs: float
    measured_pcie_d2h_gbs: float
    power_limit_w: float | None = None
    driver_version: str = "unknown"
    cuda_available: bool = True

    @property
    def supports_bf16(self) -> bool:
        major, _ = self._cc_tuple()
        return major >= 8

    @property
    def supports_fp8(self) -> bool:
        major, minor = self._cc_tuple()
        return (major, minor) >= (8, 9)

    @property
    def supports_flash_attention(self) -> bool:
        major, _ = self._cc_tuple()
        return major >= 7

    @property
    def vram_to_pcie_ratio(self) -> float:
        pcie = max(min(self.measured_pcie_h2d_gbs, self.measured_pcie_d2h_gbs), 0.1)
        return self.measured_vram_bw_gbs / pcie

    def _cc_tuple(self) -> tuple[int, int]:
        try:
            parts = self.compute_capability.split(".")
            return int(parts[0]), int(parts[1])
        except (ValueError, IndexError):
            return (0, 0)


@dataclass(frozen=True)
class CPUProfile:
    """Host CPU and system RAM specifications."""

    name: str
    physical_cores: int
    logical_cores: int
    total_ram_gib: float
    available_ram_gib: float
    os_name: str
    architecture: str


@dataclass(frozen=True)
class HardwareProfile:
    """Complete profiled hardware configuration for on-device inference."""

    timestamp_utc: str
    gpu: GPUProfile
    cpu: CPUProfile
    recommended_host_kv_swap_mib: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HardwareProfile:
        return cls(
            timestamp_utc=str(data["timestamp_utc"]),
            gpu=GPUProfile(**data["gpu"]),
            cpu=CPUProfile(**data["cpu"]),
            recommended_host_kv_swap_mib=float(data["recommended_host_kv_swap_mib"]),
        )


def rtx3050_laptop_4gb_preset() -> HardwareProfile:
    """Measured baseline profile for NVIDIA GeForce RTX 3050 Laptop (4 GB) + Ryzen 7 5800H."""
    return HardwareProfile(
        timestamp_utc="2026-12-30T13:30:00Z",
        gpu=GPUProfile(
            name="NVIDIA GeForce RTX 3050 Laptop GPU",
            vendor="NVIDIA",
            compute_capability="8.6",
            sm_count=16,
            total_vram_mib=4096.0,
            usable_vram_mib=3308.2,
            driver_context_overhead_mib=787.3,
            memory_bus_width_bits=128,
            memory_clock_mhz=5501.0,
            gpu_max_clock_mhz=2100.0,
            l2_cache_mib=1.5,
            shared_mem_per_sm_kib=100.0,
            theoretical_vram_bw_gbs=176.03,
            measured_vram_bw_gbs=166.68,
            measured_pcie_h2d_gbs=6.65,
            measured_pcie_d2h_gbs=6.57,
            power_limit_w=35.0,
            driver_version="621.14",
            cuda_available=True,
        ),
        cpu=CPUProfile(
            name="AMD Ryzen 7 5800H with Radeon Graphics",
            physical_cores=8,
            logical_cores=16,
            total_ram_gib=13.86,
            available_ram_gib=3.93,
            os_name="Windows 11",
            architecture="AMD64",
        ),
        recommended_host_kv_swap_mib=512.0,
    )


def _load_cuda_driver() -> ctypes.CDLL | None:
    candidates = ["nvcuda.dll"] if sys.platform == "win32" else ["libcuda.so.1", "libcuda.so"]
    loader = ctypes.WinDLL if sys.platform == "win32" else ctypes.CDLL
    for lib_name in candidates:
        try:
            return loader(lib_name)
        except OSError:
            continue
    return None


def _query_nvidia_smi_metadata() -> dict[str, Any]:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,compute_cap,driver_version,power.limit,clocks.max.sm",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    line = proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else ""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 7:
        return {}

    def _flt(val: str) -> float | None:
        try:
            return float(val)
        except ValueError:
            return None

    return {
        "name": parts[0],
        "total_vram_mib": _flt(parts[1]),
        "free_vram_mib": _flt(parts[2]),
        "compute_cap": parts[3],
        "driver_version": parts[4],
        "power_limit_w": _flt(parts[5]),
        "max_sm_clock_mhz": _flt(parts[6]),
    }


def _profile_cuda_gpu(run_bandwidth_bench: bool = True, bench_mib: int = 64) -> GPUProfile | None:
    smi = _query_nvidia_smi_metadata()
    nvcuda = _load_cuda_driver()
    if nvcuda is None:
        if not smi:
            return None
        total_vram = smi.get("total_vram_mib") or 4096.0
        free_vram = smi.get("free_vram_mib") or (total_vram * 0.85)
        return GPUProfile(
            name=smi.get("name", "NVIDIA GPU"),
            vendor="NVIDIA",
            compute_capability=str(smi.get("compute_cap", "8.0")),
            sm_count=16,
            total_vram_mib=round(total_vram, 1),
            usable_vram_mib=round(free_vram * 0.85, 1),
            driver_context_overhead_mib=round(total_vram - free_vram * 0.85, 1),
            memory_bus_width_bits=128,
            memory_clock_mhz=5500.0,
            gpu_max_clock_mhz=float(smi.get("max_sm_clock_mhz") or 1800.0),
            l2_cache_mib=1.5,
            shared_mem_per_sm_kib=100.0,
            theoretical_vram_bw_gbs=176.0,
            measured_vram_bw_gbs=150.0,
            measured_pcie_h2d_gbs=6.5,
            measured_pcie_d2h_gbs=6.5,
            power_limit_w=smi.get("power_limit_w"),
            driver_version=str(smi.get("driver_version", "unknown")),
            cuda_available=False,
        )

    if nvcuda.cuInit(0) != 0:
        return None
    dev = ctypes.c_int()
    if nvcuda.cuDeviceGet(ctypes.byref(dev), 0) != 0:
        return None

    name_buf = ctypes.create_string_buffer(256)
    nvcuda.cuDeviceGetName(name_buf, 256, dev)
    gpu_name = name_buf.value.decode("utf-8", errors="replace").strip()

    total_mem = ctypes.c_size_t()
    nvcuda.cuDeviceTotalMem_v2(ctypes.byref(total_mem), dev)
    total_vram_mib = total_mem.value / (1024.0 * 1024.0)

    def _attr(code: int) -> int:
        val = ctypes.c_int()
        rc = nvcuda.cuDeviceGetAttribute(ctypes.byref(val), code, dev)
        return val.value if rc == 0 else 0

    cc_major = _attr(75)
    cc_minor = _attr(76)
    sm_count = max(_attr(16), 1)
    l2_bytes = _attr(38)
    shared_per_mp = _attr(81)
    bus_bits = max(_attr(37), 64)
    mem_clk_khz = max(_attr(36), 1000000)
    gpu_clk_khz = max(_attr(13), 1000000)

    theoretical_bw_gbs = (mem_clk_khz * 1000.0 * 2.0 * (bus_bits / 8.0)) / 1e9

    ctx = ctypes.c_void_p()
    usable_vram_mib = total_vram_mib * 0.80
    measured_d2d = theoretical_bw_gbs * 0.88
    measured_h2d = 6.5
    measured_d2h = 6.5

    if nvcuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0:
        try:
            free_m = ctypes.c_size_t()
            tot_m = ctypes.c_size_t()
            if nvcuda.cuMemGetInfo_v2(ctypes.byref(free_m), ctypes.byref(tot_m)) == 0:
                usable_vram_mib = free_m.value / (1024.0 * 1024.0)

            if run_bandwidth_bench and usable_vram_mib > bench_mib * 3:
                size = bench_mib * 1024 * 1024
                d_a = ctypes.c_uint64()
                d_b = ctypes.c_uint64()
                h_buf = ctypes.c_void_p()
                a_ok = nvcuda.cuMemAlloc_v2(ctypes.byref(d_a), size) == 0
                b_ok = nvcuda.cuMemAlloc_v2(ctypes.byref(d_b), size) == 0
                h_ok = nvcuda.cuMemAllocHost_v2(ctypes.byref(h_buf), size) == 0
                try:
                    if a_ok and b_ok:
                        nvcuda.cuMemsetD8_v2(d_a, 1, size)
                        nvcuda.cuCtxSynchronize()
                        for _ in range(3):
                            nvcuda.cuMemcpyDtoD_v2(d_b, d_a, size)
                        nvcuda.cuCtxSynchronize()
                        t0 = time.perf_counter()
                        iters = 20
                        for _ in range(iters):
                            nvcuda.cuMemcpyDtoD_v2(d_b, d_a, size)
                        nvcuda.cuCtxSynchronize()
                        dt = max(time.perf_counter() - t0, 1e-6)
                        measured_d2d = (2.0 * size * iters) / dt / 1e9

                    if a_ok and h_ok:
                        for _ in range(2):
                            nvcuda.cuMemcpyHtoD_v2(d_a, h_buf, size)
                        nvcuda.cuCtxSynchronize()
                        iters_h = 10
                        t0 = time.perf_counter()
                        for _ in range(iters_h):
                            nvcuda.cuMemcpyHtoD_v2(d_a, h_buf, size)
                        nvcuda.cuCtxSynchronize()
                        dt = max(time.perf_counter() - t0, 1e-6)
                        measured_h2d = (size * iters_h) / dt / 1e9

                        t0 = time.perf_counter()
                        for _ in range(iters_h):
                            nvcuda.cuMemcpyDtoH_v2(h_buf, d_a, size)
                        nvcuda.cuCtxSynchronize()
                        dt = max(time.perf_counter() - t0, 1e-6)
                        measured_d2h = (size * iters_h) / dt / 1e9
                finally:
                    if h_ok:
                        nvcuda.cuMemFreeHost(h_buf)
                    if b_ok:
                        nvcuda.cuMemFree_v2(d_b)
                    if a_ok:
                        nvcuda.cuMemFree_v2(d_a)
        finally:
            nvcuda.cuCtxDestroy_v2(ctx)

    max_clock = float(smi.get("max_sm_clock_mhz") or (gpu_clk_khz / 1000.0))
    return GPUProfile(
        name=gpu_name or str(smi.get("name", "NVIDIA GPU")),
        vendor="NVIDIA",
        compute_capability=f"{cc_major}.{cc_minor}",
        sm_count=sm_count,
        total_vram_mib=round(total_vram_mib, 1),
        usable_vram_mib=round(usable_vram_mib, 1),
        driver_context_overhead_mib=round(max(total_vram_mib - usable_vram_mib, 0.0), 1),
        memory_bus_width_bits=bus_bits,
        memory_clock_mhz=round(mem_clk_khz / 1000.0, 1),
        gpu_max_clock_mhz=round(max_clock, 1),
        l2_cache_mib=round(l2_bytes / (1024.0 * 1024.0), 2),
        shared_mem_per_sm_kib=round(shared_per_mp / 1024.0, 1),
        theoretical_vram_bw_gbs=round(theoretical_bw_gbs, 2),
        measured_vram_bw_gbs=round(measured_d2d, 2),
        measured_pcie_h2d_gbs=round(measured_h2d, 2),
        measured_pcie_d2h_gbs=round(measured_d2h, 2),
        power_limit_w=smi.get("power_limit_w"),
        driver_version=str(smi.get("driver_version", "unknown")),
        cuda_available=True,
    )


def _profile_host_cpu_ram() -> CPUProfile:
    logical = os.cpu_count() or 4
    physical = max(logical // 2, 1)
    total_ram_gib = 8.0
    avail_ram_gib = 4.0
    cpu_name = platform.processor() or "Unknown CPU"

    if sys.platform == "win32":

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

        mem = MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            total_ram_gib = mem.ullTotalPhys / (1024.0**3)
            avail_ram_gib = mem.ullAvailPhys / (1024.0**3)
    else:
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            info: dict[str, int] = {}
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    tokens = v.strip().split()
                    if tokens and tokens[0].isdigit():
                        info[k] = int(tokens[0])
            if "MemTotal" in info:
                total_ram_gib = info["MemTotal"] / (1024.0 * 1024.0)
            if "MemAvailable" in info:
                avail_ram_gib = info["MemAvailable"] / (1024.0 * 1024.0)

    return CPUProfile(
        name=cpu_name,
        physical_cores=physical,
        logical_cores=logical,
        total_ram_gib=round(total_ram_gib, 2),
        available_ram_gib=round(avail_ram_gib, 2),
        os_name=f"{platform.system()} {platform.release()}",
        architecture=platform.machine(),
    )


def profile_hardware(run_bandwidth_bench: bool = True) -> HardwareProfile:
    """Profile the local NVIDIA GPU and host memory, falling back cleanly if no GPU exists."""
    cpu = _profile_host_cpu_ram()
    gpu = _profile_cuda_gpu(run_bandwidth_bench=run_bandwidth_bench)
    if gpu is None:
        gpu = GPUProfile(
            name="CPU-Only Fallback (No CUDA GPU Detected)",
            vendor="CPU",
            compute_capability="0.0",
            sm_count=max(cpu.physical_cores, 1),
            total_vram_mib=round(min(cpu.available_ram_gib * 1024.0 * 0.5, 4096.0), 1),
            usable_vram_mib=round(min(cpu.available_ram_gib * 1024.0 * 0.4, 3072.0), 1),
            driver_context_overhead_mib=256.0,
            memory_bus_width_bits=128,
            memory_clock_mhz=3200.0,
            gpu_max_clock_mhz=3200.0,
            l2_cache_mib=4.0,
            shared_mem_per_sm_kib=64.0,
            theoretical_vram_bw_gbs=40.0,
            measured_vram_bw_gbs=32.0,
            measured_pcie_h2d_gbs=32.0,
            measured_pcie_d2h_gbs=32.0,
            power_limit_w=None,
            driver_version="cpu-only",
            cuda_available=False,
        )

    # Cap host KV swap tightly to protect laptops with limited free RAM
    safe_swap_mib = min(max(cpu.available_ram_gib * 1024.0 * 0.18, 256.0), 2048.0)
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return HardwareProfile(
        timestamp_utc=ts,
        gpu=gpu,
        cpu=cpu,
        recommended_host_kv_swap_mib=round(safe_swap_mib, 1),
    )


def save_hardware_profile(profile: HardwareProfile, path: str | Path) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(profile.to_dict(), indent=2) + "\n", encoding="utf-8")
    return dest


def load_hardware_profile(path: str | Path) -> HardwareProfile:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return HardwareProfile.from_dict(data)
