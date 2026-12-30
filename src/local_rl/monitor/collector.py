"""Real-time zero-dependency hardware telemetry collector (NVML, CPU, RAM/VRAM/HBM, PCIe, llama-server).

Polls NVIDIA's signed NVML driver directly via ``ctypes`` (sub-millisecond overhead,
no subprocess spawning on every tick) with graceful fallback to ``nvidia-smi`` and
CPU-only or synthetic demo mode. Also exports Prometheus text metrics.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def infer_gpu_memory_type(gpu_name: str) -> str:
    """Infer VRAM/HBM memory technology label from GPU product name."""
    u = gpu_name.upper()
    if any(tag in u for tag in ("B200", "B100", "GB200", "H200")):
        return "HBM3e"
    if any(tag in u for tag in ("H100", "H800", "MI300", "MI325")):
        return "HBM3"
    if any(tag in u for tag in ("A100", "A800", "MI250", "MI210")):
        return "HBM2e"
    if any(tag in u for tag in ("V100", "TITAN V", "P100")):
        return "HBM2"
    if any(tag in u for tag in ("RTX 5090", "RTX 5080", "RTX 5070", "RTX 5060")):
        return "GDDR7"
    if any(tag in u for tag in ("3090", "3080", "3070 TI", "4090", "4080", "4070")):
        return "GDDR6X"
    if any(tag in u for tag in ("RTX", "GTX 16", "L40", "L4", "A10", "A40", "T4")):
        return "GDDR6"
    return "VRAM/HBM"


@dataclass(frozen=True)
class TelemetrySample:
    """Single point-in-time hardware and inference telemetry snapshot."""

    timestamp: float
    gpu_available: bool
    gpu_name: str
    memory_type: str
    gpu_util_pct: float
    gpu_mem_ctrl_util_pct: float
    vram_used_mib: float
    vram_free_mib: float
    vram_total_mib: float
    vram_util_pct: float
    gpu_temp_c: float
    gpu_power_w: float
    gpu_power_limit_w: float
    gpu_sm_clock_mhz: float
    gpu_mem_clock_mhz: float
    pcie_tx_mbs: float
    pcie_rx_mbs: float
    cpu_util_pct: float
    cpu_cores_physical: int
    cpu_cores_logical: int
    ram_used_gib: float
    ram_available_gib: float
    ram_total_gib: float
    ram_util_pct: float
    gpu_processes: list[dict[str, Any]] = field(default_factory=list)
    llama_online: bool = False
    llama_slots_total: int = 0
    llama_slots_busy: int = 0
    llama_cached_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _NVMLUtilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _NVMLMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NVMLProcessInfo(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    ]


class _NVMLReader:
    """Thin ctypes wrapper around NVIDIA NVML (`nvml.dll` / `libnvidia-ml.so.1`)."""

    def __init__(self, device_index: int = 0) -> None:
        self._lib: ctypes.CDLL | None = None
        self._handle = ctypes.c_void_p()
        self.gpu_name = "NVIDIA GPU"
        self.memory_type = "VRAM/HBM"
        self.available = False

        candidates = ["nvml.dll"] if sys.platform == "win32" else ["libnvidia-ml.so.1", "libnvidia-ml.so"]
        loader = ctypes.WinDLL if sys.platform == "win32" else ctypes.CDLL
        for lib_name in candidates:
            try:
                lib = loader(lib_name)
                if lib.nvmlInit_v2() == 0:
                    h = ctypes.c_void_p()
                    if lib.nvmlDeviceGetHandleByIndex_v2(device_index, ctypes.byref(h)) == 0:
                        self._lib = lib
                        self._handle = h
                        buf = ctypes.create_string_buffer(128)
                        if lib.nvmlDeviceGetName(h, buf, 128) == 0:
                            self.gpu_name = buf.value.decode("utf-8", errors="replace").strip()
                        self.memory_type = infer_gpu_memory_type(self.gpu_name)
                        self.available = True
                        break
                    lib.nvmlShutdown()
            except (OSError, AttributeError):
                continue

    def close(self) -> None:
        if self._lib is not None:
            try:
                self._lib.nvmlShutdown()
            except Exception:
                pass
            self._lib = None
            self.available = False

    def read(self) -> dict[str, Any] | None:
        if not self.available or self._lib is None:
            return None
        lib = self._lib
        h = self._handle

        util = _NVMLUtilization()
        gpu_pct = 0.0
        mem_ctrl_pct = 0.0
        if lib.nvmlDeviceGetUtilizationRates(h, ctypes.byref(util)) == 0:
            gpu_pct = float(util.gpu)
            mem_ctrl_pct = float(util.memory)

        mem = _NVMLMemory()
        v_tot = v_used = v_free = 0.0
        if lib.nvmlDeviceGetMemoryInfo(h, ctypes.byref(mem)) == 0:
            v_tot = mem.total / (1024.0 * 1024.0)
            v_used = mem.used / (1024.0 * 1024.0)
            v_free = mem.free / (1024.0 * 1024.0)

        temp = ctypes.c_uint(0)
        temp_c = float(temp.value) if lib.nvmlDeviceGetTemperature(h, 0, ctypes.byref(temp)) == 0 else 0.0

        pwr = ctypes.c_uint(0)
        power_w = (pwr.value / 1000.0) if lib.nvmlDeviceGetPowerUsage(h, ctypes.byref(pwr)) == 0 else 0.0

        plim = ctypes.c_uint(0)
        power_lim_w = 0.0
        if hasattr(lib, "nvmlDeviceGetEnforcedPowerLimit"):
            if lib.nvmlDeviceGetEnforcedPowerLimit(h, ctypes.byref(plim)) == 0:
                power_lim_w = plim.value / 1000.0
        if power_lim_w <= 0.0 and hasattr(lib, "nvmlDeviceGetPowerManagementLimit"):
            if lib.nvmlDeviceGetPowerManagementLimit(h, ctypes.byref(plim)) == 0:
                power_lim_w = plim.value / 1000.0

        sm_clk = ctypes.c_uint(0)
        mem_clk = ctypes.c_uint(0)
        sm_mhz = float(sm_clk.value) if lib.nvmlDeviceGetClockInfo(h, 1, ctypes.byref(sm_clk)) == 0 else 0.0
        mem_mhz = float(mem_clk.value) if lib.nvmlDeviceGetClockInfo(h, 2, ctypes.byref(mem_clk)) == 0 else 0.0

        tx = ctypes.c_uint(0)
        rx = ctypes.c_uint(0)
        tx_mbs = (tx.value / 1024.0) if lib.nvmlDeviceGetPcieThroughput(h, 0, ctypes.byref(tx)) == 0 else 0.0
        rx_mbs = (rx.value / 1024.0) if lib.nvmlDeviceGetPcieThroughput(h, 1, ctypes.byref(rx)) == 0 else 0.0

        procs = self._read_processes()
        return {
            "gpu_available": True,
            "gpu_name": self.gpu_name,
            "memory_type": self.memory_type,
            "gpu_util_pct": round(gpu_pct, 1),
            "gpu_mem_ctrl_util_pct": round(mem_ctrl_pct, 1),
            "vram_used_mib": round(v_used, 1),
            "vram_free_mib": round(v_free, 1),
            "vram_total_mib": round(v_tot, 1),
            "vram_util_pct": round((v_used / v_tot * 100.0) if v_tot > 0 else 0.0, 1),
            "gpu_temp_c": round(temp_c, 1),
            "gpu_power_w": round(power_w, 2),
            "gpu_power_limit_w": round(power_lim_w, 1),
            "gpu_sm_clock_mhz": round(sm_mhz, 0),
            "gpu_mem_clock_mhz": round(mem_mhz, 0),
            "pcie_tx_mbs": round(tx_mbs, 2),
            "pcie_rx_mbs": round(rx_mbs, 2),
            "gpu_processes": procs,
        }

    def _read_processes(self) -> list[dict[str, Any]]:
        if self._lib is None or not hasattr(self._lib, "nvmlDeviceGetComputeRunningProcesses_v3"):
            return []
        count = ctypes.c_uint(16)
        arr = (_NVMLProcessInfo * 16)()
        rc = self._lib.nvmlDeviceGetComputeRunningProcesses_v3(self._handle, ctypes.byref(count), arr)
        if rc != 0:
            return []
        out: list[dict[str, Any]] = []
        name_buf = ctypes.create_string_buffer(256)
        for i in range(min(count.value, 16)):
            pid = int(arr[i].pid)
            used_mib = round(arr[i].usedGpuMemory / (1024.0 * 1024.0), 1)
            proc_name = f"pid:{pid}"
            if hasattr(self._lib, "nvmlSystemGetProcessName"):
                if self._lib.nvmlSystemGetProcessName(pid, name_buf, 256) == 0:
                    raw = name_buf.value.decode("utf-8", errors="replace").strip()
                    if raw:
                        proc_name = Path(raw).name
            out.append({"pid": pid, "name": proc_name, "vram_mib": used_mib})
        return out


class _HostStatsReader:
    """Zero-dependency OS CPU utilization & host RAM reader (Windows & Linux)."""

    def __init__(self) -> None:
        self.logical_cores = os.cpu_count() or 4
        self.physical_cores = max(self.logical_cores // 2, 1)
        self._prev_cpu: tuple[int, int] | None = None
        # Prime baseline CPU counters
        self._read_raw_cpu_ticks()

    def _read_raw_cpu_ticks(self) -> tuple[int, int] | None:
        if sys.platform == "win32":

            class _FILETIME(ctypes.Structure):
                _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]

            idle, kernel, user = _FILETIME(), _FILETIME(), _FILETIME()
            if not ctypes.windll.kernel32.GetSystemTimes(
                ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
            ):
                return None

            def _u64(ft: _FILETIME) -> int:
                return (ft.dwHighDateTime << 32) | ft.dwLowDateTime

            idle_t = _u64(idle)
            # On Windows, kernel time includes idle time
            total_t = _u64(kernel) + _u64(user)
            return idle_t, total_t

        stat_path = Path("/proc/stat")
        if stat_path.exists():
            first = stat_path.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
            parts = [int(x) for x in first.split()[1:] if x.isdigit()]
            if len(parts) >= 4:
                idle_t = parts[3] + (parts[4] if len(parts) > 4 else 0)
                total_t = sum(parts)
                return idle_t, total_t
        return None

    def read_cpu_pct(self) -> float:
        curr = self._read_raw_cpu_ticks()
        if curr is None:
            return 0.0
        if self._prev_cpu is None:
            self._prev_cpu = curr
            return 0.0
        d_idle = curr[0] - self._prev_cpu[0]
        d_total = curr[1] - self._prev_cpu[1]
        self._prev_cpu = curr
        if d_total <= 0:
            return 0.0
        pct = 100.0 * (1.0 - (d_idle / d_total))
        return round(max(0.0, min(100.0, pct)), 1)

    def read_ram(self) -> tuple[float, float, float, float]:
        """Return ``(used_gib, avail_gib, total_gib, util_pct)``."""
        total_gib = 8.0
        avail_gib = 4.0

        if sys.platform == "win32":

            class _MEMORYSTATUSEX(ctypes.Structure):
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

            mem = _MEMORYSTATUSEX()
            mem.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
                total_gib = mem.ullTotalPhys / (1024.0**3)
                avail_gib = mem.ullAvailPhys / (1024.0**3)
        else:
            meminfo = Path("/proc/meminfo")
            if meminfo.exists():
                vals: dict[str, int] = {}
                for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if ":" in line:
                        k, v = line.split(":", 1)
                        toks = v.strip().split()
                        if toks and toks[0].isdigit():
                            vals[k] = int(toks[0])
                if "MemTotal" in vals:
                    total_gib = vals["MemTotal"] / (1024.0 * 1024.0)
                if "MemAvailable" in vals:
                    avail_gib = vals["MemAvailable"] / (1024.0 * 1024.0)

        used_gib = max(total_gib - avail_gib, 0.0)
        util_pct = (used_gib / total_gib * 100.0) if total_gib > 0 else 0.0
        return round(used_gib, 2), round(avail_gib, 2), round(total_gib, 2), round(util_pct, 1)


def _fallback_nvidia_smi_read() -> dict[str, Any] | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.free,memory.total,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = proc.stdout.strip().splitlines()
    if not lines:
        return None
    parts = [p.strip() for p in lines[0].split(",")]
    if len(parts) < 11:
        return None

    def _f(val: str) -> float:
        try:
            return float(val)
        except ValueError:
            return 0.0

    name = parts[0]
    v_used = _f(parts[3])
    v_free = _f(parts[4])
    v_tot = _f(parts[5])
    return {
        "gpu_available": True,
        "gpu_name": name,
        "memory_type": infer_gpu_memory_type(name),
        "gpu_util_pct": round(_f(parts[1]), 1),
        "gpu_mem_ctrl_util_pct": round(_f(parts[2]), 1),
        "vram_used_mib": round(v_used, 1),
        "vram_free_mib": round(v_free, 1),
        "vram_total_mib": round(v_tot, 1),
        "vram_util_pct": round((v_used / v_tot * 100.0) if v_tot > 0 else 0.0, 1),
        "gpu_temp_c": round(_f(parts[6]), 1),
        "gpu_power_w": round(_f(parts[7]), 2),
        "gpu_power_limit_w": round(_f(parts[8]), 1),
        "gpu_sm_clock_mhz": round(_f(parts[9]), 0),
        "gpu_mem_clock_mhz": round(_f(parts[10]), 0),
        "pcie_tx_mbs": 0.0,
        "pcie_rx_mbs": 0.0,
        "gpu_processes": [],
    }


def _poll_llama_slots(llama_url: str | None) -> tuple[bool, int, int, int]:
    """Quick non-blocking check of llama-server /slots endpoint."""
    if not llama_url:
        return False, 0, 0, 0
    url = f"{llama_url.rstrip('/')}/slots"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=0.35) as resp:
            slots = json.loads(resp.read().decode("utf-8"))
        if not isinstance(slots, list):
            return True, 0, 0, 0
        busy = sum(1 for s in slots if bool(s.get("is_processing", s.get("state", 0) != 0)))
        cached = sum(int(s.get("n_past", s.get("next_token", [{}])[0].get("n_decoded", 0) if isinstance(s.get("next_token"), list) and s.get("next_token") else 0)) for s in slots)
        return True, len(slots), busy, cached
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return False, 0, 0, 0


class HardwareTelemetryCollector:
    """Thread-safe rolling hardware & llama-server telemetry sampler."""

    def __init__(
        self,
        interval_s: float = 1.0,
        max_history: int = 3600,
        llama_url: str | None = "http://127.0.0.1:8080",
        demo_mode: bool = False,
        log_jsonl: str | Path | None = None,
    ) -> None:
        self.interval_s = max(float(interval_s), 0.2)
        self.max_history = max(int(max_history), 30)
        self.llama_url = llama_url
        self.demo_mode = demo_mode
        self.log_jsonl = Path(log_jsonl) if log_jsonl else None

        self._nvml = None if demo_mode else _NVMLReader()
        self._host = _HostStatsReader()
        self._history: deque[TelemetrySample] = deque(maxlen=self.max_history)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._demo_tick = 0

    def sample_once(self) -> TelemetrySample:
        """Collect one live telemetry sample and append it to the rolling history."""
        now = time.time()
        if self.demo_mode:
            sample = self._generate_demo_sample(now)
        else:
            gpu = self._nvml.read() if (self._nvml and self._nvml.available) else _fallback_nvidia_smi_read()
            cpu_pct = self._host.read_cpu_pct()
            ram_used, ram_avail, ram_tot, ram_pct = self._host.read_ram()
            llama_up, slots_tot, slots_busy, cached_toks = _poll_llama_slots(self.llama_url)

            if gpu is None:
                gpu = {
                    "gpu_available": False,
                    "gpu_name": "No NVIDIA GPU Detected (CPU Mode)",
                    "memory_type": "System RAM",
                    "gpu_util_pct": 0.0,
                    "gpu_mem_ctrl_util_pct": 0.0,
                    "vram_used_mib": 0.0,
                    "vram_free_mib": 0.0,
                    "vram_total_mib": 0.0,
                    "vram_util_pct": 0.0,
                    "gpu_temp_c": 0.0,
                    "gpu_power_w": 0.0,
                    "gpu_power_limit_w": 0.0,
                    "gpu_sm_clock_mhz": 0.0,
                    "gpu_mem_clock_mhz": 0.0,
                    "pcie_tx_mbs": 0.0,
                    "pcie_rx_mbs": 0.0,
                    "gpu_processes": [],
                }

            sample = TelemetrySample(
                timestamp=round(now, 3),
                gpu_available=bool(gpu["gpu_available"]),
                gpu_name=str(gpu["gpu_name"]),
                memory_type=str(gpu["memory_type"]),
                gpu_util_pct=float(gpu["gpu_util_pct"]),
                gpu_mem_ctrl_util_pct=float(gpu["gpu_mem_ctrl_util_pct"]),
                vram_used_mib=float(gpu["vram_used_mib"]),
                vram_free_mib=float(gpu["vram_free_mib"]),
                vram_total_mib=float(gpu["vram_total_mib"]),
                vram_util_pct=float(gpu["vram_util_pct"]),
                gpu_temp_c=float(gpu["gpu_temp_c"]),
                gpu_power_w=float(gpu["gpu_power_w"]),
                gpu_power_limit_w=float(gpu["gpu_power_limit_w"]),
                gpu_sm_clock_mhz=float(gpu["gpu_sm_clock_mhz"]),
                gpu_mem_clock_mhz=float(gpu["gpu_mem_clock_mhz"]),
                pcie_tx_mbs=float(gpu["pcie_tx_mbs"]),
                pcie_rx_mbs=float(gpu["pcie_rx_mbs"]),
                cpu_util_pct=cpu_pct,
                cpu_cores_physical=self._host.physical_cores,
                cpu_cores_logical=self._host.logical_cores,
                ram_used_gib=ram_used,
                ram_available_gib=ram_avail,
                ram_total_gib=ram_tot,
                ram_util_pct=ram_pct,
                gpu_processes=list(gpu["gpu_processes"]),
                llama_online=llama_up,
                llama_slots_total=slots_tot,
                llama_slots_busy=slots_busy,
                llama_cached_tokens=cached_toks,
            )

        with self._lock:
            self._history.append(sample)

        if self.log_jsonl is not None:
            self.log_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with self.log_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(sample.to_dict()) + "\n")

        return sample

    def _generate_demo_sample(self, now: float) -> TelemetrySample:
        t = self._demo_tick * 0.35
        self._demo_tick += 1
        gpu_pct = round(55.0 + 30.0 * math.sin(t) + 8.0 * math.cos(t * 2.3), 1)
        mem_ctrl = round(42.0 + 25.0 * math.sin(t * 0.9), 1)
        vram_tot = 4096.0
        vram_used = round(2350.0 + 620.0 * (0.5 + 0.5 * math.sin(t * 0.45)), 1)
        cpu_pct = round(24.0 + 18.0 * math.cos(t * 0.7), 1)
        ram_tot = 13.86
        ram_used = round(9.8 + 0.6 * math.sin(t * 0.3), 2)
        return TelemetrySample(
            timestamp=round(now, 3),
            gpu_available=True,
            gpu_name="NVIDIA GeForce RTX 3050 Laptop GPU (Demo)",
            memory_type="GDDR6",
            gpu_util_pct=max(0.0, min(100.0, gpu_pct)),
            gpu_mem_ctrl_util_pct=max(0.0, min(100.0, mem_ctrl)),
            vram_used_mib=vram_used,
            vram_free_mib=round(vram_tot - vram_used, 1),
            vram_total_mib=vram_tot,
            vram_util_pct=round(vram_used / vram_tot * 100.0, 1),
            gpu_temp_c=round(56.0 + 9.0 * (gpu_pct / 100.0), 1),
            gpu_power_w=round(14.0 + 19.5 * (gpu_pct / 100.0), 2),
            gpu_power_limit_w=35.0,
            gpu_sm_clock_mhz=round(1200.0 + 750.0 * (gpu_pct / 100.0), 0),
            gpu_mem_clock_mhz=5501.0,
            pcie_tx_mbs=round(max(0.0, 180.0 * math.sin(t * 1.4)), 2),
            pcie_rx_mbs=round(max(0.0, 240.0 * math.cos(t * 1.1)), 2),
            cpu_util_pct=max(0.0, min(100.0, cpu_pct)),
            cpu_cores_physical=8,
            cpu_cores_logical=16,
            ram_used_gib=ram_used,
            ram_available_gib=round(ram_tot - ram_used, 2),
            ram_total_gib=ram_tot,
            ram_util_pct=round(ram_used / ram_tot * 100.0, 1),
            gpu_processes=[{"pid": 4242, "name": "llama-server.exe", "vram_mib": round(vram_used - 131.0, 1)}],
            llama_online=True,
            llama_slots_total=4,
            llama_slots_busy=3,
            llama_cached_tokens=3420,
        )

    def start(self) -> None:
        """Start background sampling thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self.sample_once()

        def _loop() -> None:
            while not self._stop_event.wait(self.interval_s):
                self.sample_once()

        self._thread = threading.Thread(target=_loop, name="local-rl-telemetry", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._nvml is not None:
            self._nvml.close()

    def latest(self) -> TelemetrySample:
        with self._lock:
            if self._history:
                return self._history[-1]
        return self.sample_once()

    def history(self, window_s: float | None = None) -> list[TelemetrySample]:
        with self._lock:
            items = list(self._history)
        if window_s is None or window_s <= 0 or not items:
            return items
        cutoff = items[-1].timestamp - window_s
        return [s for s in items if s.timestamp >= cutoff]


def format_prometheus_metrics(sample: TelemetrySample) -> str:
    """Render a TelemetrySample in standard Prometheus exposition text format."""
    gpu_label = sample.gpu_name.replace("\\", "\\\\").replace('"', '\\"')
    mem_label = sample.memory_type.replace('"', '\\"')
    lbl = f'gpu="{gpu_label}",memory_type="{mem_label}"'
    lines = [
        "# HELP local_rl_gpu_utilization_percent GPU compute core utilization percentage.",
        "# TYPE local_rl_gpu_utilization_percent gauge",
        f"local_rl_gpu_utilization_percent{{{lbl}}} {sample.gpu_util_pct}",
        "# HELP local_rl_gpu_memory_controller_utilization_percent GPU memory bandwidth controller utilization percentage.",
        "# TYPE local_rl_gpu_memory_controller_utilization_percent gauge",
        f"local_rl_gpu_memory_controller_utilization_percent{{{lbl}}} {sample.gpu_mem_ctrl_util_pct}",
        "# HELP local_rl_gpu_memory_used_bytes GPU VRAM/HBM memory currently used in bytes.",
        "# TYPE local_rl_gpu_memory_used_bytes gauge",
        f"local_rl_gpu_memory_used_bytes{{{lbl}}} {int(sample.vram_used_mib * 1024 * 1024)}",
        "# HELP local_rl_gpu_memory_total_bytes GPU VRAM/HBM total memory in bytes.",
        "# TYPE local_rl_gpu_memory_total_bytes gauge",
        f"local_rl_gpu_memory_total_bytes{{{lbl}}} {int(sample.vram_total_mib * 1024 * 1024)}",
        "# HELP local_rl_gpu_memory_utilization_percent GPU VRAM/HBM capacity utilization percentage.",
        "# TYPE local_rl_gpu_memory_utilization_percent gauge",
        f"local_rl_gpu_memory_utilization_percent{{{lbl}}} {sample.vram_util_pct}",
        "# HELP local_rl_gpu_temperature_celsius GPU die temperature in Celsius.",
        "# TYPE local_rl_gpu_temperature_celsius gauge",
        f"local_rl_gpu_temperature_celsius{{{lbl}}} {sample.gpu_temp_c}",
        "# HELP local_rl_gpu_power_watts Instantaneous GPU power draw in watts.",
        "# TYPE local_rl_gpu_power_watts gauge",
        f"local_rl_gpu_power_watts{{{lbl}}} {sample.gpu_power_w}",
        "# HELP local_rl_gpu_power_limit_watts Enforced GPU power cap in watts.",
        "# TYPE local_rl_gpu_power_limit_watts gauge",
        f"local_rl_gpu_power_limit_watts{{{lbl}}} {sample.gpu_power_limit_w}",
        "# HELP local_rl_gpu_sm_clock_mhz Active GPU SM clock frequency in MHz.",
        "# TYPE local_rl_gpu_sm_clock_mhz gauge",
        f"local_rl_gpu_sm_clock_mhz{{{lbl}}} {sample.gpu_sm_clock_mhz}",
        "# HELP local_rl_gpu_mem_clock_mhz Active GPU memory clock frequency in MHz.",
        "# TYPE local_rl_gpu_mem_clock_mhz gauge",
        f"local_rl_gpu_mem_clock_mhz{{{lbl}}} {sample.gpu_mem_clock_mhz}",
        "# HELP local_rl_gpu_pcie_tx_bytes_per_second PCIe transmit throughput (GPU to Host D2H).",
        "# TYPE local_rl_gpu_pcie_tx_bytes_per_second gauge",
        f"local_rl_gpu_pcie_tx_bytes_per_second{{{lbl}}} {int(sample.pcie_tx_mbs * 1024 * 1024)}",
        "# HELP local_rl_gpu_pcie_rx_bytes_per_second PCIe receive throughput (Host to GPU H2D).",
        "# TYPE local_rl_gpu_pcie_rx_bytes_per_second gauge",
        f"local_rl_gpu_pcie_rx_bytes_per_second{{{lbl}}} {int(sample.pcie_rx_mbs * 1024 * 1024)}",
        "# HELP local_rl_cpu_utilization_percent Host CPU utilization percentage.",
        "# TYPE local_rl_cpu_utilization_percent gauge",
        f"local_rl_cpu_utilization_percent {sample.cpu_util_pct}",
        "# HELP local_rl_host_ram_used_bytes Host system RAM currently used in bytes.",
        "# TYPE local_rl_host_ram_used_bytes gauge",
        f"local_rl_host_ram_used_bytes {int(sample.ram_used_gib * (1024**3))}",
        "# HELP local_rl_host_ram_total_bytes Host system RAM total capacity in bytes.",
        "# TYPE local_rl_host_ram_total_bytes gauge",
        f"local_rl_host_ram_total_bytes {int(sample.ram_total_gib * (1024**3))}",
        "# HELP local_rl_llama_server_up Whether local llama-server is reachable (1=up, 0=down).",
        "# TYPE local_rl_llama_server_up gauge",
        f"local_rl_llama_server_up {1 if sample.llama_online else 0}",
        "# HELP local_rl_llama_slots_busy Number of currently active llama-server KV slots.",
        "# TYPE local_rl_llama_slots_busy gauge",
        f"local_rl_llama_slots_busy {sample.llama_slots_busy}",
    ]
    return "\n".join(lines) + "\n"
