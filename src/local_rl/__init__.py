"""Local_RL: Hardware-optimized on-device SLM inference & small-scale RL environment."""

__version__ = "0.1.0"

from local_rl.hardware.memory_budget import MemoryBudget, compute_memory_budget, recommend_slms
from local_rl.hardware.profiler import HardwareProfile, profile_hardware
from local_rl.hardware.slm_catalog import SLM_CATALOG, SLMSpec, get_slm_spec
from local_rl.monitor import DashboardServer, HardwareTelemetryCollector, TelemetrySample
from local_rl.tracing import BottleneckBreakdown, PerfettoTraceBuilder, diagnose_bottleneck

__all__ = [
    "__version__",
    "BottleneckBreakdown",
    "DashboardServer",
    "HardwareProfile",
    "HardwareTelemetryCollector",
    "MemoryBudget",
    "PerfettoTraceBuilder",
    "SLMSpec",
    "SLM_CATALOG",
    "TelemetrySample",
    "compute_memory_budget",
    "diagnose_bottleneck",
    "get_slm_spec",
    "profile_hardware",
    "recommend_slms",
]
