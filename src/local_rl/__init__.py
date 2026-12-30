"""Local_RL: Hardware-optimized on-device SLM inference & small-scale RL environment."""

__version__ = "0.1.0"

from local_rl.hardware.memory_budget import MemoryBudget, compute_memory_budget, recommend_slms
from local_rl.hardware.profiler import HardwareProfile, profile_hardware
from local_rl.hardware.slm_catalog import SLM_CATALOG, SLMSpec, get_slm_spec
from local_rl.monitor import DashboardServer, HardwareTelemetryCollector, TelemetrySample

__all__ = [
    "__version__",
    "DashboardServer",
    "HardwareProfile",
    "HardwareTelemetryCollector",
    "MemoryBudget",
    "SLMSpec",
    "SLM_CATALOG",
    "TelemetrySample",
    "compute_memory_budget",
    "get_slm_spec",
    "profile_hardware",
    "recommend_slms",
]
