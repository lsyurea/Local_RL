"""Local_RL: Hardware-optimized on-device SLM inference & small-scale RL environment."""

__version__ = "0.1.0"

from local_rl.hardware.memory_budget import MemoryBudget, compute_memory_budget, recommend_slms
from local_rl.hardware.profiler import HardwareProfile, profile_hardware
from local_rl.hardware.slm_catalog import SLM_CATALOG, SLMSpec, get_slm_spec

__all__ = [
    "__version__",
    "HardwareProfile",
    "MemoryBudget",
    "SLMSpec",
    "SLM_CATALOG",
    "compute_memory_budget",
    "get_slm_spec",
    "profile_hardware",
    "recommend_slms",
]
