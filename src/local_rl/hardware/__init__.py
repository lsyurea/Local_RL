"""Hardware profiling, free SLM catalog, and VRAM/KV-cache budgeting."""

from local_rl.hardware.memory_budget import (
    MemoryBudget,
    SLMRecommendation,
    compute_memory_budget,
    estimate_decode_ms_per_token,
    estimate_pcie_swap_ms,
    estimate_prefill_ms,
    kv_bytes_per_token,
    recommend_slms,
)
from local_rl.hardware.profiler import (
    CPUProfile,
    GPUProfile,
    HardwareProfile,
    load_hardware_profile,
    profile_hardware,
    rtx3050_laptop_4gb_preset,
    save_hardware_profile,
)
from local_rl.hardware.slm_catalog import (
    SLM_CATALOG,
    SLMSpec,
    get_slm_spec,
    list_slm_ids,
)

__all__ = [
    "CPUProfile",
    "GPUProfile",
    "HardwareProfile",
    "MemoryBudget",
    "SLMRecommendation",
    "SLM_CATALOG",
    "SLMSpec",
    "compute_memory_budget",
    "estimate_decode_ms_per_token",
    "estimate_pcie_swap_ms",
    "estimate_prefill_ms",
    "get_slm_spec",
    "kv_bytes_per_token",
    "list_slm_ids",
    "load_hardware_profile",
    "profile_hardware",
    "recommend_slms",
    "rtx3050_laptop_4gb_preset",
    "save_hardware_profile",
]
