"""Analytical VRAM budget, Paged KV sizing, and roofline latency estimator."""

from __future__ import annotations

from dataclasses import dataclass

from local_rl.hardware.profiler import HardwareProfile
from local_rl.hardware.slm_catalog import SLM_CATALOG, SLMSpec

KV_BYTES_PER_ELEMENT: dict[str, float] = {
    "fp16": 2.0,
    "bf16": 2.0,
    "q8_0": 1.0625,  # 32 elements + fp16 scale = 34 bytes / 32
    "q4_0": 0.5625,  # 32 elements (16B) + fp16 scale (2B) = 18 bytes / 32
}


@dataclass(frozen=True)
class MemoryBudget:
    """Exact GPU/CPU memory breakdown for an SLM on a profiled device."""

    model_id: str
    weight_quant: str
    kv_quant: str
    block_size: int
    usable_vram_mib: float
    compute_scratch_mib: float
    weights_vram_mib: float
    kv_budget_vram_mib: float
    kv_bytes_per_token: float
    kv_bytes_per_block: float
    max_gpu_kv_blocks: int
    max_gpu_kv_tokens: int
    max_cpu_swap_blocks: int
    fits_all_layers_on_gpu: bool
    est_decode_tok_s: float
    est_prefill_tok_s: float
    pcie_swap_ms_per_block: float


@dataclass(frozen=True)
class SLMRecommendation:
    """Ranked hardware-fit recommendation for a free SLM."""

    spec: SLMSpec
    budget: MemoryBudget
    recommended_parallel_slots: int
    recommended_ctx_size: int
    score: float
    rationale: str


def kv_bytes_per_token(spec: SLMSpec, kv_quant: str = "q8_0") -> float:
    """Compute exact KV cache bytes per token across all layers (K and V)."""
    q = kv_quant.lower()
    if q not in KV_BYTES_PER_ELEMENT:
        raise ValueError(f"Unsupported kv_quant '{kv_quant}'. Choose from {sorted(KV_BYTES_PER_ELEMENT)}")
    bpe = KV_BYTES_PER_ELEMENT[q]
    # 2 tensors (Key + Value) * n_layers * n_kv_heads * head_dim * bytes_per_element
    return 2.0 * spec.n_layers * spec.n_kv_heads * spec.head_dim * bpe


def estimate_decode_ms_per_token(
    hardware: HardwareProfile,
    spec: SLMSpec,
    weight_quant: str = "Q4_K_M",
    kv_quant: str = "q8_0",
    active_kv_tokens: int = 1024,
    batch_size: int = 1,
) -> float:
    """Memory-bandwidth roofline decode latency (ms/step) for a batch of tokens."""
    weights_bytes = spec.weights_mib(weight_quant) * 1024.0 * 1024.0
    kv_read_bytes = kv_bytes_per_token(spec, kv_quant) * max(active_kv_tokens, 1) * max(batch_size, 1)
    # Effective memory utilization during autoregressive decode is ~72% of measured D2D peak
    eff_bw_bytes_s = max(hardware.gpu.measured_vram_bw_gbs * 0.72, 1.0) * 1e9
    mem_time_ms = ((weights_bytes + kv_read_bytes) / eff_bw_bytes_s) * 1000.0
    # Kernel launch / WDDM scheduling overhead (~0.45 ms per decode step on Windows)
    launch_overhead_ms = 0.45
    return mem_time_ms + launch_overhead_ms


def estimate_prefill_ms(
    hardware: HardwareProfile,
    spec: SLMSpec,
    num_tokens: int,
    weight_quant: str = "Q4_K_M",
) -> float:
    """Compute-roofline prefill latency (ms) for `num_tokens` uncached prompt tokens."""
    if num_tokens <= 0:
        return 0.0
    # Approximate 2 * params FLOPs per token
    flops = 2.0 * spec.params_b * 1e9 * num_tokens
    # Ampere sm_86 RTX 3050 35W laptop sustained FP16 Tensor Core throughput ~9-11 TFLOPS
    # Scale proportionally by SM count and boost clock for other NVIDIA GPUs
    if hardware.gpu.cuda_available:
        est_tflops = (
            hardware.gpu.sm_count
            * (hardware.gpu.gpu_max_clock_mhz / 1000.0)
            * 0.30
        )
        if hardware.gpu.power_limit_w is not None and hardware.gpu.power_limit_w <= 40.0:
            est_tflops = min(est_tflops, 10.5)
        est_tflops = max(est_tflops, 2.0)
    else:
        est_tflops = 0.35
    compute_ms = (flops / (est_tflops * 1e12)) * 1000.0
    # Add weight streaming floor for tiny prefills
    weights_bytes = spec.weights_mib(weight_quant) * 1024.0 * 1024.0
    eff_bw_bytes_s = max(hardware.gpu.measured_vram_bw_gbs * 0.72, 1.0) * 1e9
    mem_floor_ms = (weights_bytes / eff_bw_bytes_s) * 1000.0
    return max(compute_ms, mem_floor_ms) + 0.5


def estimate_pcie_swap_ms(
    hardware: HardwareProfile,
    bytes_transferred: float,
    direction: str = "d2h",
) -> float:
    """Estimate PCIe pinned transfer latency (ms) between GPU VRAM and host RAM."""
    if bytes_transferred <= 0:
        return 0.0
    bw_gbs = (
        hardware.gpu.measured_pcie_h2d_gbs
        if direction.lower() == "h2d"
        else hardware.gpu.measured_pcie_d2h_gbs
    )
    eff_bytes_s = max(bw_gbs * 0.85, 0.5) * 1e9
    return (bytes_transferred / eff_bytes_s) * 1000.0 + 0.08


def compute_memory_budget(
    hardware: HardwareProfile,
    spec: SLMSpec,
    weight_quant: str = "Q4_K_M",
    kv_quant: str = "q8_0",
    block_size: int = 16,
    compute_scratch_mib: float = 280.0,
) -> MemoryBudget:
    """Compute exact PagedAttention block capacity and roofline speeds for a device+SLM pair."""
    weights_mib = spec.weights_mib(weight_quant)
    usable_vram = hardware.gpu.usable_vram_mib
    kv_budget_mib = usable_vram - weights_mib - compute_scratch_mib
    fits = kv_budget_mib >= 64.0

    b_tok = kv_bytes_per_token(spec, kv_quant)
    b_block = b_tok * block_size
    if fits and b_block > 0:
        max_gpu_blocks = int((kv_budget_mib * 1024.0 * 1024.0) // b_block)
    else:
        max_gpu_blocks = 0

    max_cpu_blocks = (
        int((hardware.recommended_host_kv_swap_mib * 1024.0 * 1024.0) // b_block)
        if b_block > 0
        else 0
    )

    decode_ms = estimate_decode_ms_per_token(
        hardware, spec, weight_quant=weight_quant, kv_quant=kv_quant, active_kv_tokens=512, batch_size=1
    )
    prefill_ms_512 = estimate_prefill_ms(hardware, spec, num_tokens=512, weight_quant=weight_quant)
    swap_ms = estimate_pcie_swap_ms(hardware, b_block, direction="d2h")

    return MemoryBudget(
        model_id=spec.model_id,
        weight_quant=weight_quant,
        kv_quant=kv_quant,
        block_size=block_size,
        usable_vram_mib=round(usable_vram, 1),
        compute_scratch_mib=round(compute_scratch_mib, 1),
        weights_vram_mib=round(weights_mib, 1),
        kv_budget_vram_mib=round(max(kv_budget_mib, 0.0), 1),
        kv_bytes_per_token=round(b_tok, 1),
        kv_bytes_per_block=round(b_block, 1),
        max_gpu_kv_blocks=max_gpu_blocks,
        max_gpu_kv_tokens=max_gpu_blocks * block_size,
        max_cpu_swap_blocks=max_cpu_blocks,
        fits_all_layers_on_gpu=fits,
        est_decode_tok_s=round(1000.0 / max(decode_ms, 1e-3), 1),
        est_prefill_tok_s=round(512.0 / max(prefill_ms_512 / 1000.0, 1e-6), 1),
        pcie_swap_ms_per_block=round(swap_ms, 4),
    )


def recommend_slms(
    hardware: HardwareProfile,
    weight_quant: str = "Q4_K_M",
    kv_quant: str = "q8_0",
    block_size: int = 16,
    target_grpo_group_size: int = 4,
    tokens_per_rollout: int = 512,
) -> list[SLMRecommendation]:
    """Rank free SLMs for small-scale on-device RL rollouts on the profiled GPU."""
    recommendations: list[SLMRecommendation] = []
    min_tokens_needed = target_grpo_group_size * tokens_per_rollout

    for spec in SLM_CATALOG.values():
        budget = compute_memory_budget(
            hardware=hardware,
            spec=spec,
            weight_quant=weight_quant,
            kv_quant=kv_quant,
            block_size=block_size,
        )
        if not budget.fits_all_layers_on_gpu:
            score = 0.0
            slots = 1
            ctx = 1024
            rationale = "Exceeds usable GPU VRAM budget for full GPU offload."
        else:
            # Choose parallel slots & total context safely inside GPU KV token capacity
            safe_tokens = int(budget.max_gpu_kv_tokens * 0.85)
            max_slots = max(1, min(8, safe_tokens // max(tokens_per_rollout, 256)))
            slots = min(max_slots, max(target_grpo_group_size, 1))
            # llama-server -c is TOTAL context across all slots; cap cleanly at 16384 for 4 GB laptops
            raw_ctx = min(safe_tokens, slots * 2048, 16384, spec.max_context)
            ctx = max(1024, (raw_ctx // 512) * 512)

            # Balanced score: reasoning capacity (params), decode speed, and KV concurrency headroom
            capacity_score = min(spec.params_b / 2.0, 1.5) * 30.0
            speed_score = min(budget.est_decode_tok_s / 100.0, 1.5) * 30.0
            kv_headroom_ratio = min(budget.max_gpu_kv_tokens / max(min_tokens_needed, 1), 4.0)
            kv_score = kv_headroom_ratio * 10.0
            gqa_bonus = 6.0 if spec.n_kv_heads <= 2 else (3.0 if spec.n_kv_heads <= 8 else 0.0)
            score = round(capacity_score + speed_score + kv_score + gqa_bonus, 1)

            rationale = (
                f"{budget.kv_budget_vram_mib:.0f} MiB KV pool "
                f"({budget.max_gpu_kv_tokens:,} tok in {kv_quant}), "
                f"~{budget.est_decode_tok_s:.0f} tok/s decode, "
                f"GQA {spec.n_heads}:{spec.n_kv_heads}"
            )

        recommendations.append(
            SLMRecommendation(
                spec=spec,
                budget=budget,
                recommended_parallel_slots=slots,
                recommended_ctx_size=ctx,
                score=score,
                rationale=rationale,
            )
        )

    recommendations.sort(key=lambda r: r.score, reverse=True)
    return recommendations
