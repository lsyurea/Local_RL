"""Tests for hardware profiling, SLM catalog, and VRAM/roofline budgeting."""

from dataclasses import replace
from pathlib import Path

import pytest

from local_rl.hardware.memory_budget import (
    compute_memory_budget,
    estimate_decode_ms_per_token,
    estimate_pcie_swap_ms,
    estimate_prefill_ms,
    kv_bytes_per_token,
    recommend_slms,
)
from local_rl.hardware.profiler import (
    load_hardware_profile,
    rtx3050_laptop_4gb_preset,
    save_hardware_profile,
)
from local_rl.hardware.slm_catalog import get_slm_spec, list_slm_ids


def test_rtx3050_preset_capabilities_and_roundtrip(tmp_path: Path) -> None:
    hw = rtx3050_laptop_4gb_preset()
    assert hw.gpu.supports_bf16 is True
    assert hw.gpu.supports_flash_attention is True
    assert hw.gpu.supports_fp8 is False
    assert hw.gpu.vram_to_pcie_ratio > 20.0

    out = save_hardware_profile(hw, tmp_path / "profile.json")
    loaded = load_hardware_profile(out)
    assert loaded == hw


def test_kv_bytes_per_token_gqa_vs_mha() -> None:
    qwen15 = get_slm_spec("qwen2.5-1.5b")  # 28 layers, 2 kv_heads, 128 head_dim
    smol17 = get_slm_spec("smollm2-1.7b")  # 24 layers, 32 kv_heads, 64 head_dim

    # Qwen2.5-1.5B FP16: 2 * 28 * 2 * 128 * 2 = 28,672 B/tok
    assert kv_bytes_per_token(qwen15, "fp16") == pytest.approx(28672.0)
    assert kv_bytes_per_token(qwen15, "q8_0") < kv_bytes_per_token(qwen15, "fp16")
    assert kv_bytes_per_token(qwen15, "q4_0") < kv_bytes_per_token(qwen15, "q8_0")

    # Full MHA SmolLM2 uses far more KV memory per token than 6:1 GQA Qwen2.5-1.5B
    assert kv_bytes_per_token(smol17, "fp16") > kv_bytes_per_token(qwen15, "fp16") * 6.0


def test_memory_budget_and_recommendations_on_4gb_vram() -> None:
    hw = rtx3050_laptop_4gb_preset()
    qwen15 = get_slm_spec("qwen2.5-1.5b")
    budget = compute_memory_budget(hw, qwen15, weight_quant="Q4_K_M", kv_quant="q8_0", block_size=16)

    assert budget.fits_all_layers_on_gpu is True
    assert budget.kv_budget_vram_mib > 1800.0
    assert budget.max_gpu_kv_tokens > 100_000
    assert budget.est_decode_tok_s > 60.0

    # Ensure tiny 1 GB GPU accurately flags larger models as OOM
    tiny_hw = replace(hw, gpu=replace(hw.gpu, usable_vram_mib=900.0))
    phi4 = get_slm_spec("phi-4-mini")
    tiny_budget = compute_memory_budget(tiny_hw, phi4)
    assert tiny_budget.fits_all_layers_on_gpu is False
    assert tiny_budget.max_gpu_kv_blocks == 0

    recs = recommend_slms(hw)
    assert len(recs) == len(list_slm_ids())
    assert recs[0].score >= recs[-1].score
    assert all(r.recommended_parallel_slots >= 1 for r in recs)


def test_roofline_estimators_monotone() -> None:
    hw = rtx3050_laptop_4gb_preset()
    spec = get_slm_spec("qwen2.5-1.5b")
    assert estimate_prefill_ms(hw, spec, 0) == 0.0
    assert estimate_prefill_ms(hw, spec, 512) > estimate_prefill_ms(hw, spec, 64)
    assert estimate_decode_ms_per_token(hw, spec, active_kv_tokens=4096) > estimate_decode_ms_per_token(
        hw, spec, active_kv_tokens=128
    )
    assert estimate_pcie_swap_ms(hw, 10 * 1024 * 1024, "d2h") > estimate_pcie_swap_ms(hw, 1024 * 1024, "d2h")
