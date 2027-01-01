"""Tests for Perfetto trace emission, MLOps latency/QPS metrics, and bottleneck attribution."""

import json
from pathlib import Path

from local_rl.hardware.profiler import rtx3050_laptop_4gb_preset
from local_rl.llama_backend.client import MockLlamaClient
from local_rl.rl_env.agents import RadixLRUPolicy
from local_rl.rl_env.scheduler_env import KVSchedulerConfig, KVSchedulerEnv
from local_rl.slm_rl.grpo_env import GRPORolloutEnv
from local_rl.slm_rl.tasks import generate_task_suite
from local_rl.tracing import PerfettoTraceBuilder, diagnose_bottleneck, percentiles_ms


def test_perfetto_trace_builder_schema_and_save(tmp_path: Path) -> None:
    tb = PerfettoTraceBuilder("test-run", metadata={"gpu": "RTX 3050"})
    tb.add_span("prefill_0", "prefill", 10.0, 4.5, pid=1, tid=1, args={"tokens": 64})
    tb.add_counter("KV_Blocks", 14.5, {"active": 12, "free": 44})

    out = tb.save(tmp_path / "trace.perfetto.json")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["displayTimeUnit"] == "ms"
    assert loaded["otherData"]["gpu"] == "RTX 3050"
    phases = {e["ph"] for e in loaded["traceEvents"]}
    assert {"M", "X", "C"}.issubset(phases)
    spans = [e for e in loaded["traceEvents"] if e["ph"] == "X"]
    assert spans[0]["ts"] == 10000
    assert spans[0]["dur"] == 4500


def test_bottleneck_diagnosis_modes() -> None:
    b_pre = diagnose_bottleneck(decode_vram_bw_ms=100, preemption_penalty_ms=40, preemptions=3)
    assert "Preemption" in b_pre.primary_bottleneck

    b_pcie = diagnose_bottleneck(decode_vram_bw_ms=100, pcie_swap_ms=300)
    assert "PCIe" in b_pcie.primary_bottleneck

    b_dec = diagnose_bottleneck(decode_vram_bw_ms=400, prefill_compute_ms=40, queue_wait_ms=20)
    assert "VRAM-BW" in b_dec.primary_bottleneck

    pcts = percentiles_ms([10.0, 20.0, 30.0, 40.0, 50.0])
    assert pcts["p50"] == 30.0
    assert pcts["p99"] >= pcts["p95"] >= pcts["p50"]


def test_scheduler_and_grpo_emit_mlops_metrics_and_perfetto_traces() -> None:
    env = KVSchedulerEnv(KVSchedulerConfig(gpu_blocks_override=56, cpu_swap_blocks_override=36))
    obs, info = env.reset(seed=7, record_trace=True, trace_title="unit-scheduler")
    pol = RadixLRUPolicy()
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(pol.act(obs, info))
        done = term or trunc

    m = env.get_episode_metrics()
    assert m.qps > 0.0
    assert m.per_req_decode_tok_s > 0.0
    assert m.ttft_p95_ms >= m.ttft_p50_ms
    assert m.itl_p99_ms >= m.itl_p95_ms
    assert "primary_bottleneck" in m.bottleneck_breakdown

    tr = env.get_perfetto_trace()
    assert tr is not None
    assert len([e for e in tr["traceEvents"] if e["ph"] == "X"]) > 20
    assert len([e for e in tr["traceEvents"] if e["ph"] == "C"]) > 10

    # GRPO rollout trace & MLOps fields
    hw = rtx3050_laptop_4gb_preset()
    client = MockLlamaClient(hardware=hw, model_id="qwen2.5-1.5b", num_slots=4, seed=7)
    grpo = GRPORolloutEnv(client=client, parallel_slots=4)
    res = grpo.run_suite(generate_task_suite(num_tasks=6, seed=7), group_size=4, seed=7, record_trace=True)
    assert res.qps > 0.0
    assert 0.0 <= res.zero_variance_group_rate <= 1.0
    assert res.mean_format_reward >= 0.0
    assert res.ttft_p95_ms >= res.ttft_p50_ms
    assert res.perfetto_trace is not None
    assert len([e for e in res.perfetto_trace["traceEvents"] if e["ph"] == "X"]) >= 48
