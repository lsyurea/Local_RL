"""Perfetto-compatible Chrome Trace Event emitter and MLOps bottleneck analyzer.

Emits standard ``traceEvents`` JSON compatible with:
- Official Perfetto UI (https://ui.perfetto.dev — 100% client-side WASM)
- ``chrome://tracing``
- Local_RL Cloud Studio's built-in interactive swimlane viewer
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


def percentiles_ms(values: list[float]) -> dict[str, float]:
    """Return P50, P95, P99, and mean for a list of millisecond measurements."""
    if not values:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "p99": round(float(np.percentile(arr, 99)), 2),
        "mean": round(float(np.mean(arr)), 2),
    }


@dataclass(frozen=True)
class BottleneckBreakdown:
    """Normalized latency attribution across inference & RL execution phases."""

    queue_wait_pct: float
    pcie_swap_pct: float
    prefill_compute_pct: float
    decode_vram_bw_pct: float
    preemption_penalty_pct: float
    host_verifier_pct: float
    primary_bottleneck: str
    recommendation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def diagnose_bottleneck(
    queue_wait_ms: float = 0.0,
    pcie_swap_ms: float = 0.0,
    prefill_compute_ms: float = 0.0,
    decode_vram_bw_ms: float = 0.0,
    preemption_penalty_ms: float = 0.0,
    host_verifier_ms: float = 0.0,
    preemptions: float = 0.0,
    prefix_hit_rate: float = 0.0,
    zero_var_group_rate: float = 0.0,
) -> BottleneckBreakdown:
    """Attribute wall-clock time across stages and generate an actionable MLOps verdict."""
    components = {
        "queue_wait": max(float(queue_wait_ms), 0.0),
        "pcie_swap": max(float(pcie_swap_ms), 0.0),
        "prefill_compute": max(float(prefill_compute_ms), 0.0),
        "decode_vram_bw": max(float(decode_vram_bw_ms), 0.0),
        "preemption_penalty": max(float(preemption_penalty_ms), 0.0),
        "host_verifier": max(float(host_verifier_ms), 0.0),
    }
    total = sum(components.values())
    if total <= 1e-9:
        pcts = {k: 0.0 for k in components}
        primary = "Idle / Insufficient Samples"
        rec = "Run a full evaluation or rollout sweep to measure phase attribution."
    else:
        pcts = {k: round((v / total) * 100.0, 1) for k, v in components.items()}
        dominant = max(components, key=lambda k: components[k])

        if preemptions >= 1.5 or pcts["preemption_penalty"] >= 18.0:
            primary = "KV-Capacity / Preemption Bound"
            rec = (
                "Active decode is exhausting GPU KV blocks and triggering costly preemptions. "
                "Lower KV precision (-ctk q4_0 -ctv q4_0), tighten active-VRAM admission watermark, "
                "or reduce concurrent slots (-np)."
            )
        elif dominant == "queue_wait" and pcts["queue_wait"] >= 30.0:
            primary = "Queue / Concurrency Bound"
            rec = (
                "Requests spend most of their time waiting for a free slot. "
                "Enable continuous batching (--cont-batching), raise -np if KV headroom permits, "
                "or use Radix-first admission to drain prefix-sharing groups faster."
            )
        elif dominant == "pcie_swap" and pcts["pcie_swap"] >= 15.0:
            primary = "PCIe Transfer Bound"
            rec = (
                "GPU<->CPU KV swapping over PCIe (~6.6 GB/s on Gen3 x8) is throttling step latency. "
                "Keep hot GRPO prefixes resident on GPU via Radix eviction or reduce KV quant to q4_0."
            )
        elif dominant == "prefill_compute" and pcts["prefill_compute"] >= 30.0:
            primary = "Prefill Compute Bound"
            rec = (
                f"Uncached prompt prefill dominates latency (current prefix hit {prefix_hit_rate * 100:.1f}%). "
                "Enable --cache-reuse 256 / Radix slot pinning so shared GRPO system+task prompts skip prefill."
            )
        elif dominant == "host_verifier" and pcts["host_verifier"] >= 20.0:
            primary = "Host CPU / Verifier Bound"
            rec = (
                "Python grading, tokenization, or HTTP serialization is stalling the GPU. "
                "Batch verifier checks across threads/processes or pipeline async completions."
            )
        else:
            primary = "VRAM-BW Bound (Decode Healthy)"
            rec = (
                "Execution is cleanly bottlenecked by autoregressive GPU VRAM bandwidth (~166 GB/s on RTX 3050). "
                "To increase tok/s further, use Q4_K_M weights, a smaller GQA student (0.5B-1.5B), or larger parallel batches."
            )

        if zero_var_group_rate >= 0.45:
            rec += (
                f" Note: {zero_var_group_rate * 100:.0f}% of GRPO groups had zero reward variance "
                "(no RL gradient); raise temperature or widen task difficulty."
            )

    return BottleneckBreakdown(
        queue_wait_pct=pcts["queue_wait"],
        pcie_swap_pct=pcts["pcie_swap"],
        prefill_compute_pct=pcts["prefill_compute"],
        decode_vram_bw_pct=pcts["decode_vram_bw"],
        preemption_penalty_pct=pcts["preemption_penalty"],
        host_verifier_pct=pcts["host_verifier"],
        primary_bottleneck=primary,
        recommendation=rec,
    )


class PerfettoTraceBuilder:
    """Builds compact Chrome/Perfetto Trace Event JSON for offline & live inference runs."""

    PID_GPU = 1
    PID_HOST = 2
    PID_COUNTERS = 3

    TID_PREFILL = 1
    TID_DECODE = 2
    TID_PCIE = 3
    TID_PREEMPT = 4
    TID_RADIX = 10
    TID_QUEUE = 11
    TID_VERIFIER = 12

    def __init__(self, title: str, metadata: dict[str, Any] | None = None, max_events: int = 1600) -> None:
        self.title = title
        self.metadata = metadata or {}
        self.max_events = max(int(max_events), 100)
        self._events: list[dict[str, Any]] = []
        self._add_default_metadata()

    def _add_default_metadata(self) -> None:
        proc_names = [
            (self.PID_GPU, "GPU Execution (Paged + Radix)"),
            (self.PID_HOST, "Scheduler, Slots & Verifier"),
            (self.PID_COUNTERS, "Hardware & KV Counters"),
        ]
        for pid, name in proc_names:
            self._events.append(
                {"name": "process_name", "ph": "M", "pid": pid, "args": {"name": name}}
            )
        thread_names = [
            (self.PID_GPU, self.TID_PREFILL, "GPU Prefill (Compute)"),
            (self.PID_GPU, self.TID_DECODE, "GPU Decode (VRAM BW)"),
            (self.PID_GPU, self.TID_PCIE, "PCIe Swap (H2D / D2H)"),
            (self.PID_GPU, self.TID_PREEMPT, "KV Preemption / Eviction"),
            (self.PID_HOST, self.TID_RADIX, "Radix Match & Slot Route"),
            (self.PID_HOST, self.TID_QUEUE, "Waiting Queue"),
            (self.PID_HOST, self.TID_VERIFIER, "Verifiable Reward Grader"),
        ]
        for pid, tid, name in thread_names:
            self._events.append(
                {"name": "thread_name", "ph": "M", "pid": pid, "tid": tid, "args": {"name": name}}
            )

    def add_span(
        self,
        name: str,
        cat: str,
        start_ms: float,
        dur_ms: float,
        pid: int,
        tid: int,
        args: dict[str, Any] | None = None,
    ) -> None:
        if len(self._events) >= self.max_events:
            return
        ts_us = max(int(round(start_ms * 1000.0)), 0)
        dur_us = max(int(round(dur_ms * 1000.0)), 1)
        ev: dict[str, Any] = {
            "name": name,
            "cat": cat,
            "ph": "X",
            "ts": ts_us,
            "dur": dur_us,
            "pid": pid,
            "tid": tid,
        }
        if args:
            ev["args"] = args
        self._events.append(ev)

    def add_counter(
        self,
        name: str,
        ts_ms: float,
        values: dict[str, float | int],
        pid: int = PID_COUNTERS,
    ) -> None:
        if len(self._events) >= self.max_events:
            return
        self._events.append(
            {
                "name": name,
                "cat": "counter",
                "ph": "C",
                "ts": max(int(round(ts_ms * 1000.0)), 0),
                "pid": pid,
                "args": values,
            }
        )

    @property
    def num_events(self) -> int:
        return len(self._events)

    def to_dict(self) -> dict[str, Any]:
        return {
            "displayTimeUnit": "ms",
            "otherData": {
                "title": self.title,
                "generator": "Local_RL PerfettoTraceBuilder",
                **self.metadata,
            },
            "traceEvents": self._events,
        }

    def save(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(self.to_dict(), separators=(",", ":")), encoding="utf-8")
        return dest
