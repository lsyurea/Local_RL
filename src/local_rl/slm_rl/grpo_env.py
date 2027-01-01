"""GRPO verifiable-reward rollout environment with RadixAttention slot routing & online UCB bandit."""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from local_rl.kv_engine.paged_allocator import PagedKVAllocator, Tier
from local_rl.kv_engine.radix_tree import RadixPrefixTree, chunk_tokens_into_blocks
from local_rl.llama_backend.client import LlamaClientProtocol
from local_rl.slm_rl.tasks import RLTask, verify_response
from local_rl.tracing import PerfettoTraceBuilder, diagnose_bottleneck, percentiles_ms


@dataclass(frozen=True)
class SamplingArm:
    """Discrete inference-time sampling policy arm tuned online via UCB1 bandit."""

    name: str
    temperature: float
    top_p: float
    max_tokens: int


DEFAULT_SAMPLING_ARMS: tuple[SamplingArm, ...] = (
    SamplingArm(name="focused_t035", temperature=0.35, top_p=0.85, max_tokens=128),
    SamplingArm(name="balanced_t065", temperature=0.65, top_p=0.90, max_tokens=160),
    SamplingArm(name="diverse_t095", temperature=0.95, top_p=0.95, max_tokens=192),
)


class SamplingBanditController:
    """Online UCB1 contextual bandit choosing temperature/token budget per task type."""

    def __init__(
        self,
        arms: tuple[SamplingArm, ...] = DEFAULT_SAMPLING_ARMS,
        exploration_c: float = 0.65,
    ) -> None:
        self.arms = arms
        self.exploration_c = exploration_c
        self._counts: dict[str, list[int]] = {}
        self._rewards: dict[str, list[float]] = {}

    def _ensure_ctx(self, context: str) -> None:
        if context not in self._counts:
            self._counts[context] = [0] * len(self.arms)
            self._rewards[context] = [0.0] * len(self.arms)

    def select_arm(self, context: str) -> tuple[int, SamplingArm]:
        self._ensure_ctx(context)
        counts = self._counts[context]
        rewards = self._rewards[context]
        total = sum(counts)
        for idx, c in enumerate(counts):
            if c == 0:
                return idx, self.arms[idx]
        scores = [
            (rewards[i] / counts[i]) + self.exploration_c * math.sqrt(math.log(total + 1.0) / counts[i])
            for i in range(len(self.arms))
        ]
        best_idx = int(np.argmax(scores))
        return best_idx, self.arms[best_idx]

    def update(self, context: str, arm_idx: int, reward: float) -> None:
        self._ensure_ctx(context)
        self._counts[context][arm_idx] += 1
        self._rewards[context][arm_idx] += float(reward)

    def summary(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for ctx, counts in self._counts.items():
            rews = self._rewards[ctx]
            out[ctx] = {
                self.arms[i].name: {
                    "pulls": counts[i],
                    "mean_reward": round(rews[i] / counts[i], 4) if counts[i] > 0 else 0.0,
                }
                for i in range(len(self.arms))
            }
        return out


def compute_grpo_advantages(rewards: list[float], eps: float = 1e-8) -> list[float]:
    """Compute Group Relative Policy Optimization (GRPO) standardized advantages."""
    if not rewards:
        return []
    arr = np.asarray(rewards, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if std < eps:
        return [0.0 for _ in rewards]
    return [round(float((r - mean) / (std + eps)), 5) for r in arr]


@dataclass(frozen=True)
class RolloutSample:
    """Single verified rollout trajectory ready for GRPO training export."""

    task_id: str
    task_type: str
    rollout_idx: int
    arm_name: str
    slot_id: int
    prompt: str
    completion: str
    reward: float
    advantage: float
    exact_match: bool
    reason: str
    prompt_tokens: int
    cached_tokens: int
    predicted_tokens: int
    decode_tok_s: float
    format_reward: float = 0.0
    correctness_reward: float = 0.0
    prompt_ms: float = 0.0
    predicted_ms: float = 0.0
    verify_ms: float = 0.0
    truncated: bool = False


@dataclass(frozen=True)
class GRPOBatchResult:
    """Summary of a full GRPO rollout sweep with MLOps metrics and Perfetto trace."""

    num_tasks: int
    group_size: int
    total_rollouts: int
    mean_reward: float
    pass_at_1: float
    pass_at_g: float
    mean_prefix_cache_ratio: float
    total_cached_tokens: int
    total_prompt_tokens: int
    mean_decode_tok_s: float
    radix_tree_hit_rate: float
    bandit_summary: dict[str, dict[str, Any]]
    samples: list[RolloutSample]
    # Rich MLOps & RL health metrics
    qps: float = 0.0
    useful_rollouts_per_sec: float = 0.0
    zero_variance_group_rate: float = 0.0
    mean_format_reward: float = 0.0
    mean_correctness_reward: float = 0.0
    truncation_rate: float = 0.0
    mean_cot_tokens: float = 0.0
    p95_cot_tokens: float = 0.0
    ttft_p50_ms: float = 0.0
    ttft_p95_ms: float = 0.0
    ttft_p99_ms: float = 0.0
    tpot_mean_ms: float = 0.0
    verify_mean_ms: float = 0.0
    bottleneck_breakdown: dict[str, Any] = field(default_factory=dict)
    perfetto_trace: dict[str, Any] | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "num_tasks": self.num_tasks,
            "group_size": self.group_size,
            "total_rollouts": self.total_rollouts,
            "mean_reward": self.mean_reward,
            "pass_at_1": self.pass_at_1,
            "pass_at_g": self.pass_at_g,
            "mean_prefix_cache_ratio": self.mean_prefix_cache_ratio,
            "total_cached_tokens": self.total_cached_tokens,
            "total_prompt_tokens": self.total_prompt_tokens,
            "mean_decode_tok_s": self.mean_decode_tok_s,
            "radix_tree_hit_rate": self.radix_tree_hit_rate,
            "qps": self.qps,
            "useful_rollouts_per_sec": self.useful_rollouts_per_sec,
            "zero_variance_group_rate": self.zero_variance_group_rate,
            "mean_format_reward": self.mean_format_reward,
            "mean_correctness_reward": self.mean_correctness_reward,
            "truncation_rate": self.truncation_rate,
            "mean_cot_tokens": self.mean_cot_tokens,
            "p95_cot_tokens": self.p95_cot_tokens,
            "ttft_p50_ms": self.ttft_p50_ms,
            "ttft_p95_ms": self.ttft_p95_ms,
            "ttft_p99_ms": self.ttft_p99_ms,
            "tpot_mean_ms": self.tpot_mean_ms,
            "verify_mean_ms": self.verify_mean_ms,
            "bottleneck_breakdown": self.bottleneck_breakdown,
            "bandit_summary": self.bandit_summary,
        }


class GRPORolloutEnv:
    """Runs grouped verifiable-reward SLM rollouts using Radix-guided llama.cpp slot reuse."""

    def __init__(
        self,
        client: LlamaClientProtocol,
        parallel_slots: int = 4,
        gpu_kv_blocks: int = 256,
        block_size: int = 8,
    ) -> None:
        self.client = client
        self.parallel_slots = max(parallel_slots, 1)
        self.block_size = block_size
        self.allocator = PagedKVAllocator(num_gpu_blocks=gpu_kv_blocks, num_cpu_blocks=0, block_size=block_size)
        self.radix = RadixPrefixTree(self.allocator)
        self.bandit = SamplingBanditController()
        self._slot_prefixes: dict[int, list[int]] = {i: [] for i in range(self.parallel_slots)}
        self._step = 0

    @staticmethod
    def _stable_pseudo_token_ids(text: str) -> list[int]:
        """Deterministic lightweight token-ID hash for local Radix prefix indexing."""
        tokens = text.split()
        return [int(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).hexdigest(), 16) for tok in tokens]

    def _select_radix_slot(self, token_ids: list[int]) -> int:
        """Pick the llama-server slot sharing the longest cached token prefix."""
        best_slot = 0
        best_lcp = -1
        for slot_id, cached in self._slot_prefixes.items():
            n = min(len(token_ids), len(cached))
            lcp = 0
            while lcp < n and token_ids[lcp] == cached[lcp]:
                lcp += 1
            if lcp > best_lcp:
                best_lcp = lcp
                best_slot = slot_id
        return best_slot

    def _record_prompt_in_radix(self, token_ids: list[int]) -> None:
        keys = chunk_tokens_into_blocks(token_ids, self.block_size)
        if not keys:
            return
        match = self.radix.match_prefix(keys, step=self._step, promote_cpu=False)
        missing = len(keys) - match.matched_blocks
        if missing <= 0:
            return
        # Pin matched prefix path while reclaiming space for the uncached suffix
        self.radix.lock_node(match.last_node)
        try:
            if self.allocator.free_gpu_blocks < missing:
                self.radix.evict_blocks(
                    missing - self.allocator.free_gpu_blocks,
                    policy="lru",
                    tier=Tier.GPU,
                    current_step=self._step,
                )
            new_bids: list[int] = []
            for _ in range(missing):
                bid = self.allocator.allocate_gpu_block(num_tokens=self.block_size, step=self._step)
                if bid is None:
                    break
                new_bids.append(bid)
            if len(new_bids) == missing:
                all_bids = list(match.gpu_block_ids) + new_bids
                self.radix.insert_prefix(keys, all_bids, step=self._step)
                # Release our temporary creation refs so RadixTree owns the single cached ref
                for bid in new_bids:
                    self.allocator.dec_ref(bid)
            else:
                for bid in new_bids:
                    self.allocator.dec_ref(bid)
        finally:
            self.radix.unlock_node(match.last_node)

    def run_task_group(
        self,
        task: RLTask,
        group_size: int = 4,
        base_seed: int = 100,
        trace: PerfettoTraceBuilder | None = None,
        timeline_cursor_ms: list[float] | None = None,
    ) -> list[RolloutSample]:
        """Run ``G = group_size`` shared-prefix rollouts for one task and compute GRPO advantages."""
        arm_idx, arm = self.bandit.select_arm(task.task_type)
        prompt_ids = self._stable_pseudo_token_ids(task.prompt)
        slot_id = self._select_radix_slot(prompt_ids)
        cursor = timeline_cursor_ms if timeline_cursor_ms is not None else [0.0]

        raw_runs: list[tuple[int, Any, Any, float, bool]] = []
        for g in range(group_size):
            self._step += 1
            t_radix0 = time.perf_counter()
            self._record_prompt_in_radix(prompt_ids)
            radix_ms = max((time.perf_counter() - t_radix0) * 1000.0, 0.15)

            comp = self.client.complete(
                prompt=task.prompt,
                max_tokens=arm.max_tokens,
                temperature=arm.temperature,
                top_p=arm.top_p,
                stop=["</answer>"],
                slot_id=slot_id,
                cache_prompt=True,
                seed=base_seed + g,
            )
            text = comp.text
            if "<answer>" in text and "</answer>" not in text:
                text = text + "</answer>"
            t_ver0 = time.perf_counter()
            ver = verify_response(task, text)
            verify_ms = max((time.perf_counter() - t_ver0) * 1000.0, 0.10)
            truncated = (not comp.stopped_eos) or (comp.predicted_tokens >= arm.max_tokens)

            if trace is not None:
                start_ms = cursor[0]
                trace.add_span(
                    f"radix_{task.task_id}_g{g}",
                    "radix",
                    start_ms,
                    radix_ms,
                    pid=PerfettoTraceBuilder.PID_HOST,
                    tid=PerfettoTraceBuilder.TID_RADIX,
                    args={"slot": comp.slot_id, "cached_tokens": comp.cached_tokens, "prompt_tokens": comp.prompt_tokens},
                )
                t_pre = start_ms + radix_ms
                if comp.prompt_ms > 0.0:
                    trace.add_span(
                        f"prefill_{task.task_id}_g{g}",
                        "prefill",
                        t_pre,
                        comp.prompt_ms,
                        pid=PerfettoTraceBuilder.PID_GPU,
                        tid=PerfettoTraceBuilder.TID_PREFILL,
                        args={"uncached_tokens": max(comp.prompt_tokens - comp.cached_tokens, 0), "cached_tokens": comp.cached_tokens},
                    )
                t_dec = t_pre + comp.prompt_ms
                trace.add_span(
                    f"decode_{task.task_id}_g{g}",
                    "decode",
                    t_dec,
                    max(comp.predicted_ms, 1.0),
                    pid=PerfettoTraceBuilder.PID_GPU,
                    tid=PerfettoTraceBuilder.TID_DECODE,
                    args={"predicted_tokens": comp.predicted_tokens, "tok_s": comp.tokens_per_second, "arm": arm.name},
                )
                t_ver = t_dec + max(comp.predicted_ms, 1.0)
                trace.add_span(
                    f"verify_{task.task_id}_g{g}",
                    "verifier",
                    t_ver,
                    verify_ms,
                    pid=PerfettoTraceBuilder.PID_HOST,
                    tid=PerfettoTraceBuilder.TID_VERIFIER,
                    args={"reward": ver.reward, "exact_match": ver.exact_match, "task_type": task.task_type},
                )
                cursor[0] = t_ver + verify_ms
                trace.add_counter(
                    "GRPO_Prefix_Cache",
                    cursor[0],
                    {"cached_tokens": comp.cached_tokens, "radix_hit_pct": round(self.radix.block_hit_rate * 100.0, 1)},
                )

            self._slot_prefixes[slot_id] = prompt_ids
            raw_runs.append((g, comp, ver, round(verify_ms, 3), truncated))

        rewards = [ver.reward for _, _, ver, _, _ in raw_runs]
        advantages = compute_grpo_advantages(rewards)
        self.bandit.update(task.task_type, arm_idx, float(np.mean(rewards)))

        samples: list[RolloutSample] = []
        for (g, comp, ver, ver_ms, truncated), adv in zip(raw_runs, advantages):
            samples.append(
                RolloutSample(
                    task_id=task.task_id,
                    task_type=task.task_type,
                    rollout_idx=g,
                    arm_name=arm.name,
                    slot_id=comp.slot_id,
                    prompt=task.prompt,
                    completion=comp.text,
                    reward=ver.reward,
                    advantage=adv,
                    exact_match=ver.exact_match,
                    reason=ver.reason,
                    prompt_tokens=comp.prompt_tokens,
                    cached_tokens=comp.cached_tokens,
                    predicted_tokens=comp.predicted_tokens,
                    decode_tok_s=comp.tokens_per_second,
                    format_reward=ver.format_reward,
                    correctness_reward=ver.correctness_reward,
                    prompt_ms=comp.prompt_ms,
                    predicted_ms=comp.predicted_ms,
                    verify_ms=ver_ms,
                    truncated=truncated,
                )
            )
        return samples

    def run_suite(
        self,
        tasks: list[RLTask],
        group_size: int = 4,
        seed: int = 42,
        export_jsonl: str | Path | None = None,
        record_trace: bool = True,
    ) -> GRPOBatchResult:
        """Run GRPO rollouts across a full task suite with MLOps metrics & Perfetto trace."""
        all_samples: list[RolloutSample] = []
        group_passed = 0
        zero_var_groups = 0
        useful_rollouts = 0
        trace = (
            PerfettoTraceBuilder(
                title=f"Local_RL GRPO Rollouts ({len(tasks)} tasks x G={group_size})",
                metadata={"num_tasks": len(tasks), "group_size": group_size, "seed": seed},
            )
            if record_trace
            else None
        )
        cursor_ms = [0.0]

        for idx, task in enumerate(tasks):
            group = self.run_task_group(
                task,
                group_size=group_size,
                base_seed=seed * 100 + idx * 17,
                trace=trace,
                timeline_cursor_ms=cursor_ms,
            )
            all_samples.extend(group)
            if any(s.exact_match for s in group):
                group_passed += 1
            g_rewards = [s.reward for s in group]
            if len(g_rewards) > 1 and float(np.std(g_rewards)) < 1e-6:
                zero_var_groups += 1
            else:
                useful_rollouts += len(group)

        if export_jsonl is not None:
            dest = Path(export_jsonl)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("w", encoding="utf-8") as f:
                for sample in all_samples:
                    f.write(json.dumps(asdict(sample)) + "\n")

        total_prompt = sum(s.prompt_tokens for s in all_samples)
        total_cached = sum(s.cached_tokens for s in all_samples)
        total_prefill_ms = sum(s.prompt_ms for s in all_samples)
        total_decode_ms = sum(s.predicted_ms for s in all_samples)
        total_verify_ms = sum(s.verify_ms for s in all_samples)
        total_time_s = max((total_prefill_ms + total_decode_ms + total_verify_ms) / 1000.0, 1e-6)

        pass_at_1 = float(np.mean([1.0 if s.exact_match else 0.0 for s in all_samples])) if all_samples else 0.0
        pass_at_g = group_passed / max(len(tasks), 1)
        zero_var_rate = zero_var_groups / max(len(tasks), 1)
        mean_rew = float(np.mean([s.reward for s in all_samples])) if all_samples else 0.0
        mean_fmt = float(np.mean([s.format_reward for s in all_samples])) if all_samples else 0.0
        mean_corr = float(np.mean([s.correctness_reward for s in all_samples])) if all_samples else 0.0
        trunc_rate = float(np.mean([1.0 if s.truncated else 0.0 for s in all_samples])) if all_samples else 0.0
        mean_tps = float(np.mean([s.decode_tok_s for s in all_samples])) if all_samples else 0.0

        cot_lengths = [float(s.predicted_tokens) for s in all_samples]
        ttft_pcts = percentiles_ms([s.prompt_ms for s in all_samples])
        tpot_vals = [s.predicted_ms / max(s.predicted_tokens, 1) for s in all_samples]
        tpot_mean = round(float(np.mean(tpot_vals)), 2) if tpot_vals else 0.0
        verify_mean = round(float(np.mean([s.verify_ms for s in all_samples])), 3) if all_samples else 0.0

        bottleneck = diagnose_bottleneck(
            prefill_compute_ms=total_prefill_ms,
            decode_vram_bw_ms=total_decode_ms,
            host_verifier_ms=total_verify_ms,
            prefix_hit_rate=total_cached / max(total_prompt, 1),
            zero_var_group_rate=zero_var_rate,
        )

        return GRPOBatchResult(
            num_tasks=len(tasks),
            group_size=group_size,
            total_rollouts=len(all_samples),
            mean_reward=round(mean_rew, 4),
            pass_at_1=round(pass_at_1, 4),
            pass_at_g=round(pass_at_g, 4),
            mean_prefix_cache_ratio=round(total_cached / max(total_prompt, 1), 4),
            total_cached_tokens=total_cached,
            total_prompt_tokens=total_prompt,
            mean_decode_tok_s=round(mean_tps, 2),
            radix_tree_hit_rate=round(self.radix.block_hit_rate, 4),
            bandit_summary=self.bandit.summary(),
            samples=all_samples,
            qps=round(len(all_samples) / total_time_s, 3),
            useful_rollouts_per_sec=round(useful_rollouts / total_time_s, 3),
            zero_variance_group_rate=round(zero_var_rate, 4),
            mean_format_reward=round(mean_fmt, 4),
            mean_correctness_reward=round(mean_corr, 4),
            truncation_rate=round(trunc_rate, 4),
            mean_cot_tokens=round(float(np.mean(cot_lengths)), 1) if cot_lengths else 0.0,
            p95_cot_tokens=round(float(np.percentile(cot_lengths, 95)), 1) if cot_lengths else 0.0,
            ttft_p50_ms=ttft_pcts["p50"],
            ttft_p95_ms=ttft_pcts["p95"],
            ttft_p99_ms=ttft_pcts["p99"],
            tpot_mean_ms=tpot_mean,
            verify_mean_ms=verify_mean,
            bottleneck_breakdown=bottleneck.to_dict(),
            perfetto_trace=trace.to_dict() if trace is not None else None,
        )
