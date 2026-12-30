"""Gymnasium-compatible Systems-RL environment for PagedAttention + RadixAttention scheduling.

Simulates an on-device SLM inference server constrained by the exact measured
hardware budget (VRAM blocks, VRAM decode bandwidth, SM prefill compute, and
PCIe Gen3 x8 swap latency). An RL agent learns admission, eviction, and
GPU<->CPU offload policies that maximize effective throughput and prefix reuse
without triggering OOM preemptions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from local_rl.hardware.memory_budget import (
    compute_memory_budget,
    estimate_decode_ms_per_token,
    estimate_pcie_swap_ms,
    estimate_prefill_ms,
)
from local_rl.hardware.profiler import HardwareProfile, rtx3050_laptop_4gb_preset
from local_rl.hardware.slm_catalog import SLMSpec, get_slm_spec
from local_rl.kv_engine.paged_allocator import BlockTable, PagedKVAllocator, Tier
from local_rl.kv_engine.radix_tree import RadixNode, RadixPrefixTree
from local_rl.rl_env.workload import InferenceRequest, WorkloadConfig, generate_workload

ACTION_NAMES: dict[int, str] = {
    0: "admit_radix_best",   # Admit waiting request with highest cached prefix match
    1: "admit_fcfs",         # Admit oldest waiting request (fairness)
    2: "evict_lru_gpu",      # Proactively drop LRU unlocked GPU radix leaf
    3: "evict_value_gpu",    # Proactively drop lowest-reuse-value unlocked GPU radix leaf
    4: "offload_cold_cpu",   # Offload cold unlocked GPU radix leaf to host CPU swap RAM
    5: "hold_decode_only",   # Throttle admission to prevent VRAM thrashing while active decode finishes
}


@dataclass(frozen=True)
class KVSchedulerConfig:
    """Configuration for the Paged+Radix KV-cache RL environment."""

    hardware: HardwareProfile = field(default_factory=rtx3050_laptop_4gb_preset)
    model_id: str = "qwen2.5-1.5b"
    weight_quant: str = "Q4_K_M"
    kv_quant: str = "q8_0"
    block_size: int = 16
    # Tight 4 GB VRAM KV pool default so admission/eviction/offload trade-offs actively bind
    gpu_blocks_override: int | None = 56
    cpu_swap_blocks_override: int | None = 36
    max_running_seqs: int = 6
    decode_tokens_per_step: int = 8
    max_steps: int = 240
    workload: WorkloadConfig = field(default_factory=WorkloadConfig)


@dataclass
class EpisodeMetrics:
    """Aggregated hardware and scheduling metrics for one episode."""

    steps: int
    total_requests: int
    completed_requests: int
    total_decoded_tokens: int
    total_prompt_tokens: int
    saved_prefill_tokens: int
    prefix_hit_rate: float
    total_sim_time_ms: float
    effective_throughput_tok_s: float
    p95_latency_ms: float
    preemptions: int
    pcie_swap_out_blocks: int
    pcie_swap_in_blocks: int
    pcie_traffic_mib: float
    mean_gpu_util: float
    total_reward: float


@dataclass
class _ActiveSequence:
    req: InferenceRequest
    table: BlockTable
    locked_node: RadixNode | None


class KVSchedulerEnv:
    """Gymnasium-API RL environment controlling a PagedAttention + RadixAttention runtime.

    Observation space: ``Box(low=0.0, high=1.0, shape=(16,), dtype=float32)``
    Action space: ``Discrete(6)`` (see :data:`ACTION_NAMES`)
    """

    OBS_DIM: int = 16
    NUM_ACTIONS: int = len(ACTION_NAMES)

    def __init__(self, config: KVSchedulerConfig | None = None) -> None:
        self.config = config or KVSchedulerConfig()
        self.spec: SLMSpec = get_slm_spec(self.config.model_id)
        self.budget = compute_memory_budget(
            hardware=self.config.hardware,
            spec=self.spec,
            weight_quant=self.config.weight_quant,
            kv_quant=self.config.kv_quant,
            block_size=self.config.block_size,
        )
        self.num_gpu_blocks = (
            self.config.gpu_blocks_override
            if self.config.gpu_blocks_override is not None
            else max(self.budget.max_gpu_kv_blocks, 32)
        )
        self.num_cpu_blocks = (
            self.config.cpu_swap_blocks_override
            if self.config.cpu_swap_blocks_override is not None
            else max(self.budget.max_cpu_swap_blocks, 0)
        )

        # Runtime state initialized in reset()
        self.allocator: PagedKVAllocator
        self.radix: RadixPrefixTree
        self.all_requests: list[InferenceRequest] = []
        self._arrival_idx: int = 0
        self.waiting: list[InferenceRequest] = []
        self.running: list[_ActiveSequence] = []
        self.completed: list[InferenceRequest] = []
        self.step_idx: int = 0
        self.sim_time_ms: float = 0.0
        self._req_start_ms: dict[int, float] = {}
        self._req_latencies_ms: list[float] = []
        self._total_decoded_tokens: int = 0
        self._total_prompt_tokens: int = 0
        self._saved_prefill_tokens: int = 0
        self._preemptions: int = 0
        self._gpu_util_accum: float = 0.0
        self._total_reward: float = 0.0
        self._ema_hit_rate: float = 0.0
        self._last_action: int = 5
        self._seed: int = 0
        self.reset(seed=0)

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self._seed = int(seed)
        else:
            self._seed += 1

        self.allocator = PagedKVAllocator(
            num_gpu_blocks=self.num_gpu_blocks,
            num_cpu_blocks=self.num_cpu_blocks,
            block_size=self.config.block_size,
            bytes_per_block=self.budget.kv_bytes_per_block,
        )
        self.radix = RadixPrefixTree(self.allocator)

        self.all_requests = generate_workload(self.config.workload, seed=self._seed)
        self._arrival_idx = 0
        self.waiting = []
        self.running = []
        self.completed = []
        self.step_idx = 0
        self.sim_time_ms = 0.0
        self._req_start_ms = {}
        self._req_latencies_ms = []
        self._total_decoded_tokens = 0
        self._total_prompt_tokens = 0
        self._saved_prefill_tokens = 0
        self._preemptions = 0
        self._gpu_util_accum = 0.0
        self._total_reward = 0.0
        self._ema_hit_rate = 0.0
        self._last_action = 5

        self._ingest_arrivals()
        return self._build_observation(), self._build_info()

    def _ingest_arrivals(self) -> None:
        while (
            self._arrival_idx < len(self.all_requests)
            and self.all_requests[self._arrival_idx].arrival_step <= self.step_idx
        ):
            req = self.all_requests[self._arrival_idx]
            self.waiting.append(req)
            self._req_start_ms[req.req_id] = self.sim_time_ms
            self._arrival_idx += 1

    def _best_radix_waiting_index(self) -> tuple[int, float]:
        best_idx = 0
        best_score = -1.0
        for idx, req in enumerate(self.waiting):
            gpu_h, cpu_h = self.radix.match_prefix_readonly(req.prompt_block_keys)
            ratio = (gpu_h + 0.65 * cpu_h) / max(req.num_prompt_blocks, 1)
            # Mild aging bonus so requests never starve indefinitely
            age_bonus = min((self.step_idx - req.arrival_step) * 0.015, 0.35)
            score = ratio + age_bonus
            if score > best_score:
                best_score = score
                best_idx = idx
        return best_idx, max(best_score, 0.0)

    def _try_admit(self, waiting_idx: int) -> tuple[bool, float, int, int]:
        """Attempt to admit waiting[waiting_idx]. Returns (admitted, latency_ms, saved_toks, prefill_toks)."""
        if len(self.running) >= self.config.max_running_seqs or not self.waiting:
            return False, 0.0, 0, 0

        req = self.waiting[waiting_idx]
        gpu_h, cpu_h = self.radix.match_prefix_readonly(req.prompt_block_keys)
        # Blocks needed on GPU: uncached prompt blocks + promoted CPU blocks + 1 decode headroom block
        needed_gpu = (req.num_prompt_blocks - gpu_h) + 1
        if self.allocator.free_gpu_blocks < needed_gpu:
            shortfall = needed_gpu - self.allocator.free_gpu_blocks
            self.radix.evict_blocks(shortfall, policy="lru", tier=Tier.GPU, current_step=self.step_idx)

        if self.allocator.free_gpu_blocks < needed_gpu:
            # Retry without promoting CPU blocks if GPU space is tighter
            needed_no_promote = (req.num_prompt_blocks - gpu_h) + 1
            if self.allocator.free_gpu_blocks < needed_no_promote:
                return False, 0.0, 0, 0

        # Commit admission
        self.waiting.pop(waiting_idx)
        match = self.radix.match_prefix(
            req.prompt_block_keys,
            step=self.step_idx,
            promote_cpu=(self.allocator.free_gpu_blocks >= needed_gpu),
        )
        matched_gpu = list(match.gpu_block_ids)
        uncached_blocks = req.num_prompt_blocks - len(matched_gpu)

        # Allocate fresh GPU blocks for uncached suffix
        new_gpu_bids: list[int] = []
        for _ in range(uncached_blocks):
            bid = self.allocator.allocate_gpu_block(num_tokens=self.config.block_size, step=self.step_idx)
            if bid is None:
                # Rollback safely if allocation failed unexpectedly
                for rb in new_gpu_bids:
                    self.allocator.dec_ref(rb)
                self.waiting.insert(waiting_idx, req)
                return False, 0.0, 0, 0
            new_gpu_bids.append(bid)

        all_prompt_bids = matched_gpu + new_gpu_bids
        # Create sequence BlockTable: inc_ref matched blocks; transfer ownership of new_gpu_bids
        table = BlockTable(
            seq_id=req.req_id,
            block_size=self.config.block_size,
            block_ids=list(all_prompt_bids),
            num_tokens=req.prompt_tokens,
        )
        for bid in matched_gpu:
            self.allocator.inc_ref(bid, step=self.step_idx)

        # Insert full prompt into RadixTree (takes +1 tree ref on new_gpu_bids) and lock path
        node = self.radix.insert_prefix(req.prompt_block_keys, all_prompt_bids, step=self.step_idx)
        self.radix.lock_node(node)

        req.admitted_step = self.step_idx
        req.prefill_done = True
        req.cached_prefix_blocks = len(matched_gpu)

        saved_toks = len(matched_gpu) * self.config.block_size
        prefill_toks = uncached_blocks * self.config.block_size
        self._total_prompt_tokens += req.prompt_tokens
        self._saved_prefill_tokens += saved_toks
        self._ema_hit_rate = 0.85 * self._ema_hit_rate + 0.15 * (
            len(matched_gpu) / max(req.num_prompt_blocks, 1)
        )

        # Compute realistic prefill + CPU->GPU promotion PCIe latency
        prefill_ms = estimate_prefill_ms(
            self.config.hardware, self.spec, num_tokens=prefill_toks, weight_quant=self.config.weight_quant
        )
        promote_ms = estimate_pcie_swap_ms(
            self.config.hardware,
            match.promoted_from_cpu_blocks * self.budget.kv_bytes_per_block,
            direction="h2d",
        )
        self.running.append(_ActiveSequence(req=req, table=table, locked_node=node))
        return True, (prefill_ms + promote_ms), saved_toks, prefill_toks

    def _release_sequence(self, seq: _ActiveSequence) -> None:
        if seq.locked_node is not None:
            self.radix.unlock_node(seq.locked_node)
            seq.locked_node = None
        self.allocator.release_block_table(seq.table)

    def _preempt_newest_running(self) -> bool:
        """Emergency preemption if active decode runs completely out of VRAM blocks."""
        if not self.running:
            return False
        victim = self.running.pop()
        self._release_sequence(victim)
        victim.req.prefill_done = False
        victim.req.decoded_tokens = 0
        victim.req.preempt_count += 1
        self.waiting.insert(0, victim.req)
        self._preemptions += 1
        return True

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if not (0 <= action < self.NUM_ACTIONS):
            raise ValueError(f"Invalid action {action}; expected 0..{self.NUM_ACTIONS - 1}.")

        self._last_action = int(action)
        step_latency_ms = 0.0
        step_saved_toks = 0
        step_decoded_toks = 0
        step_completed = 0
        step_preemptions = 0
        action_noop_penalty = 0.0

        # 1. Execute scheduler / KV-memory control action
        if action == 0:
            if self.waiting and len(self.running) < self.config.max_running_seqs:
                best_idx, _ = self._best_radix_waiting_index()
                ok, lat_ms, saved, _ = self._try_admit(best_idx)
                if ok:
                    step_latency_ms += lat_ms
                    step_saved_toks += saved
                else:
                    action_noop_penalty += 0.15
            else:
                action_noop_penalty += 0.08
        elif action == 1:
            if self.waiting and len(self.running) < self.config.max_running_seqs:
                ok, lat_ms, saved, _ = self._try_admit(0)
                if ok:
                    step_latency_ms += lat_ms
                    step_saved_toks += saved
                else:
                    action_noop_penalty += 0.15
            else:
                action_noop_penalty += 0.08
        elif action == 2:
            evicted = self.radix.evict_blocks(4, policy="lru", tier=Tier.GPU, current_step=self.step_idx)
            if evicted == 0:
                action_noop_penalty += 0.20
        elif action == 3:
            evicted = self.radix.evict_blocks(4, policy="value", tier=Tier.GPU, current_step=self.step_idx)
            if evicted == 0:
                action_noop_penalty += 0.20
        elif action == 4:
            offloaded = self.radix.offload_leaf_to_cpu(policy="lru", current_step=self.step_idx, max_blocks=6)
            if offloaded > 0:
                step_latency_ms += estimate_pcie_swap_ms(
                    self.config.hardware,
                    offloaded * self.budget.kv_bytes_per_block,
                    direction="d2h",
                )
            else:
                action_noop_penalty += 0.20
        elif action == 5:
            # Hold admission; prioritize decoding current active batch without thrashing
            if not self.running and self.waiting:
                action_noop_penalty += 0.35

        # 2. Advance active batch decoding (continuous batching)
        if self.running:
            for _ in range(self.config.decode_tokens_per_step):
                if not self.running:
                    break
                batch_n = len(self.running)
                avg_kv = int(np.mean([s.table.num_tokens for s in self.running]))
                step_latency_ms += estimate_decode_ms_per_token(
                    self.config.hardware,
                    self.spec,
                    weight_quant=self.config.weight_quant,
                    kv_quant=self.config.kv_quant,
                    active_kv_tokens=avg_kv,
                    batch_size=batch_n,
                )

                finished_indices: list[int] = []
                idx = 0
                while idx < len(self.running):
                    seq = self.running[idx]
                    ok, _ = self.allocator.append_token(seq.table, step=self.step_idx)
                    if not ok:
                        # First reclaim unlocked cached GPU blocks via LRU
                        reclaimed = self.radix.evict_blocks(
                            2, policy="lru", tier=Tier.GPU, current_step=self.step_idx
                        )
                        if reclaimed > 0:
                            ok, _ = self.allocator.append_token(seq.table, step=self.step_idx)
                    if not ok:
                        # Emergency OOM preemption (very costly!)
                        if self._preempt_newest_running():
                            step_preemptions += 1
                            if idx >= len(self.running):
                                break
                            continue
                        break

                    seq.req.decoded_tokens += 1
                    step_decoded_toks += 1
                    self._total_decoded_tokens += 1
                    if seq.req.is_completed:
                        finished_indices.append(idx)
                    idx += 1

                for f_idx in reversed(finished_indices):
                    done_seq = self.running.pop(f_idx)
                    self._release_sequence(done_seq)
                    done_seq.req.completed_step = self.step_idx
                    self.completed.append(done_seq.req)
                    start_ms = self._req_start_ms.get(done_seq.req.req_id, self.sim_time_ms)
                    self._req_latencies_ms.append((self.sim_time_ms + step_latency_ms) - start_ms)
                    step_completed += 1
        else:
            # Idle tick advances wall clock modestly so waiting requests still incur queue cost
            step_latency_ms += 4.0

        self.sim_time_ms += step_latency_ms
        self._gpu_util_accum += self.allocator.gpu_utilization
        self.step_idx += 1
        self._ingest_arrivals()

        # 3. Hardware-grounded reward shaping
        # Maximize decoded throughput + Radix prefill savings; penalize latency, queue buildup, and OOM preemptions
        queue_penalty = 0.03 * len(self.waiting)
        reward = (
            0.055 * step_decoded_toks
            + 0.020 * step_saved_toks
            + 1.60 * step_completed
            - 0.012 * step_latency_ms
            - queue_penalty
            - 3.50 * step_preemptions
            - action_noop_penalty
        )
        self._total_reward += reward

        all_arrived = self._arrival_idx >= len(self.all_requests)
        terminated = all_arrived and not self.waiting and not self.running
        truncated = (not terminated) and (self.step_idx >= self.config.max_steps)

        if truncated:
            # Penalize unfinished backlog at episode horizon
            unfinished = len(self.waiting) + len(self.running) + (len(self.all_requests) - self._arrival_idx)
            penalty = 0.5 * unfinished
            reward -= penalty
            self._total_reward -= penalty

        return self._build_observation(), float(reward), terminated, truncated, self._build_info()

    def _build_observation(self) -> np.ndarray:
        gpu_cached, cpu_cached = self.radix.cached_block_counts()
        gpu_leaves = self.radix.get_evictable_leaves(tier=Tier.GPU)
        evictable_blocks = sum(n.num_blocks for n in gpu_leaves)

        if gpu_leaves:
            oldest_age = max(self.step_idx - min(n.last_access_step for n in gpu_leaves), 0)
            min_hits = min(n.hit_count for n in gpu_leaves)
            max_hits = max(n.hit_count for n in gpu_leaves)
        else:
            oldest_age = 0
            min_hits = 0
            max_hits = 0

        best_waiting_match = 0.0
        fcfs_waiting_match = 0.0
        if self.waiting:
            g0, c0 = self.radix.match_prefix_readonly(self.waiting[0].prompt_block_keys)
            fcfs_waiting_match = (g0 + 0.6 * c0) / max(self.waiting[0].num_prompt_blocks, 1)
            for req in self.waiting:
                g, c = self.radix.match_prefix_readonly(req.prompt_block_keys)
                m = (g + 0.6 * c) / max(req.num_prompt_blocks, 1)
                if m > best_waiting_match:
                    best_waiting_match = m

        avg_running_progress = (
            float(np.mean([s.req.decoded_tokens / max(s.req.target_decode_tokens, 1) for s in self.running]))
            if self.running
            else 0.0
        )

        obs = np.array(
            [
                self.allocator.gpu_utilization,
                self.allocator.free_gpu_blocks / max(self.num_gpu_blocks, 1),
                self.allocator.cpu_utilization,
                len(self.running) / max(self.config.max_running_seqs, 1),
                min(len(self.waiting) / 12.0, 1.0),
                gpu_cached / max(self.num_gpu_blocks, 1),
                cpu_cached / max(self.num_cpu_blocks, 1) if self.num_cpu_blocks > 0 else 0.0,
                evictable_blocks / max(self.num_gpu_blocks, 1),
                min(oldest_age / 40.0, 1.0),
                min(min_hits / 6.0, 1.0),
                min(max_hits / 10.0, 1.0),
                min(best_waiting_match, 1.0),
                min(fcfs_waiting_match, 1.0),
                self._ema_hit_rate,
                avg_running_progress,
                min(self.step_idx / max(self.config.max_steps, 1), 1.0),
            ],
            dtype=np.float32,
        )
        return np.clip(obs, 0.0, 1.0)

    def _build_info(self) -> dict[str, Any]:
        return {
            "step": self.step_idx,
            "running": len(self.running),
            "waiting": len(self.waiting),
            "completed": len(self.completed),
            "gpu_util": round(self.allocator.gpu_utilization, 4),
            "free_gpu_blocks": self.allocator.free_gpu_blocks,
            "prefix_hit_rate": round(self.radix.block_hit_rate, 4),
            "preemptions": self._preemptions,
            "sim_time_ms": round(self.sim_time_ms, 2),
        }

    def get_episode_metrics(self) -> EpisodeMetrics:
        total_s = max(self.sim_time_ms / 1000.0, 1e-6)
        p95 = float(np.percentile(self._req_latencies_ms, 95)) if self._req_latencies_ms else 0.0
        pcie_mib = (
            self.allocator.total_pcie_d2h_bytes + self.allocator.total_pcie_h2d_bytes
        ) / (1024.0 * 1024.0)
        return EpisodeMetrics(
            steps=self.step_idx,
            total_requests=len(self.all_requests),
            completed_requests=len(self.completed),
            total_decoded_tokens=self._total_decoded_tokens,
            total_prompt_tokens=self._total_prompt_tokens,
            saved_prefill_tokens=self._saved_prefill_tokens,
            prefix_hit_rate=round(self.radix.block_hit_rate, 4),
            total_sim_time_ms=round(self.sim_time_ms, 2),
            effective_throughput_tok_s=round(self._total_decoded_tokens / total_s, 2),
            p95_latency_ms=round(p95, 2),
            preemptions=self._preemptions,
            pcie_swap_out_blocks=self.allocator.total_swap_out_blocks,
            pcie_swap_in_blocks=self.allocator.total_swap_in_blocks,
            pcie_traffic_mib=round(pcie_mib, 2),
            mean_gpu_util=round(self._gpu_util_accum / max(self.step_idx, 1), 4),
            total_reward=round(self._total_reward, 3),
        )
