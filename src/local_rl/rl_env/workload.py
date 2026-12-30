"""Realistic on-device SLM workload generator for GRPO rollouts & multi-turn agents."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from local_rl.kv_engine.radix_tree import BlockKey


@dataclass(frozen=True)
class WorkloadConfig:
    """Parameters shaping the mixed on-device inference traffic."""

    num_requests: int = 48
    block_size: int = 16
    num_shared_families: int = 6
    grpo_group_size: int = 4
    shared_prefix_blocks_range: tuple[int, int] = (6, 11)
    unique_prompt_blocks_range: tuple[int, int] = (2, 4)
    decode_tokens_range: tuple[int, int] = (32, 80)
    arrival_rate_per_step: float = 1.25
    one_shot_noise_ratio: float = 0.30


@dataclass
class InferenceRequest:
    """A single inference request arriving at the on-device scheduler."""

    req_id: int
    arrival_step: int
    family_id: int  # -1 for one-shot cold noise requests
    prompt_block_keys: tuple[BlockKey, ...]
    prompt_tokens: int
    target_decode_tokens: int
    priority: float = 1.0
    # Runtime mutable tracking
    admitted_step: int | None = None
    completed_step: int | None = None
    decoded_tokens: int = 0
    prefill_done: bool = False
    cached_prefix_blocks: int = 0
    preempt_count: int = 0

    @property
    def num_prompt_blocks(self) -> int:
        return len(self.prompt_block_keys)

    @property
    def is_completed(self) -> bool:
        return self.prefill_done and self.decoded_tokens >= self.target_decode_tokens


def _make_block_keys(rng: np.random.Generator, count: int, salt: int, block_size: int) -> list[BlockKey]:
    """Generate compact deterministic block keys whose equality encodes exact token identity."""
    keys: list[BlockKey] = []
    for i in range(count):
        base = int(rng.integers(1, 50_000))
        # BlockKey carries exact block_size length for authentic memory accounting
        key = (salt, i, base) + (0,) * max(block_size - 3, 0)
        keys.append(key[:block_size])
    return keys


def generate_workload(config: WorkloadConfig, seed: int = 0) -> list[InferenceRequest]:
    """Generate a deterministic stream of GRPO groups, multi-turn chats, and cold bursts.

    The mix deliberately exercises the core trade-offs of a 4 GB VRAM GPU:
    - Shared GRPO & multi-turn prefixes reward RadixAttention retention & prefix-first scheduling
    - Cold one-shot bursts pollute naive LRU caches unless managed carefully
    - Concurrent decode growth pushes VRAM near capacity, rewarding admission throttling
    """
    rng = np.random.default_rng(seed)
    bs = config.block_size

    # Pre-create shared system/task prompt families (representing GRPO prompts & agent tools)
    family_prefixes: list[list[BlockKey]] = []
    for fam in range(config.num_shared_families):
        n_shared = int(rng.integers(config.shared_prefix_blocks_range[0], config.shared_prefix_blocks_range[1] + 1))
        family_prefixes.append(_make_block_keys(rng, n_shared, salt=10_000 + fam * 97, block_size=bs))

    requests: list[InferenceRequest] = []
    req_id = 0
    step_cursor = 0

    while len(requests) < config.num_requests:
        r = float(rng.random())
        if r < config.one_shot_noise_ratio:
            # Cold one-shot query (unique prefix, low reuse value -> ideal early eviction target)
            n_blocks = int(rng.integers(config.shared_prefix_blocks_range[0], config.shared_prefix_blocks_range[1] + 3))
            keys = _make_block_keys(rng, n_blocks, salt=900_000 + req_id, block_size=bs)
            decode_toks = int(rng.integers(config.decode_tokens_range[0], config.decode_tokens_range[1] + 1))
            requests.append(
                InferenceRequest(
                    req_id=req_id,
                    arrival_step=step_cursor,
                    family_id=-1,
                    prompt_block_keys=tuple(keys),
                    prompt_tokens=len(keys) * bs,
                    target_decode_tokens=decode_toks,
                )
            )
            req_id += 1
            step_cursor += max(0, int(rng.poisson(1.0 / max(config.arrival_rate_per_step, 0.1))))
        elif r < config.one_shot_noise_ratio + 0.50:
            # GRPO group rollout wave: G sibling rollouts sharing a task prefix
            fam = int(rng.integers(0, config.num_shared_families))
            task_suffix_len = int(rng.integers(config.unique_prompt_blocks_range[0], config.unique_prompt_blocks_range[1] + 1))
            task_suffix = _make_block_keys(rng, task_suffix_len, salt=200_000 + req_id, block_size=bs)
            group_prefix = family_prefixes[fam] + task_suffix
            g_size = min(config.grpo_group_size, config.num_requests - len(requests))
            for member in range(g_size):
                decode_toks = int(rng.integers(config.decode_tokens_range[0], config.decode_tokens_range[1] + 1))
                # Slight staggered arrival within the GRPO batch so prefix reuse across slots shines
                arr = step_cursor + (member // 2)
                requests.append(
                    InferenceRequest(
                        req_id=req_id,
                        arrival_step=arr,
                        family_id=fam,
                        prompt_block_keys=tuple(group_prefix),
                        prompt_tokens=len(group_prefix) * bs,
                        target_decode_tokens=decode_toks,
                        priority=1.15,
                    )
                )
                req_id += 1
            step_cursor += max(1, int(rng.poisson(3.0 / max(config.arrival_rate_per_step, 0.1))))
        else:
            # Multi-turn agent trajectory: 3 turns extending the same family + conversation prefix
            fam = int(rng.integers(0, config.num_shared_families))
            running_keys = list(family_prefixes[fam])
            turns = min(3, config.num_requests - len(requests))
            turn_step = step_cursor
            for turn_idx in range(turns):
                add_len = int(rng.integers(1, max(config.unique_prompt_blocks_range[0], 2) + 1))
                running_keys = running_keys + _make_block_keys(
                    rng, add_len, salt=500_000 + req_id * 13 + turn_idx, block_size=bs
                )
                decode_toks = int(rng.integers(config.decode_tokens_range[0], config.decode_tokens_range[1] + 1))
                requests.append(
                    InferenceRequest(
                        req_id=req_id,
                        arrival_step=turn_step,
                        family_id=fam,
                        prompt_block_keys=tuple(running_keys),
                        prompt_tokens=len(running_keys) * bs,
                        target_decode_tokens=decode_toks,
                        priority=1.1,
                    )
                )
                req_id += 1
                turn_step += int(rng.integers(2, 6))
            step_cursor += max(1, int(rng.poisson(2.5 / max(config.arrival_rate_per_step, 0.1))))

    requests.sort(key=lambda x: (x.arrival_step, x.req_id))
    return requests
