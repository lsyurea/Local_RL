"""Tests and refcount-leak invariants for PagedKVAllocator and RadixPrefixTree."""

import numpy as np
import pytest

from local_rl.kv_engine.paged_allocator import PagedKVAllocator, Tier
from local_rl.kv_engine.radix_tree import RadixPrefixTree, chunk_tokens_into_blocks


def test_paged_allocator_cow_fork_and_release() -> None:
    alloc = PagedKVAllocator(num_gpu_blocks=8, num_cpu_blocks=4, block_size=4)
    b0 = alloc.allocate_gpu_block(num_tokens=4, step=1)
    b1 = alloc.allocate_gpu_block(num_tokens=2, step=1)
    assert b0 is not None and b1 is not None

    t1 = alloc.create_block_table(seq_id=1, initial_block_ids=[b0, b1], num_tokens=6, step=1)
    # Release original creation ref so only t1 owns them
    alloc.dec_ref(b0)
    alloc.dec_ref(b1)
    assert alloc.get_block(b0).ref_count == 1
    assert alloc.get_block(b1).ref_count == 1

    # Zero-copy fork for GRPO sibling rollout
    t2 = alloc.fork_block_table(t1, new_seq_id=2, step=2)
    assert t2.block_ids == t1.block_ids
    assert alloc.get_block(b1).ref_count == 2
    assert alloc.free_gpu_blocks == 6

    # Appending 1 token to t2 triggers Copy-on-Write split on shared partial tail block b1
    ok, cow = alloc.append_token(t2, step=3)
    assert ok is True
    assert cow is True
    assert alloc.cow_splits == 1
    assert t2.block_ids[0] == b0
    assert t2.block_ids[1] != b1
    assert alloc.get_block(b1).ref_count == 1

    alloc.release_block_table(t1)
    alloc.release_block_table(t2)
    assert alloc.free_gpu_blocks == 8


def test_radix_prefix_split_locking_and_cpu_offload() -> None:
    alloc = PagedKVAllocator(num_gpu_blocks=16, num_cpu_blocks=8, block_size=4)
    tree = RadixPrefixTree(alloc)

    keys_a = chunk_tokens_into_blocks(list(range(16)), block_size=4)  # 4 blocks
    bids_a = [alloc.allocate_gpu_block(4, step=1) for _ in range(4)]
    assert all(b is not None for b in bids_a)
    node_a = tree.insert_prefix(keys_a, [int(b) for b in bids_a], step=1)
    for b in bids_a:
        alloc.dec_ref(int(b))  # tree now owns single ref

    assert alloc.used_gpu_blocks == 4

    # Match 2-block shared prefix -> triggers edge split cleanly
    keys_b = keys_a[:2] + [(99, 99, 99, 99)]
    match = tree.match_prefix(keys_b, step=2)
    assert match.matched_blocks == 2
    assert len(match.gpu_block_ids) == 2

    # Lock matched shared node; leaf below it can still be evicted, locked parent cannot
    tree.lock_node(match.last_node)
    evicted = tree.evict_blocks(10, policy="lru", tier=Tier.GPU, current_step=3)
    assert evicted == 2  # only the 2 unlocked tail blocks of keys_a were evicted
    assert alloc.used_gpu_blocks == 2

    tree.unlock_node(match.last_node)
    # Offload unlocked shared prefix to CPU swap RAM
    offloaded = tree.offload_leaf_to_cpu(policy="lru", current_step=4)
    assert offloaded == 2
    assert alloc.used_gpu_blocks == 0
    assert alloc.used_cpu_blocks == 2

    # Next query promotes prefix back from CPU to GPU transparently
    match_promoted = tree.match_prefix(keys_a[:2], step=5, promote_cpu=True)
    assert match_promoted.matched_blocks == 2
    assert match_promoted.promoted_from_cpu_blocks == 2
    assert alloc.used_gpu_blocks == 2
    assert alloc.used_cpu_blocks == 0

    # Clean eviction frees 100% of blocks
    assert tree.evict_blocks(10, policy="lru", tier=Tier.GPU, current_step=6) == 2
    assert alloc.free_gpu_blocks == 16
    assert alloc.free_cpu_blocks == 8


def test_radix_randomized_zero_leak_invariant() -> None:
    rng = np.random.default_rng(1234)
    alloc = PagedKVAllocator(num_gpu_blocks=32, num_cpu_blocks=16, block_size=4)
    tree = RadixPrefixTree(alloc)

    families = [[(f, i, 0, 0) for i in range(4)] for f in range(5)]

    for step in range(120):
        fam = families[int(rng.integers(0, len(families)))]
        extra_len = int(rng.integers(1, 4))
        keys = fam[: int(rng.integers(2, 5))] + [(step, j, 1, 1) for j in range(extra_len)]

        match = tree.match_prefix(keys, step=step, promote_cpu=True)
        missing = len(keys) - match.matched_blocks
        if missing > 0:
            tree.lock_node(match.last_node)
            try:
                if alloc.free_gpu_blocks < missing:
                    tree.evict_blocks(missing - alloc.free_gpu_blocks, policy="value", tier=Tier.GPU, current_step=step)
                if alloc.free_gpu_blocks >= missing:
                    fresh = [int(alloc.allocate_gpu_block(4, step=step)) for _ in range(missing)]
                    tree.insert_prefix(keys, list(match.gpu_block_ids) + fresh, step=step)
                    for b in fresh:
                        alloc.dec_ref(b)
            finally:
                tree.unlock_node(match.last_node)

        if step % 5 == 0:
            tree.offload_leaf_to_cpu(policy="lru", current_step=step, max_blocks=3)
        if step % 7 == 0:
            tree.evict_blocks(2, policy="lfu", tier=Tier.GPU, current_step=step)

    # Drain all GPU & CPU nodes -> must recover exact initial pool capacity with zero leaks
    tree.evict_blocks(10_000, policy="lru", tier=Tier.GPU, current_step=999)
    tree.evict_blocks(10_000, policy="lru", tier=Tier.CPU_SWAP, current_step=999)
    assert alloc.free_gpu_blocks == 32
    assert alloc.free_cpu_blocks == 16
    assert tree.node_count() == 0
