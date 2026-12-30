"""RadixAttention compressed prefix tree backed by PagedKVAllocator.

Implements SGLang-style automatic KV-cache prefix reuse across multi-turn chats,
shared system/tool prompts, and GRPO group rollouts:
- Compressed radix edges aligned to PagedAttention block granularity
- Exact longest-prefix lookup with automatic edge splitting
- Reference-counted locking so active sequences never have live KV evicted
- Pluggable eviction policies (LRU, LFU, cost-value) + CPU-RAM offload hooks
  for direct control by the Systems-RL scheduler agent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

from local_rl.kv_engine.paged_allocator import PagedKVAllocator, Tier

BlockKey = tuple[int, ...]


def chunk_tokens_into_blocks(tokens: Sequence[int], block_size: int) -> list[BlockKey]:
    """Split a token ID sequence into full block-aligned keys for Radix indexing."""
    if block_size <= 0:
        raise ValueError("block_size must be positive.")
    n_full = len(tokens) // block_size
    return [tuple(tokens[i * block_size : (i + 1) * block_size]) for i in range(n_full)]


@dataclass
class RadixNode:
    """Compressed node inside the RadixAttention prefix tree."""

    node_id: int
    parent: RadixNode | None
    key: tuple[BlockKey, ...]
    block_ids: list[int]
    tier: Tier = Tier.GPU
    children: dict[BlockKey, RadixNode] = field(default_factory=dict)
    lock_ref: int = 0
    last_access_step: int = 0
    hit_count: int = 1
    depth_blocks: int = 0

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    @property
    def is_evictable(self) -> bool:
        return self.parent is not None and self.is_leaf and self.lock_ref == 0

    @property
    def num_blocks(self) -> int:
        return len(self.block_ids)


@dataclass
class PrefixMatch:
    """Result of querying a prompt's block keys against the RadixPrefixTree."""

    matched_blocks: int
    gpu_block_ids: list[int]
    promoted_from_cpu_blocks: int
    last_node: RadixNode
    cache_hit_ratio: float


class RadixPrefixTree:
    """Compressed RadixAttention prefix cache integrated with PagedKVAllocator."""

    def __init__(self, allocator: PagedKVAllocator) -> None:
        self.allocator = allocator
        self._next_node_id = 1
        self.root = RadixNode(
            node_id=0,
            parent=None,
            key=(),
            block_ids=[],
            tier=Tier.GPU,
            depth_blocks=0,
        )
        # Metrics
        self.total_queries: int = 0
        self.total_queried_blocks: int = 0
        self.total_gpu_hit_blocks: int = 0
        self.total_cpu_hit_blocks: int = 0
        self.total_evicted_gpu_blocks: int = 0
        self.total_evicted_cpu_blocks: int = 0
        self.total_offloaded_blocks: int = 0

    @property
    def block_hit_rate(self) -> float:
        if self.total_queried_blocks == 0:
            return 0.0
        return (self.total_gpu_hit_blocks + self.total_cpu_hit_blocks) / self.total_queried_blocks

    def cached_block_counts(self) -> tuple[int, int]:
        """Return ``(gpu_cached_blocks, cpu_cached_blocks)`` tracked in the tree."""
        gpu_b = 0
        cpu_b = 0
        for node in self._iter_nodes():
            if node.parent is None:
                continue
            if node.tier == Tier.GPU:
                gpu_b += node.num_blocks
            else:
                cpu_b += node.num_blocks
        return gpu_b, cpu_b

    def node_count(self) -> int:
        return sum(1 for _ in self._iter_nodes()) - 1  # exclude root

    def _iter_nodes(self) -> Iterable[RadixNode]:
        stack = [self.root]
        while stack:
            node = stack.pop()
            yield node
            stack.extend(node.children.values())

    def _new_node(
        self,
        parent: RadixNode,
        key: tuple[BlockKey, ...],
        block_ids: list[int],
        tier: Tier,
        step: int,
        lock_ref: int = 0,
        hit_count: int = 1,
    ) -> RadixNode:
        node = RadixNode(
            node_id=self._next_node_id,
            parent=parent,
            key=key,
            block_ids=block_ids,
            tier=tier,
            lock_ref=lock_ref,
            last_access_step=step,
            hit_count=hit_count,
            depth_blocks=parent.depth_blocks + len(key),
        )
        self._next_node_id += 1
        return node

    def _split_node(self, node: RadixNode, split_idx: int) -> RadixNode:
        """Split ``node`` at ``split_idx`` (0 < split_idx < len(node.key)), returning upper node."""
        assert node.parent is not None
        assert 0 < split_idx < len(node.key)

        parent = node.parent
        mid = self._new_node(
            parent=parent,
            key=node.key[:split_idx],
            block_ids=node.block_ids[:split_idx],
            tier=node.tier,
            step=node.last_access_step,
            lock_ref=node.lock_ref,
            hit_count=node.hit_count,
        )
        node.parent = mid
        node.key = node.key[split_idx:]
        node.block_ids = node.block_ids[split_idx:]
        node.depth_blocks = mid.depth_blocks + len(node.key)

        mid.children[node.key[0]] = node
        parent.children[mid.key[0]] = mid
        return mid

    def lock_node(self, node: RadixNode) -> None:
        """Pin every node on the path from ``node`` up to root against eviction/swap."""
        curr: RadixNode | None = node
        while curr is not None and curr.parent is not None:
            curr.lock_ref += 1
            curr = curr.parent

    def unlock_node(self, node: RadixNode) -> None:
        """Unpin every node on the path from ``node`` up to root."""
        curr: RadixNode | None = node
        while curr is not None and curr.parent is not None:
            if curr.lock_ref <= 0:
                raise RuntimeError(f"Attempted to unlock node {curr.node_id} with lock_ref=0.")
            curr.lock_ref -= 1
            curr = curr.parent

    def match_prefix_readonly(self, block_keys: Sequence[BlockKey]) -> tuple[int, int]:
        """Peek how many leading blocks match on (GPU, CPU_SWAP) without mutating tree state."""
        gpu_hits = 0
        cpu_hits = 0
        curr = self.root
        idx = 0
        n = len(block_keys)
        while idx < n:
            child = curr.children.get(block_keys[idx])
            if child is None:
                break
            matched = 0
            max_m = min(len(child.key), n - idx)
            while matched < max_m and child.key[matched] == block_keys[idx + matched]:
                matched += 1
            if child.tier == Tier.GPU:
                gpu_hits += matched
            else:
                cpu_hits += matched
            idx += matched
            if matched < len(child.key):
                break
            curr = child
        return gpu_hits, cpu_hits

    def match_prefix(
        self,
        block_keys: Sequence[BlockKey],
        step: int = 0,
        promote_cpu: bool = True,
    ) -> PrefixMatch:
        """Find longest cached prefix, optionally promoting CPU-swapped prefix nodes to GPU."""
        self.total_queries += 1
        self.total_queried_blocks += len(block_keys)

        curr = self.root
        idx = 0
        n = len(block_keys)
        gpu_block_ids: list[int] = []
        promoted_blocks = 0

        while idx < n:
            child = curr.children.get(block_keys[idx])
            if child is None:
                break

            matched = 0
            max_m = min(len(child.key), n - idx)
            while matched < max_m and child.key[matched] == block_keys[idx + matched]:
                matched += 1
            if matched == 0:
                break

            # Split edge if only a prefix of this compressed edge matched
            if matched < len(child.key):
                child = self._split_node(child, matched)

            # Promote CPU-swapped node back to GPU if requested and capacity permits
            if child.tier == Tier.CPU_SWAP:
                if not promote_cpu or not self.allocator.can_allocate_gpu(child.num_blocks):
                    break
                new_gpu_ids: list[int] = []
                for cpu_bid in child.block_ids:
                    gpu_bid = self.allocator.swap_in_block(cpu_bid, step=step)
                    assert gpu_bid is not None
                    new_gpu_ids.append(gpu_bid)
                child.block_ids = new_gpu_ids
                child.tier = Tier.GPU
                promoted_blocks += len(new_gpu_ids)
                self.total_cpu_hit_blocks += len(new_gpu_ids)
            else:
                self.total_gpu_hit_blocks += child.num_blocks

            child.last_access_step = step
            child.hit_count += 1
            gpu_block_ids.extend(child.block_ids)
            idx += matched
            curr = child

        ratio = (len(gpu_block_ids) / len(block_keys)) if block_keys else 0.0
        return PrefixMatch(
            matched_blocks=len(gpu_block_ids),
            gpu_block_ids=gpu_block_ids,
            promoted_from_cpu_blocks=promoted_blocks,
            last_node=curr,
            cache_hit_ratio=ratio,
        )

    def insert_prefix(
        self,
        block_keys: Sequence[BlockKey],
        gpu_block_ids: Sequence[int],
        step: int = 0,
    ) -> RadixNode:
        """Insert a sequence's GPU KV blocks into the Radix tree, taking tree ref ownership.

        For any suffix not yet in the tree, the Radix tree calls ``allocator.inc_ref``
        on each GPU block so the blocks persist after the sequence finishes.
        """
        if len(block_keys) != len(gpu_block_ids):
            raise ValueError("block_keys and gpu_block_ids must have identical length.")
        curr = self.root
        idx = 0
        n = len(block_keys)

        while idx < n:
            first_key = block_keys[idx]
            child = curr.children.get(first_key)
            if child is None:
                rem_keys = tuple(block_keys[idx:])
                rem_bids = list(gpu_block_ids[idx:])
                for bid in rem_bids:
                    self.allocator.inc_ref(bid, step=step)
                new_node = self._new_node(
                    parent=curr,
                    key=rem_keys,
                    block_ids=rem_bids,
                    tier=Tier.GPU,
                    step=step,
                )
                curr.children[first_key] = new_node
                return new_node

            matched = 0
            max_m = min(len(child.key), n - idx)
            while matched < max_m and child.key[matched] == block_keys[idx + matched]:
                matched += 1

            if matched < len(child.key):
                child = self._split_node(child, matched)

            # If existing cached node was on CPU_SWAP while caller holds fresh GPU blocks,
            # replace the CPU blocks with the caller's live GPU blocks for free!
            if child.tier == Tier.CPU_SWAP:
                for old_cpu_bid in child.block_ids:
                    self.allocator.dec_ref(old_cpu_bid)
                fresh_bids = list(gpu_block_ids[idx : idx + matched])
                for bid in fresh_bids:
                    self.allocator.inc_ref(bid, step=step)
                child.block_ids = fresh_bids
                child.tier = Tier.GPU

            child.last_access_step = step
            child.hit_count += 1
            idx += matched
            curr = child

        return curr

    def get_evictable_leaves(self, tier: Tier = Tier.GPU) -> list[RadixNode]:
        """Return all unlocked leaf nodes residing on ``tier``."""
        return [
            node
            for node in self._iter_nodes()
            if node.is_evictable and node.tier == tier and node.num_blocks > 0
        ]

    def _select_victim_leaf(
        self,
        leaves: list[RadixNode],
        policy: str,
        current_step: int,
    ) -> RadixNode:
        if policy == "lru":
            return min(leaves, key=lambda n: (n.last_access_step, -n.depth_blocks, n.node_id))
        if policy == "lfu":
            return min(leaves, key=lambda n: (n.hit_count, n.last_access_step, n.node_id))
        if policy == "value":
            # Lowest reuse value: penalize low hit_count, high age, and deep-tail specialization
            def _val(n: RadixNode) -> tuple[float, int]:
                age = max(current_step - n.last_access_step, 1)
                score = (n.hit_count / (age ** 0.6)) / (1.0 + 0.05 * n.depth_blocks)
                return (score, n.node_id)

            return min(leaves, key=_val)
        raise ValueError(f"Unknown eviction policy '{policy}'.")

    def evict_blocks(
        self,
        num_blocks_needed: int,
        policy: str = "lru",
        tier: Tier = Tier.GPU,
        current_step: int = 0,
    ) -> int:
        """Evict up to ``num_blocks_needed`` unlocked leaf blocks from ``tier``."""
        if num_blocks_needed <= 0:
            return 0
        evicted = 0
        while evicted < num_blocks_needed:
            leaves = self.get_evictable_leaves(tier=tier)
            if not leaves:
                if tier == Tier.GPU:
                    # Unblock GPU ancestors stranded behind unlocked CPU-swapped children
                    cpu_leaves = self.get_evictable_leaves(tier=Tier.CPU_SWAP)
                    if cpu_leaves:
                        cpu_victim = self._select_victim_leaf(
                            cpu_leaves, policy=policy, current_step=current_step
                        )
                        for bid in cpu_victim.block_ids:
                            self.allocator.dec_ref(bid)
                        assert cpu_victim.parent is not None
                        del cpu_victim.parent.children[cpu_victim.key[0]]
                        self.total_evicted_cpu_blocks += cpu_victim.num_blocks
                        continue
                break
            victim = self._select_victim_leaf(leaves, policy=policy, current_step=current_step)
            still_needed = num_blocks_needed - evicted
            if victim.num_blocks > still_needed:
                # Trim only the tail of this leaf so its shared prefix stays cached
                trim_bids = victim.block_ids[-still_needed:]
                victim.block_ids = victim.block_ids[:-still_needed]
                victim.key = victim.key[:-still_needed]
                victim.depth_blocks -= still_needed
                for bid in trim_bids:
                    self.allocator.dec_ref(bid)
                evicted += still_needed
            else:
                count = victim.num_blocks
                for bid in victim.block_ids:
                    self.allocator.dec_ref(bid)
                assert victim.parent is not None
                del victim.parent.children[victim.key[0]]
                evicted += count

        if tier == Tier.GPU:
            self.total_evicted_gpu_blocks += evicted
        else:
            self.total_evicted_cpu_blocks += evicted
        return evicted

    def offload_leaf_to_cpu(
        self,
        policy: str = "lru",
        current_step: int = 0,
        max_blocks: int | None = None,
    ) -> int:
        """Offload an unlocked GPU leaf (or its tail) to host CPU swap RAM instead of dropping it."""
        if self.allocator.num_cpu_blocks == 0:
            return 0
        gpu_leaves = self.get_evictable_leaves(tier=Tier.GPU)
        if not gpu_leaves:
            return 0
        victim = self._select_victim_leaf(gpu_leaves, policy=policy, current_step=current_step)

        # Ensure all blocks on victim have ref_count == 1 (only tree references them)
        if any(self.allocator.get_block(bid).ref_count != 1 for bid in victim.block_ids):
            return 0

        # If max_blocks < victim.num_blocks, split so only the colder tail moves to CPU
        if max_blocks is not None and 0 < max_blocks < victim.num_blocks:
            split_at = victim.num_blocks - max_blocks
            self._split_node(victim, split_at)
            # After split, `victim` is now the lower tail node with `max_blocks` blocks

        needed_cpu = victim.num_blocks
        if self.allocator.free_cpu_blocks < needed_cpu:
            # Make space in CPU swap by dropping oldest CPU-swapped leaves
            self.evict_blocks(
                needed_cpu - self.allocator.free_cpu_blocks,
                policy="lru",
                tier=Tier.CPU_SWAP,
                current_step=current_step,
            )
        if self.allocator.free_cpu_blocks < needed_cpu:
            return 0

        new_cpu_ids: list[int] = []
        for gpu_bid in victim.block_ids:
            cpu_bid = self.allocator.swap_out_block(gpu_bid, step=current_step)
            if cpu_bid is None:
                # Rollback should never be needed given earlier checks, but guard defensively
                for rb in new_cpu_ids:
                    self.allocator.dec_ref(rb)
                return 0
            new_cpu_ids.append(cpu_bid)

        victim.block_ids = new_cpu_ids
        victim.tier = Tier.CPU_SWAP
        self.total_offloaded_blocks += len(new_cpu_ids)
        return len(new_cpu_ids)
