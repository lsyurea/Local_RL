"""PagedAttention KV-cache physical block allocator with Copy-on-Write and CPU swap.

Models fixed-size KV blocks mapped from per-sequence logical block tables to
physical GPU VRAM blocks (plus an optional bounded CPU RAM swap pool). Eliminates
external fragmentation and enables zero-copy prefix sharing for GRPO group rollouts.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum


class Tier(str, Enum):
    """Physical residency tier for a KV cache block."""

    GPU = "gpu"
    CPU_SWAP = "cpu_swap"


@dataclass
class PhysicalBlock:
    """Single fixed-size KV cache page in GPU VRAM or host swap RAM."""

    block_id: int
    tier: Tier
    block_size: int
    ref_count: int = 0
    num_tokens: int = 0
    last_access_step: int = 0
    access_count: int = 0


@dataclass
class BlockTable:
    """Logical-to-physical block mapping owned by a single active sequence."""

    seq_id: int
    block_size: int
    block_ids: list[int] = field(default_factory=list)
    num_tokens: int = 0

    @property
    def num_blocks(self) -> int:
        return len(self.block_ids)

    @property
    def capacity_tokens(self) -> int:
        return len(self.block_ids) * self.block_size

    @property
    def internal_fragmentation_tokens(self) -> int:
        return max(self.capacity_tokens - self.num_tokens, 0)

    def logical_to_physical(self, logical_idx: int) -> int:
        return self.block_ids[logical_idx]


class PagedKVAllocator:
    """PagedAttention physical block pool with CoW forking and bounded CPU swap."""

    def __init__(
        self,
        num_gpu_blocks: int,
        num_cpu_blocks: int = 0,
        block_size: int = 16,
        bytes_per_block: float = 229376.0,
    ) -> None:
        if num_gpu_blocks < 0 or num_cpu_blocks < 0:
            raise ValueError("Block counts must be non-negative.")
        if block_size <= 0:
            raise ValueError("block_size must be positive.")

        self.num_gpu_blocks = num_gpu_blocks
        self.num_cpu_blocks = num_cpu_blocks
        self.block_size = block_size
        self.bytes_per_block = bytes_per_block

        self._blocks: dict[int, PhysicalBlock] = {}
        self._free_gpu: deque[int] = deque()
        self._free_cpu: deque[int] = deque()

        for bid in range(num_gpu_blocks):
            self._blocks[bid] = PhysicalBlock(bid, Tier.GPU, block_size)
            self._free_gpu.append(bid)

        for offset in range(num_cpu_blocks):
            bid = num_gpu_blocks + offset
            self._blocks[bid] = PhysicalBlock(bid, Tier.CPU_SWAP, block_size)
            self._free_cpu.append(bid)

        # Telemetry counters
        self.total_allocations: int = 0
        self.cow_splits: int = 0
        self.total_swap_out_blocks: int = 0
        self.total_swap_in_blocks: int = 0

    @property
    def free_gpu_blocks(self) -> int:
        return len(self._free_gpu)

    @property
    def used_gpu_blocks(self) -> int:
        return self.num_gpu_blocks - len(self._free_gpu)

    @property
    def free_cpu_blocks(self) -> int:
        return len(self._free_cpu)

    @property
    def used_cpu_blocks(self) -> int:
        return self.num_cpu_blocks - len(self._free_cpu)

    @property
    def gpu_utilization(self) -> float:
        if self.num_gpu_blocks == 0:
            return 1.0
        return self.used_gpu_blocks / self.num_gpu_blocks

    @property
    def cpu_utilization(self) -> float:
        if self.num_cpu_blocks == 0:
            return 0.0
        return self.used_cpu_blocks / self.num_cpu_blocks

    @property
    def total_pcie_d2h_bytes(self) -> float:
        return self.total_swap_out_blocks * self.bytes_per_block

    @property
    def total_pcie_h2d_bytes(self) -> float:
        return self.total_swap_in_blocks * self.bytes_per_block

    def get_block(self, block_id: int) -> PhysicalBlock:
        return self._blocks[block_id]

    def can_allocate_gpu(self, count: int) -> bool:
        return len(self._free_gpu) >= count

    def allocate_gpu_block(self, num_tokens: int = 0, step: int = 0) -> int | None:
        """Allocate a single physical block from GPU VRAM, or None if OOM."""
        if not self._free_gpu:
            return None
        bid = self._free_gpu.popleft()
        blk = self._blocks[bid]
        blk.ref_count = 1
        blk.num_tokens = num_tokens
        blk.last_access_step = step
        blk.access_count = 1
        self.total_allocations += 1
        return bid

    def allocate_cpu_block(self, num_tokens: int = 0, step: int = 0) -> int | None:
        """Allocate a single physical block from host CPU swap RAM, or None if full."""
        if not self._free_cpu:
            return None
        bid = self._free_cpu.popleft()
        blk = self._blocks[bid]
        blk.ref_count = 1
        blk.num_tokens = num_tokens
        blk.last_access_step = step
        blk.access_count = 1
        return bid

    def inc_ref(self, block_id: int, step: int | None = None) -> None:
        blk = self._blocks[block_id]
        if blk.ref_count <= 0:
            raise RuntimeError(f"Cannot increment ref_count on free block {block_id}.")
        blk.ref_count += 1
        blk.access_count += 1
        if step is not None:
            blk.last_access_step = step

    def dec_ref(self, block_id: int) -> None:
        blk = self._blocks[block_id]
        if blk.ref_count <= 0:
            raise RuntimeError(f"Double-free detected on block {block_id}.")
        blk.ref_count -= 1
        if blk.ref_count == 0:
            blk.num_tokens = 0
            blk.access_count = 0
            if blk.tier == Tier.GPU:
                self._free_gpu.append(block_id)
            else:
                self._free_cpu.append(block_id)

    def create_block_table(
        self,
        seq_id: int,
        initial_block_ids: list[int] | None = None,
        num_tokens: int = 0,
        step: int = 0,
    ) -> BlockTable:
        """Create a BlockTable referencing already-allocated physical GPU blocks."""
        bids = list(initial_block_ids) if initial_block_ids else []
        for bid in bids:
            blk = self._blocks[bid]
            if blk.tier != Tier.GPU:
                raise ValueError(f"Active BlockTable block {bid} must reside on GPU.")
            self.inc_ref(bid, step=step)
        return BlockTable(seq_id=seq_id, block_size=self.block_size, block_ids=bids, num_tokens=num_tokens)

    def fork_block_table(self, src: BlockTable, new_seq_id: int, step: int = 0) -> BlockTable:
        """Zero-copy Copy-on-Write fork for GRPO group rollouts or beam branching."""
        for bid in src.block_ids:
            self.inc_ref(bid, step=step)
        return BlockTable(
            seq_id=new_seq_id,
            block_size=self.block_size,
            block_ids=list(src.block_ids),
            num_tokens=src.num_tokens,
        )

    def append_token(self, table: BlockTable, step: int = 0) -> tuple[bool, bool]:
        """Append 1 decoded token to a sequence, handling block growth and CoW splits.

        Returns ``(success, cow_triggered)``.
        """
        needs_new_block = (table.num_tokens % self.block_size) == 0
        if needs_new_block:
            bid = self.allocate_gpu_block(num_tokens=1, step=step)
            if bid is None:
                return False, False
            table.block_ids.append(bid)
            table.num_tokens += 1
            return True, False

        last_bid = table.block_ids[-1]
        last_blk = self._blocks[last_bid]
        if last_blk.ref_count > 1:
            # Copy-on-Write: split the shared partial block into a private GPU block
            new_bid = self.allocate_gpu_block(num_tokens=(table.num_tokens % self.block_size) + 1, step=step)
            if new_bid is None:
                return False, False
            self.dec_ref(last_bid)
            table.block_ids[-1] = new_bid
            table.num_tokens += 1
            self.cow_splits += 1
            return True, True

        last_blk.num_tokens = (table.num_tokens % self.block_size) + 1
        last_blk.last_access_step = step
        table.num_tokens += 1
        return True, False

    def release_block_table(self, table: BlockTable) -> None:
        """Release all block references held by a completed or preempted sequence."""
        for bid in table.block_ids:
            self.dec_ref(bid)
        table.block_ids.clear()
        table.num_tokens = 0

    def swap_out_block(self, gpu_block_id: int, step: int = 0) -> int | None:
        """Swap an exclusively cached GPU block (`ref_count == 1`) out to CPU swap RAM."""
        src = self._blocks[gpu_block_id]
        if src.tier != Tier.GPU:
            raise ValueError(f"Block {gpu_block_id} is not on GPU.")
        if src.ref_count != 1:
            return None
        cpu_bid = self.allocate_cpu_block(num_tokens=src.num_tokens, step=step)
        if cpu_bid is None:
            return None
        dst = self._blocks[cpu_bid]
        dst.access_count = src.access_count
        dst.last_access_step = src.last_access_step
        self.dec_ref(gpu_block_id)
        self.total_swap_out_blocks += 1
        return cpu_bid

    def swap_in_block(self, cpu_block_id: int, step: int = 0) -> int | None:
        """Promote a CPU-swapped cached block (`ref_count == 1`) back to GPU VRAM."""
        src = self._blocks[cpu_block_id]
        if src.tier != Tier.CPU_SWAP:
            raise ValueError(f"Block {cpu_block_id} is not in CPU swap.")
        if src.ref_count != 1:
            return None
        gpu_bid = self.allocate_gpu_block(num_tokens=src.num_tokens, step=step)
        if gpu_bid is None:
            return None
        dst = self._blocks[gpu_bid]
        dst.access_count = src.access_count + 1
        dst.last_access_step = step
        self.dec_ref(cpu_block_id)
        self.total_swap_in_blocks += 1
        return gpu_bid
