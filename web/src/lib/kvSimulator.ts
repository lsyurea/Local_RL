/**
 * Pure TypeScript interactive PagedAttention + RadixAttention KV-cache simulator
 * mirroring Local_RL's Python KVSchedulerEnv for real-time visual exploration.
 */

export type SimPolicy = "fcfs_lru" | "radix_lru" | "radix_cpu_offload" | "rl_reinforce";

export type BlockState = "free" | "active_shared" | "active_private" | "cached_radix" | "cpu_swapped";

export interface SimBlockCell {
  id: number;
  state: BlockState;
  familyId: number; // 0..3 shared families, -1 cold one-shot
  refCount: number;
}

export interface RadixTreeSummary {
  familyId: number;
  label: string;
  cachedBlocks: number;
  lockedRefs: number;
  tier: "GPU" | "CPU" | "EVICTED";
  hits: number;
}

export interface SimRequest {
  id: number;
  familyId: number; // -1 for cold burst
  sharedBlocks: number;
  uniqueBlocks: number;
  decodeTarget: number;
  decoded: number;
  arrivalStep: number;
  activeBlocks: number[];
  cachedMatched: number;
}

export interface SimSnapshot {
  step: number;
  policy: SimPolicy;
  gpuBlocks: SimBlockCell[];
  cpuUsed: number;
  cpuTotal: number;
  radixNodes: RadixTreeSummary[];
  runningCount: number;
  waitingCount: number;
  completedCount: number;
  prefixHitRate: number;
  effectiveTokS: number;
  preemptions: number;
  pcieMib: number;
  lastEvent: string;
}

const FAMILY_LABELS = [
  "GRPO-Countdown (sys+prompt)",
  "GRPO-Boolean (sys+prompt)",
  "GRPO-JSON (sys+prompt)",
  "Multi-Turn Agent (tools+hist)",
];

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class InteractiveKVSimulator {
  readonly numGpuBlocks = 56;
  readonly numCpuBlocks = 36;
  readonly maxRunning = 6;
  readonly policy: SimPolicy;

  private rng: () => number;
  private stepIdx = 0;
  private blocks: SimBlockCell[] = [];
  private cpuSwapByFamily: Record<number, number> = {};
  private radixMeta: Record<number, { blocks: number[]; locked: number; hits: number; lastStep: number }> = {};
  private queue: SimRequest[] = [];
  private waiting: SimRequest[] = [];
  private running: SimRequest[] = [];
  private completed = 0;
  private totalQueriedBlocks = 0;
  private totalHitBlocks = 0;
  private totalDecodedTokens = 0;
  private simTimeMs = 0;
  private preemptions = 0;
  private pcieBlocks = 0;
  private lastEvent = "Ready — press Play or Step to watch Paged + Radix KV allocation.";

  constructor(policy: SimPolicy, seed = 42) {
    this.policy = policy;
    this.rng = mulberry32(seed);
    this.reset(seed);
  }

  reset(seed = 42): SimSnapshot {
    this.rng = mulberry32(seed);
    this.stepIdx = 0;
    this.blocks = Array.from({ length: this.numGpuBlocks }, (_, id) => ({
      id,
      state: "free",
      familyId: -1,
      refCount: 0,
    }));
    this.cpuSwapByFamily = {};
    this.radixMeta = {};
    for (let f = 0; f < 4; f++) {
      this.radixMeta[f] = { blocks: [], locked: 0, hits: 0, lastStep: -1 };
    }
    this.waiting = [];
    this.running = [];
    this.completed = 0;
    this.totalQueriedBlocks = 0;
    this.totalHitBlocks = 0;
    this.totalDecodedTokens = 0;
    this.simTimeMs = 0;
    this.preemptions = 0;
    this.pcieBlocks = 0;
    this.queue = this.buildWorkload();
    this.ingestArrivals();
    this.lastEvent = `Initialized ${this.numGpuBlocks}-block GPU VRAM pool (${this.policy}).`;
    return this.snapshot();
  }

  private buildWorkload(): SimRequest[] {
    const reqs: SimRequest[] = [];
    let id = 0;
    let cursor = 0;
    while (reqs.length < 48) {
      const r = this.rng();
      if (r < 0.3) {
        reqs.push({
          id: id++,
          familyId: -1,
          sharedBlocks: 0,
          uniqueBlocks: 6 + Math.floor(this.rng() * 5),
          decodeTarget: 32 + Math.floor(this.rng() * 40),
          decoded: 0,
          arrivalStep: cursor,
          activeBlocks: [],
          cachedMatched: 0,
        });
        cursor += this.rng() < 0.5 ? 1 : 0;
      } else {
        const fam = Math.floor(this.rng() * 4);
        const g = Math.min(4, 48 - reqs.length);
        for (let m = 0; m < g; m++) {
          reqs.push({
            id: id++,
            familyId: fam,
            sharedBlocks: 6 + (fam % 3),
            uniqueBlocks: 2 + Math.floor(this.rng() * 3),
            decodeTarget: 32 + Math.floor(this.rng() * 44),
            decoded: 0,
            arrivalStep: cursor + Math.floor(m / 2),
            activeBlocks: [],
            cachedMatched: 0,
          });
        }
        cursor += 2;
      }
    }
    return reqs.sort((a, b) => a.arrivalStep - b.arrivalStep || a.id - b.id);
  }

  private ingestArrivals(): void {
    while (this.queue.length > 0 && this.queue[0].arrivalStep <= this.stepIdx) {
      this.waiting.push(this.queue.shift()!);
    }
  }

  private freeGpuIds(): number[] {
    return this.blocks.filter((b) => b.state === "free").map((b) => b.id);
  }

  private usedCpuBlocks(): number {
    return Object.values(this.cpuSwapByFamily).reduce((a, b) => a + b, 0);
  }

  private evictCachedBlocks(needed: number, allowOffload: boolean): number {
    let freed = 0;
    // Evict cold cached blocks first, then oldest unlocked family radix entries
    const unlockedFams = Object.entries(this.radixMeta)
      .filter(([, meta]) => meta.locked === 0 && meta.blocks.length > 0)
      .sort((a, b) => a[1].lastStep - b[1].lastStep);

    for (const [famStr, meta] of unlockedFams) {
      if (freed >= needed) break;
      const fam = Number(famStr);
      const count = meta.blocks.length;
      if (allowOffload && this.usedCpuBlocks() + count <= this.numCpuBlocks) {
        this.cpuSwapByFamily[fam] = (this.cpuSwapByFamily[fam] || 0) + count;
        this.pcieBlocks += count;
        this.simTimeMs += count * 0.45;
      }
      for (const bid of meta.blocks) {
        this.blocks[bid] = { id: bid, state: "free", familyId: -1, refCount: 0 };
      }
      meta.blocks = [];
      freed += count;
    }
    return freed;
  }

  private admit(idx: number): boolean {
    const req = this.waiting[idx];
    if (!req) return false;
    const fam = req.familyId;
    const meta = fam >= 0 ? this.radixMeta[fam] : null;

    let matchedGpu: number[] = [];
    let promotedCpu = 0;
    if (meta && meta.blocks.length > 0) {
      matchedGpu = [...meta.blocks];
    } else if (fam >= 0 && (this.cpuSwapByFamily[fam] || 0) > 0) {
      promotedCpu = this.cpuSwapByFamily[fam];
    }

    const totalPromptBlocks = req.sharedBlocks + req.uniqueBlocks;
    const needNew = totalPromptBlocks - matchedGpu.length;
    const allowOffload = this.policy === "radix_cpu_offload";

    if (this.freeGpuIds().length < needNew + 1) {
      this.evictCachedBlocks(needNew + 1 - this.freeGpuIds().length, allowOffload);
    }
    const freeIds = this.freeGpuIds();
    if (freeIds.length < needNew + 1) {
      return false;
    }

    this.waiting.splice(idx, 1);
    const allocIds = freeIds.slice(0, needNew);

    if (promotedCpu > 0 && meta) {
      const promoIds = allocIds.slice(0, Math.min(promotedCpu, allocIds.length));
      meta.blocks = promoIds;
      this.cpuSwapByFamily[fam] = 0;
      this.pcieBlocks += promoIds.length;
      this.simTimeMs += promoIds.length * 0.45;
      for (const bid of promoIds) {
        this.blocks[bid] = { id: bid, state: "active_shared", familyId: fam, refCount: 2 };
      }
      matchedGpu = promoIds;
    }

    if (meta && meta.blocks.length === 0 && req.sharedBlocks > 0) {
      const sharedIds = allocIds.slice(0, req.sharedBlocks);
      meta.blocks = sharedIds;
      for (const bid of sharedIds) {
        this.blocks[bid] = { id: bid, state: "active_shared", familyId: fam, refCount: 2 };
      }
      for (const bid of allocIds.slice(req.sharedBlocks)) {
        this.blocks[bid] = { id: bid, state: "active_private", familyId: fam, refCount: 1 };
      }
    } else {
      for (const bid of matchedGpu) {
        this.blocks[bid].state = "active_shared";
        this.blocks[bid].refCount += 1;
      }
      const uniqueIds = promotedCpu > 0 ? allocIds.slice(matchedGpu.length) : allocIds;
      for (const bid of uniqueIds) {
        this.blocks[bid] = { id: bid, state: "active_private", familyId: fam, refCount: 1 };
      }
    }

    if (meta) {
      meta.locked += 1;
      meta.hits += matchedGpu.length > 0 ? 1 : 0;
      meta.lastStep = this.stepIdx;
    }

    req.activeBlocks = [...matchedGpu, ...(promotedCpu > 0 ? allocIds.slice(matchedGpu.length) : allocIds)];
    req.cachedMatched = matchedGpu.length;
    this.totalQueriedBlocks += totalPromptBlocks;
    this.totalHitBlocks += matchedGpu.length;
    const uncachedToks = Math.max(totalPromptBlocks - matchedGpu.length, 0) * 16;
    this.simTimeMs += uncachedToks * 0.14 + 2.0;
    this.running.push(req);
    this.lastEvent = `Admitted req #${req.id} (${fam >= 0 ? `Fam ${fam}` : "Cold"}) — Radix hit ${matchedGpu.length}/${totalPromptBlocks} blocks.`;
    return true;
  }

  private pickWaitingIndex(): number {
    if (this.policy === "fcfs_lru") return 0;
    let bestIdx = 0;
    let bestScore = -1;
    this.waiting.forEach((req, idx) => {
      const fam = req.familyId;
      const hitGpu = fam >= 0 ? this.radixMeta[fam].blocks.length : 0;
      const hitCpu = fam >= 0 ? this.cpuSwapByFamily[fam] || 0 : 0;
      const ratio = (hitGpu + 0.65 * hitCpu) / Math.max(req.sharedBlocks + req.uniqueBlocks, 1);
      const age = Math.min((this.stepIdx - req.arrivalStep) * 0.02, 0.3);
      const score = ratio + age;
      if (score > bestScore) {
        bestScore = score;
        bestIdx = idx;
      }
    });
    return bestIdx;
  }

  private releaseReq(req: SimRequest): void {
    const fam = req.familyId;
    const meta = fam >= 0 ? this.radixMeta[fam] : null;
    const sharedSet = new Set(meta ? meta.blocks : []);
    if (meta && meta.locked > 0) meta.locked -= 1;

    for (const bid of req.activeBlocks) {
      const cell = this.blocks[bid];
      if (!cell) continue;
      if (sharedSet.has(bid)) {
        cell.refCount = Math.max(1, cell.refCount - 1);
        cell.state = meta && meta.locked > 0 ? "active_shared" : "cached_radix";
      } else {
        this.blocks[bid] = { id: bid, state: "free", familyId: -1, refCount: 0 };
      }
    }
    req.activeBlocks = [];
  }

  step(): SimSnapshot {
    if (this.isDone()) return this.snapshot();

    const activeCount = this.blocks.filter((b) => b.state === "active_shared" || b.state === "active_private").length;
    const activeUtil = activeCount / this.numGpuBlocks;
    const watermark = this.policy === "rl_reinforce" ? 0.78 : this.policy === "radix_lru" ? 0.82 : 1.0;

    if (this.waiting.length > 0 && this.running.length < this.maxRunning) {
      if (activeUtil < watermark || this.running.length === 0) {
        this.admit(this.pickWaitingIndex());
      } else {
        this.lastEvent = `Held admission (${Math.round(activeUtil * 100)}% active VRAM) — prioritizing decode to avoid OOM preemption.`;
      }
    }

    // Advance decode by 8 tokens per active request
    if (this.running.length > 0) {
      this.simTimeMs += 8 * (9.5 + this.running.length * 0.45);
      for (let i = this.running.length - 1; i >= 0; i--) {
        const req = this.running[i];
        const prevBlocks = Math.floor(req.decoded / 16);
        req.decoded += 8;
        this.totalDecodedTokens += 8;
        const nextBlocks = Math.floor(req.decoded / 16);
        if (nextBlocks > prevBlocks) {
          if (this.freeGpuIds().length === 0) {
            this.evictCachedBlocks(2, this.policy === "radix_cpu_offload");
          }
          const free = this.freeGpuIds();
          if (free.length > 0) {
            const bid = free[0];
            this.blocks[bid] = { id: bid, state: "active_private", familyId: req.familyId, refCount: 1 };
            req.activeBlocks.push(bid);
          } else {
            // OOM preemption!
            const victim = this.running.pop()!;
            this.releaseReq(victim);
            victim.decoded = 0;
            this.waiting.unshift(victim);
            this.preemptions += 1;
            this.lastEvent = `OOM preemption on req #${victim.id} — reclaimed VRAM blocks under 4 GB wall!`;
            continue;
          }
        }
        if (req.decoded >= req.decodeTarget) {
          this.running.splice(i, 1);
          this.releaseReq(req);
          this.completed += 1;
        }
      }
    } else {
      this.simTimeMs += 4.0;
    }

    this.stepIdx += 1;
    this.ingestArrivals();
    return this.snapshot();
  }

  isDone(): boolean {
    return this.queue.length === 0 && this.waiting.length === 0 && this.running.length === 0;
  }

  snapshot(): SimSnapshot {
    const radixNodes: RadixTreeSummary[] = [0, 1, 2, 3].map((f) => {
      const m = this.radixMeta[f];
      const cpuB = this.cpuSwapByFamily[f] || 0;
      const tier = m.blocks.length > 0 ? "GPU" : cpuB > 0 ? "CPU" : "EVICTED";
      return {
        familyId: f,
        label: FAMILY_LABELS[f],
        cachedBlocks: m.blocks.length > 0 ? m.blocks.length : cpuB,
        lockedRefs: m.locked,
        tier,
        hits: m.hits,
      };
    });

    return {
      step: this.stepIdx,
      policy: this.policy,
      gpuBlocks: this.blocks.map((b) => ({ ...b })),
      cpuUsed: this.usedCpuBlocks(),
      cpuTotal: this.numCpuBlocks,
      radixNodes,
      runningCount: this.running.length,
      waitingCount: this.waiting.length,
      completedCount: this.completed,
      prefixHitRate: this.totalQueriedBlocks > 0 ? this.totalHitBlocks / this.totalQueriedBlocks : 0,
      effectiveTokS: this.simTimeMs > 0 ? this.totalDecodedTokens / (this.simTimeMs / 1000) : 0,
      preemptions: this.preemptions,
      pcieMib: Math.round(this.pcieBlocks * 0.45 * 100) / 100,
      lastEvent: this.lastEvent,
    };
  }
}
