export interface GpuPreset {
  id: string;
  name: string;
  arch: string;
  memoryType: string;
  totalVramMib: number;
  usableVramMib: number;
  vramBwGbs: number;
  pcieBwGbs: number;
  smCount: number;
  maxClockMhz: number;
  powerCapW: number;
  supportsFlashAttn: boolean;
  supportsFp8: boolean;
  cpuCores: number;
  note: string;
}

export interface SlmSpec {
  id: string;
  displayName: string;
  paramsB: number;
  license: string;
  nLayers: number;
  nHeads: number;
  nKvHeads: number;
  headDim: number;
  maxContext: number;
  weightsMib: Record<"Q4_K_M" | "Q5_K_M" | "Q8_0", number>;
  ggufFile: string;
  notes: string;
}

export const GPU_PRESETS: GpuPreset[] = [
  {
    id: "rtx3050-4gb",
    name: "NVIDIA RTX 3050 Laptop (4 GB) — Profiled",
    arch: "Ampere sm_86",
    memoryType: "GDDR6",
    totalVramMib: 4096,
    usableVramMib: 3308,
    vramBwGbs: 166.3,
    pcieBwGbs: 6.6,
    smCount: 16,
    maxClockMhz: 2100,
    powerCapW: 35,
    supportsFlashAttn: true,
    supportsFp8: false,
    cpuCores: 8,
    note: "Live profiled baseline: 787 MiB WDDM/CUDA overhead, PCIe Gen3 x8 is 25.4x slower than VRAM.",
  },
  {
    id: "rtx4060-8gb",
    name: "NVIDIA RTX 4060 Laptop / Desktop (8 GB)",
    arch: "Ada sm_89",
    memoryType: "GDDR6",
    totalVramMib: 8192,
    usableVramMib: 7350,
    vramBwGbs: 256,
    pcieBwGbs: 12.5,
    smCount: 24,
    maxClockMhz: 2460,
    powerCapW: 115,
    supportsFlashAttn: true,
    supportsFp8: true,
    cpuCores: 8,
    note: "Comfortable 8 GB budget: runs 3B-7B Q4_K_M SLMs with large Radix prefix trees.",
  },
  {
    id: "rtx4090-24gb",
    name: "NVIDIA RTX 4090 (24 GB)",
    arch: "Ada sm_89",
    memoryType: "GDDR6X",
    totalVramMib: 24576,
    usableVramMib: 23400,
    vramBwGbs: 940,
    pcieBwGbs: 24.0,
    smCount: 128,
    maxClockMhz: 2520,
    powerCapW: 450,
    supportsFlashAttn: true,
    supportsFp8: true,
    cpuCores: 16,
    note: "High-concurrency consumer GPU: >300 tok/s on 1.5B-3B SLMs and deep GRPO groups.",
  },
  {
    id: "a100-80gb",
    name: "NVIDIA A100 SXM4 (80 GB HBM2e)",
    arch: "Ampere sm_80",
    memoryType: "HBM2e",
    totalVramMib: 81920,
    usableVramMib: 79800,
    vramBwGbs: 1935,
    pcieBwGbs: 26.0,
    smCount: 108,
    maxClockMhz: 1410,
    powerCapW: 400,
    supportsFlashAttn: true,
    supportsFp8: false,
    cpuCores: 32,
    note: "Datacenter HBM2e reference showing massive headroom compared to 4 GB edge GPUs.",
  },
  {
    id: "h100-80gb",
    name: "NVIDIA H100 SXM5 (80 GB HBM3)",
    arch: "Hopper sm_90",
    memoryType: "HBM3",
    totalVramMib: 81920,
    usableVramMib: 80000,
    vramBwGbs: 3200,
    pcieBwGbs: 50.0,
    smCount: 132,
    maxClockMhz: 1980,
    powerCapW: 700,
    supportsFlashAttn: true,
    supportsFp8: true,
    cpuCores: 64,
    note: "Flagship HBM3 + FP8 reference.",
  },
];

export const SLM_CATALOG: SlmSpec[] = [
  {
    id: "qwen2.5-1.5b",
    displayName: "Qwen2.5-1.5B-Instruct",
    paramsB: 1.54,
    license: "Apache-2.0",
    nLayers: 28,
    nHeads: 12,
    nKvHeads: 2,
    headDim: 128,
    maxContext: 32768,
    weightsMib: { Q4_K_M: 1065, Q5_K_M: 1230, Q8_0: 1810 },
    ggufFile: "qwen2.5-1.5b-instruct-q4_k_m.gguf",
    notes: "RTX 3050 4 GB sweet spot: 6:1 GQA (2 KV heads) + Apache-2.0 + ~102 tok/s.",
  },
  {
    id: "qwen2.5-3b",
    displayName: "Qwen2.5-3B-Instruct",
    paramsB: 3.09,
    license: "Qwen-Research",
    nLayers: 36,
    nHeads: 16,
    nKvHeads: 2,
    headDim: 128,
    maxContext: 32768,
    weightsMib: { Q4_K_M: 1980, Q5_K_M: 2310, Q8_0: 3290 },
    ggufFile: "qwen2.5-3b-instruct-q4_k_m.gguf",
    notes: "Best 3B reasoning fit on 4 GB VRAM thanks to 8:1 GQA (56k KV tokens in q8_0).",
  },
  {
    id: "qwen2.5-0.5b",
    displayName: "Qwen2.5-0.5B-Instruct",
    paramsB: 0.49,
    license: "Apache-2.0",
    nLayers: 24,
    nHeads: 14,
    nKvHeads: 2,
    headDim: 64,
    maxContext: 32768,
    weightsMib: { Q4_K_M: 398, Q5_K_M: 445, Q8_0: 645 },
    ggufFile: "qwen2.5-0.5b-instruct-q4_k_m.gguf",
    notes: "Ultra-fast RL rollouts (~252 tok/s) with >2.6 GiB free KV headroom.",
  },
  {
    id: "llama-3.2-1b",
    displayName: "Llama-3.2-1B-Instruct",
    paramsB: 1.24,
    license: "Llama-3.2",
    nLayers: 16,
    nHeads: 32,
    nKvHeads: 8,
    headDim: 64,
    maxContext: 131072,
    weightsMib: { Q4_K_M: 770, Q5_K_M: 870, Q8_0: 1260 },
    ggufFile: "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
    notes: "Fast 1B SLM with 8 KV heads.",
  },
  {
    id: "llama-3.2-3b",
    displayName: "Llama-3.2-3B-Instruct",
    paramsB: 3.21,
    license: "Llama-3.2",
    nLayers: 28,
    nHeads: 24,
    nKvHeads: 8,
    headDim: 128,
    maxContext: 131072,
    weightsMib: { Q4_K_M: 1930, Q5_K_M: 2230, Q8_0: 3260 },
    ggufFile: "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
    notes: "8 KV heads need Q8_0/Q4_0 KV quantization + Radix sharing on 4 GB VRAM.",
  },
  {
    id: "phi-4-mini",
    displayName: "Phi-4-mini-instruct (3.8B)",
    paramsB: 3.84,
    license: "MIT",
    nLayers: 32,
    nHeads: 24,
    nKvHeads: 8,
    headDim: 128,
    maxContext: 131072,
    weightsMib: { Q4_K_M: 2380, Q5_K_M: 2740, Q8_0: 3910 },
    ggufFile: "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
    notes: "MIT-licensed 3.8B SLM; tight ~648 MiB KV budget on RTX 3050 4 GB.",
  },
  {
    id: "qwen3-1.7b",
    displayName: "Qwen3-1.7B",
    paramsB: 1.72,
    license: "Apache-2.0",
    nLayers: 28,
    nHeads: 16,
    nKvHeads: 8,
    headDim: 128,
    maxContext: 40960,
    weightsMib: { Q4_K_M: 1190, Q5_K_M: 1390, Q8_0: 1950 },
    ggufFile: "Qwen3-1.7B-Q8_0.gguf",
    notes: "CoT/thinking SLM; benefits sharply from Q8_0 KV + Radix prefix reuse.",
  },
  {
    id: "smollm2-1.7b",
    displayName: "SmolLM2-1.7B-Instruct",
    paramsB: 1.71,
    license: "Apache-2.0",
    nLayers: 24,
    nHeads: 32,
    nKvHeads: 32,
    headDim: 64,
    maxContext: 8192,
    weightsMib: { Q4_K_M: 1055, Q5_K_M: 1210, Q8_0: 1740 },
    ggufFile: "SmolLM2-1.7B-Instruct-Q4_K_M.gguf",
    notes: "Full MHA (32 KV heads) uses 6.8x more KV memory than Qwen2.5-1.5B.",
  },
];

const KV_BPE: Record<"fp16" | "q8_0" | "q4_0", number> = {
  fp16: 2.0,
  q8_0: 1.0625,
  q4_0: 0.5625,
};

export interface ComputedBudget {
  fitsAllGpu: boolean;
  driverOverheadMib: number;
  weightsMib: number;
  scratchMib: number;
  kvBudgetMib: number;
  kvBytesPerTok: number;
  maxKvBlocks: number;
  maxKvTokens: number;
  estDecodeTokS: number;
  recommendedSlots: number;
  recommendedCtx: number;
  llamaServerCmd: string;
}

export function computeBudget(
  gpu: GpuPreset,
  slm: SlmSpec,
  weightQuant: "Q4_K_M" | "Q5_K_M" | "Q8_0",
  kvQuant: "fp16" | "q8_0" | "q4_0",
  targetSlots: number,
  blockSize = 16
): ComputedBudget {
  const scratchMib = 280;
  const driverOverheadMib = Math.max(gpu.totalVramMib - gpu.usableVramMib, 0);
  const weightsMib = slm.weightsMib[weightQuant];
  const kvBudgetMib = gpu.usableVramMib - weightsMib - scratchMib;
  const fitsAllGpu = kvBudgetMib >= 64;
  const kvBytesPerTok = 2 * slm.nLayers * slm.nKvHeads * slm.headDim * KV_BPE[kvQuant];
  const kvBytesPerBlock = kvBytesPerTok * blockSize;
  const maxKvBlocks = fitsAllGpu ? Math.floor((kvBudgetMib * 1024 * 1024) / kvBytesPerBlock) : 0;
  const maxKvTokens = maxKvBlocks * blockSize;

  const effBw = Math.max(gpu.vramBwGbs * 0.72, 1) * 1e9;
  const decodeMs = ((weightsMib * 1024 * 1024 + kvBytesPerTok * 512) / effBw) * 1000 + 0.45;
  const estDecodeTokS = Math.round((1000 / Math.max(decodeMs, 0.01)) * 10) / 10;

  const safeTokens = Math.floor(maxKvTokens * 0.8);
  const recommendedSlots = fitsAllGpu ? Math.max(1, Math.min(targetSlots, Math.floor(safeTokens / 512))) : 2;
  const rawCtx = fitsAllGpu
    ? Math.min(safeTokens, recommendedSlots * 2048, 16384, slm.maxContext)
    : 2048;
  const recommendedCtx = Math.max(1024, Math.floor(rawCtx / 512) * 512);
  const ngl = fitsAllGpu
    ? 99
    : Math.max(1, Math.floor(slm.nLayers * Math.min((gpu.usableVramMib - 512) / weightsMib, 0.9)));
  const isTight = gpu.usableVramMib <= 3600;
  const llamaKv = kvQuant === "fp16" ? "f16" : kvQuant;

  const cmd = [
    "llama-server",
    `-m models/${slm.ggufFile}`,
    "--host 127.0.0.1 --port 8080",
    `-ngl ${ngl}`,
    `-c ${recommendedCtx}`,
    `-np ${recommendedSlots}`,
    `-b ${isTight ? 512 : 1024} -ub ${isTight ? 256 : 512}`,
    `-t ${gpu.cpuCores}`,
    `-ctk ${llamaKv} -ctv ${llamaKv}`,
    "--cache-reuse 256 --slot-prompt-similarity 0.50",
    gpu.supportsFlashAttn ? "-fa on" : "",
    "--cont-batching",
  ]
    .filter(Boolean)
    .join(" ");

  return {
    fitsAllGpu,
    driverOverheadMib,
    weightsMib,
    scratchMib,
    kvBudgetMib: Math.max(kvBudgetMib, 0),
    kvBytesPerTok,
    maxKvBlocks,
    maxKvTokens,
    estDecodeTokS,
    recommendedSlots,
    recommendedCtx,
    llamaServerCmd: cmd,
  };
}
