export interface TelemetryPoint {
  timestamp: number;
  gpu_available: boolean;
  gpu_name: string;
  memory_type: string;
  gpu_util_pct: number;
  gpu_mem_ctrl_util_pct: number;
  vram_used_mib: number;
  vram_free_mib: number;
  vram_total_mib: number;
  vram_util_pct: number;
  gpu_temp_c: number;
  gpu_power_w: number;
  gpu_power_limit_w: number;
  gpu_sm_clock_mhz: number;
  gpu_mem_clock_mhz: number;
  pcie_tx_mbs: number;
  pcie_rx_mbs: number;
  cpu_util_pct: number;
  cpu_cores_physical: number;
  cpu_cores_logical: number;
  ram_used_gib: number;
  ram_available_gib: number;
  ram_total_gib: number;
  ram_util_pct: number;
  gpu_processes: Array<{ pid: number; name: string; vram_mib: number }>;
  llama_online: boolean;
  llama_slots_total: number;
  llama_slots_busy: number;
  llama_cached_tokens: number;
}

export interface PolicySummary {
  policy_name: string;
  mean_reward: number;
  mean_throughput_tok_s: number;
  mean_prefix_hit_rate: number;
  mean_p95_latency_ms: number;
  mean_preemptions: number;
  mean_completed_requests: number;
  mean_pcie_mib: number;
  mean_gpu_util: number;
}

export interface SchedulerRunDoc {
  id: string;
  device_id: string;
  timestamp: number;
  report: {
    algorithm: string;
    model_id: string;
    gpu_name: string;
    gpu_blocks: number;
    cpu_swap_blocks: number;
    train_episodes: number;
    eval_episodes: number;
    train_reward_start: number;
    train_reward_end: number;
    summaries: PolicySummary[];
  };
}

export interface RolloutSampleDoc {
  task_id: string;
  task_type: string;
  rollout_idx: number;
  arm_name: string;
  slot_id: number;
  prompt: string;
  completion: string;
  reward: number;
  advantage: number;
  exact_match: boolean;
  reason: string;
  prompt_tokens: number;
  cached_tokens: number;
  predicted_tokens: number;
  decode_tok_s: number;
}

export interface GrpoRunDoc {
  id: string;
  device_id: string;
  timestamp: number;
  model_id: string;
  gpu_name: string;
  backend: string;
  summary: {
    num_tasks: number;
    group_size: number;
    total_rollouts: number;
    mean_reward: number;
    pass_at_1: number;
    pass_at_g: number;
    mean_prefix_cache_ratio: number;
    total_cached_tokens: number;
    total_prompt_tokens: number;
    mean_decode_tok_s: number;
    radix_tree_hit_rate: number;
  };
  samples: RolloutSampleDoc[];
}

export interface OverviewResponse {
  mongodb_connected: boolean;
  db_name: string;
  counts: {
    telemetry: number;
    scheduler_runs: number;
    grpo_runs: number;
  };
  hardware_profile: Record<string, unknown> | null;
  telemetry: TelemetryPoint[];
  scheduler_runs: SchedulerRunDoc[];
  grpo_runs: GrpoRunDoc[];
}
