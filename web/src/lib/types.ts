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

export interface BottleneckBreakdown {
  queue_wait_pct: number;
  pcie_swap_pct: number;
  prefill_compute_pct: number;
  decode_vram_bw_pct: number;
  preemption_penalty_pct: number;
  host_verifier_pct: number;
  primary_bottleneck: string;
  recommendation: string;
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
  mean_qps?: number;
  mean_per_req_tok_s?: number;
  mean_ttft_p50_ms?: number;
  mean_ttft_p95_ms?: number;
  mean_ttft_p99_ms?: number;
  mean_itl_p95_ms?: number;
  mean_itl_p99_ms?: number;
  mean_tpot_ms?: number;
  mean_evictions?: number;
  mean_peak_active_kv_pct?: number;
  bottleneck_breakdown?: BottleneckBreakdown;
}

export interface SchedulerRunDoc {
  id: string;
  device_id: string;
  timestamp: number;
  has_trace?: boolean;
  trace_events_count?: number;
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
  format_reward?: number;
  correctness_reward?: number;
  prompt_ms?: number;
  predicted_ms?: number;
  verify_ms?: number;
  truncated?: boolean;
}

export interface GrpoRunDoc {
  id: string;
  device_id: string;
  timestamp: number;
  model_id: string;
  gpu_name: string;
  backend: string;
  has_trace?: boolean;
  trace_events_count?: number;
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
    qps?: number;
    useful_rollouts_per_sec?: number;
    zero_variance_group_rate?: number;
    mean_format_reward?: number;
    mean_correctness_reward?: number;
    truncation_rate?: number;
    mean_cot_tokens?: number;
    p95_cot_tokens?: number;
    ttft_p50_ms?: number;
    ttft_p95_ms?: number;
    ttft_p99_ms?: number;
    tpot_mean_ms?: number;
    verify_mean_ms?: number;
    bottleneck_breakdown?: BottleneckBreakdown;
  };
  samples: RolloutSampleDoc[];
}

export interface PerfettoEvent {
  name: string;
  cat?: string;
  ph: string;
  ts?: number;
  dur?: number;
  pid: number;
  tid?: number;
  args?: Record<string, unknown>;
}

export interface PerfettoTraceDoc {
  displayTimeUnit?: string;
  otherData?: Record<string, unknown>;
  traceEvents: PerfettoEvent[];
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
