"""Training and evaluation harness comparing baselines vs. RL policies on KVSchedulerEnv."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from local_rl.rl_env.agents import (
    DoubleDQNAgent,
    FCFSBaselinePolicy,
    Policy,
    RadixLRUPolicy,
    RadixOffloadHeuristicPolicy,
    RandomPolicy,
    REINFORCEAgent,
)
from local_rl.rl_env.scheduler_env import EpisodeMetrics, KVSchedulerConfig, KVSchedulerEnv


@dataclass(frozen=True)
class PolicyEvalSummary:
    """Averaged evaluation & MLOps metrics across held-out workload seeds."""

    policy_name: str
    mean_reward: float
    mean_throughput_tok_s: float
    mean_prefix_hit_rate: float
    mean_p95_latency_ms: float
    mean_preemptions: float
    mean_completed_requests: float
    mean_pcie_mib: float
    mean_gpu_util: float
    mean_qps: float = 0.0
    mean_per_req_tok_s: float = 0.0
    mean_ttft_p50_ms: float = 0.0
    mean_ttft_p95_ms: float = 0.0
    mean_ttft_p99_ms: float = 0.0
    mean_itl_p95_ms: float = 0.0
    mean_itl_p99_ms: float = 0.0
    mean_tpot_ms: float = 0.0
    mean_evictions: float = 0.0
    mean_peak_active_kv_pct: float = 0.0
    bottleneck_breakdown: dict[str, Any] = None  # type: ignore[assignment]


@dataclass(frozen=True)
class BenchmarkReport:
    """Complete training curve, held-out comparison, and optional Perfetto trace."""

    algorithm: str
    model_id: str
    gpu_name: str
    gpu_blocks: int
    cpu_swap_blocks: int
    train_episodes: int
    eval_episodes: int
    train_reward_start: float
    train_reward_end: float
    summaries: list[PolicyEvalSummary]
    perfetto_trace: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Keep report JSON compact by omitting trace unless explicitly exported
        d.pop("perfetto_trace", None)
        return d


def evaluate_policy(
    env: KVSchedulerEnv,
    policy: Policy,
    eval_seeds: list[int],
    capture_first_trace: bool = False,
) -> tuple[PolicyEvalSummary, dict[str, Any] | None]:
    metrics_list: list[EpisodeMetrics] = []
    captured_trace: dict[str, Any] | None = None
    for idx, seed in enumerate(eval_seeds):
        rec = capture_first_trace and idx == 0
        obs, info = env.reset(
            seed=seed,
            record_trace=rec,
            trace_title=f"Local_RL Scheduler · {policy.name} ({env.spec.model_id}, seed={seed})",
        )
        done = False
        while not done:
            action = policy.act(obs, info=info, explore=False)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        metrics_list.append(env.get_episode_metrics())
        if rec:
            captured_trace = env.get_perfetto_trace()

    def _avg(vals: list[float]) -> float:
        return round(float(np.mean(vals)), 3)

    # Average bottleneck breakdown across eval episodes, keeping the first episode's verdict/advice
    b_keys = (
        "queue_wait_pct",
        "pcie_swap_pct",
        "prefill_compute_pct",
        "decode_vram_bw_pct",
        "preemption_penalty_pct",
        "host_verifier_pct",
    )
    avg_bn: dict[str, Any] = {}
    if metrics_list and metrics_list[0].bottleneck_breakdown:
        for k in b_keys:
            avg_bn[k] = round(float(np.mean([m.bottleneck_breakdown.get(k, 0.0) for m in metrics_list])), 1)
        avg_bn["primary_bottleneck"] = metrics_list[0].bottleneck_breakdown.get("primary_bottleneck", "")
        avg_bn["recommendation"] = metrics_list[0].bottleneck_breakdown.get("recommendation", "")

    summary = PolicyEvalSummary(
        policy_name=policy.name,
        mean_reward=_avg([m.total_reward for m in metrics_list]),
        mean_throughput_tok_s=_avg([m.effective_throughput_tok_s for m in metrics_list]),
        mean_prefix_hit_rate=round(float(np.mean([m.prefix_hit_rate for m in metrics_list])), 4),
        mean_p95_latency_ms=_avg([m.p95_latency_ms for m in metrics_list]),
        mean_preemptions=_avg([float(m.preemptions) for m in metrics_list]),
        mean_completed_requests=_avg([float(m.completed_requests) for m in metrics_list]),
        mean_pcie_mib=_avg([m.pcie_traffic_mib for m in metrics_list]),
        mean_gpu_util=round(float(np.mean([m.mean_gpu_util for m in metrics_list])), 4),
        mean_qps=_avg([m.qps for m in metrics_list]),
        mean_per_req_tok_s=_avg([m.per_req_decode_tok_s for m in metrics_list]),
        mean_ttft_p50_ms=_avg([m.ttft_p50_ms for m in metrics_list]),
        mean_ttft_p95_ms=_avg([m.ttft_p95_ms for m in metrics_list]),
        mean_ttft_p99_ms=_avg([m.ttft_p99_ms for m in metrics_list]),
        mean_itl_p95_ms=_avg([m.itl_p95_ms for m in metrics_list]),
        mean_itl_p99_ms=_avg([m.itl_p99_ms for m in metrics_list]),
        mean_tpot_ms=_avg([m.tpot_mean_ms for m in metrics_list]),
        mean_evictions=_avg([float(m.evicted_gpu_blocks) for m in metrics_list]),
        mean_peak_active_kv_pct=_avg([m.peak_active_kv_pct for m in metrics_list]),
        bottleneck_breakdown=avg_bn,
    )
    return summary, captured_trace


def run_scheduler_benchmark(
    config: KVSchedulerConfig | None = None,
    algorithm: str = "reinforce",
    train_episodes: int = 80,
    eval_episodes: int = 12,
    seed: int = 42,
) -> tuple[BenchmarkReport, REINFORCEAgent | DoubleDQNAgent]:
    """Train an RL scheduler agent and benchmark it against static baselines."""
    env = KVSchedulerEnv(config)
    algo = algorithm.strip().lower()
    train_rewards: list[float] = []

    if algo == "reinforce":
        agent: REINFORCEAgent | DoubleDQNAgent = REINFORCEAgent(
            obs_dim=env.OBS_DIM,
            num_actions=env.NUM_ACTIONS,
            seed=seed,
        )
        for ep in range(train_episodes):
            obs, info = env.reset(seed=seed * 1000 + ep)
            done = False
            ep_reward = 0.0
            while not done:
                action = agent.act(obs, info=info, explore=True)
                next_obs, reward, terminated, truncated, info = env.step(action)
                agent.record_transition(obs, action, reward)
                obs = next_obs
                ep_reward += reward
                done = terminated or truncated
            agent.update_episode()
            train_rewards.append(ep_reward)
    elif algo == "dqn":
        agent = DoubleDQNAgent(
            obs_dim=env.OBS_DIM,
            num_actions=env.NUM_ACTIONS,
            seed=seed,
            eps_decay_steps=max(train_episodes * 40, 500),
        )
        for ep in range(train_episodes):
            obs, info = env.reset(seed=seed * 1000 + ep)
            done = False
            ep_reward = 0.0
            while not done:
                action = agent.act(obs, info=info, explore=True)
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                agent.store(obs, action, reward, next_obs, done)
                agent.train_step()
                obs = next_obs
                ep_reward += reward
            train_rewards.append(ep_reward)
    else:
        raise ValueError(f"Unsupported algorithm '{algorithm}'. Choose 'reinforce' or 'dqn'.")

    eval_seeds = [90_000 + i for i in range(eval_episodes)]
    policies: list[Policy] = [
        RandomPolicy(num_actions=env.NUM_ACTIONS, seed=seed),
        FCFSBaselinePolicy(),
        RadixLRUPolicy(),
        RadixOffloadHeuristicPolicy(),
        agent,
    ]
    summaries: list[PolicyEvalSummary] = []
    rl_trace: dict[str, Any] | None = None
    for pol in policies:
        summary, trace = evaluate_policy(
            env, pol, eval_seeds, capture_first_trace=(pol is agent)
        )
        summaries.append(summary)
        if pol is agent:
            rl_trace = trace

    window = max(min(10, len(train_rewards) // 4), 1)
    start_avg = round(float(np.mean(train_rewards[:window])), 3) if train_rewards else 0.0
    end_avg = round(float(np.mean(train_rewards[-window:])), 3) if train_rewards else 0.0

    report = BenchmarkReport(
        algorithm=algo,
        model_id=env.spec.model_id,
        gpu_name=env.config.hardware.gpu.name,
        gpu_blocks=env.num_gpu_blocks,
        cpu_swap_blocks=env.num_cpu_blocks,
        train_episodes=train_episodes,
        eval_episodes=eval_episodes,
        train_reward_start=start_avg,
        train_reward_end=end_avg,
        summaries=summaries,
        perfetto_trace=rl_trace,
    )
    return report, agent
