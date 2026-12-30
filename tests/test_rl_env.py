"""Tests for KVSchedulerEnv, pure-NumPy RL agents, and benchmark harness."""

from pathlib import Path

import numpy as np

from local_rl.rl_env.agents import DoubleDQNAgent, RadixLRUPolicy, REINFORCEAgent
from local_rl.rl_env.scheduler_env import KVSchedulerConfig, KVSchedulerEnv
from local_rl.rl_env.trainer import run_scheduler_benchmark


def test_kv_scheduler_env_gymnasium_contract() -> None:
    env = KVSchedulerEnv(KVSchedulerConfig(gpu_blocks_override=72, cpu_swap_blocks_override=32))
    obs, info = env.reset(seed=7)
    assert obs.shape == (env.OBS_DIM,)
    assert obs.dtype == np.float32
    assert np.all(obs >= 0.0) and np.all(obs <= 1.0)
    assert "gpu_util" in info

    policy = RadixLRUPolicy()
    done = False
    steps = 0
    while not done:
        action = policy.act(obs, info=info)
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (env.OBS_DIM,)
        assert np.all(np.isfinite(obs))
        assert np.isfinite(reward)
        done = terminated or truncated
        steps += 1

    metrics = env.get_episode_metrics()
    assert metrics.steps == steps
    assert metrics.completed_requests > 0
    assert metrics.total_decoded_tokens > 0
    assert metrics.prefix_hit_rate > 0.15


def test_reinforce_and_dqn_agents_save_load_and_benchmark(tmp_path: Path) -> None:
    cfg = KVSchedulerConfig(gpu_blocks_override=80, cpu_swap_blocks_override=32)

    report_pg, agent_pg = run_scheduler_benchmark(
        config=cfg, algorithm="reinforce", train_episodes=10, eval_episodes=3, seed=11
    )
    assert len(report_pg.summaries) == 5
    pg_path = tmp_path / "reinforce.npz"
    agent_pg.save(pg_path)
    loaded_pg = REINFORCEAgent(obs_dim=16, num_actions=6, seed=99)
    loaded_pg.load(pg_path)
    sample_obs = np.full(16, 0.3, dtype=np.float32)
    assert agent_pg.act(sample_obs) == loaded_pg.act(sample_obs)

    report_dqn, agent_dqn = run_scheduler_benchmark(
        config=cfg, algorithm="dqn", train_episodes=10, eval_episodes=3, seed=11
    )
    assert len(report_dqn.summaries) == 5
    dqn_path = tmp_path / "dqn.npz"
    agent_dqn.save(dqn_path)
    loaded_dqn = DoubleDQNAgent(obs_dim=16, num_actions=6, seed=99)
    loaded_dqn.load(dqn_path)
    assert agent_dqn.act(sample_obs) == loaded_dqn.act(sample_obs)
