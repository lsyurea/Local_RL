"""Tests for llama.cpp launcher, verifiable RL tasks, and GRPO rollout environment."""

import json
from pathlib import Path

import pytest

from local_rl.hardware.profiler import rtx3050_laptop_4gb_preset
from local_rl.hardware.slm_catalog import get_slm_spec
from local_rl.llama_backend.client import MockLlamaClient
from local_rl.llama_backend.launcher import build_llama_server_command, build_recommended_server_config
from local_rl.slm_rl.grpo_env import GRPORolloutEnv, compute_grpo_advantages
from local_rl.slm_rl.tasks import (
    generate_boolean_task,
    generate_countdown_task,
    generate_json_task,
    generate_task_suite,
    verify_response,
)


def test_llama_server_command_optimized_for_rtx3050() -> None:
    hw = rtx3050_laptop_4gb_preset()
    spec = get_slm_spec("qwen2.5-1.5b")
    cfg = build_recommended_server_config(hw, spec, kv_quant="q8_0", target_parallel_slots=4)
    cmd = build_llama_server_command(cfg)

    assert cfg.n_gpu_layers == 99
    assert cfg.flash_attn is True
    assert cfg.cache_type_k == "q8_0"
    assert cfg.mlock is False
    assert "-fa" in cmd and "on" in cmd
    assert "--cache-reuse" in cmd
    assert "--cont-batching" in cmd


def test_verifiable_tasks_and_safe_ast_verifier() -> None:
    # Countdown task exact + unsafe injection rejection
    cd = generate_countdown_task("cd-1", seed=42)
    nums = cd.metadata["numbers"]
    target = cd.metadata["target"]
    bad_inj = "<think>hack</think><answer>__import__('os').system('echo hi')</answer>"
    ver_inj = verify_response(cd, bad_inj)
    assert ver_inj.exact_match is False
    assert ver_inj.correctness_reward == 0.0

    # Disallowed extra number rejected
    ver_disallowed = verify_response(cd, f"<think>cheat</think><answer>{target}</answer>")
    if target not in nums:
        assert ver_disallowed.exact_match is False

    # Boolean exact match
    bt = generate_boolean_task("b-1", seed=5)
    exp_b = bt.metadata["expected"]
    assert verify_response(bt, f"<think>ok</think><answer>{exp_b}</answer>").reward == pytest.approx(1.0)
    assert verify_response(bt, f"<think>no</think><answer>{not exp_b}</answer>").exact_match is False

    # JSON exact match
    jt = generate_json_task("j-1", seed=9)
    exp_j = json.dumps(jt.metadata["expected"])
    assert verify_response(jt, f"<think>ok</think><answer>{exp_j}</answer>").reward == pytest.approx(1.0)
    assert verify_response(jt, "no tags at all").reward == 0.0


def test_grpo_advantages_and_radix_prefix_reuse(tmp_path: Path) -> None:
    advs = compute_grpo_advantages([0.0, 1.0, 1.0, 0.0])
    assert sum(advs) == pytest.approx(0.0, abs=1e-4)
    assert advs[1] > 0.0 and advs[0] < 0.0
    assert compute_grpo_advantages([0.5, 0.5, 0.5]) == [0.0, 0.0, 0.0]

    hw = rtx3050_laptop_4gb_preset()
    client = MockLlamaClient(hardware=hw, model_id="qwen2.5-1.5b", num_slots=4, seed=7)
    env = GRPORolloutEnv(client=client, parallel_slots=4)
    tasks = generate_task_suite(num_tasks=9, seed=7)
    jsonl_path = tmp_path / "trajectories.jsonl"

    res = env.run_suite(tasks=tasks, group_size=4, seed=7, export_jsonl=jsonl_path)
    assert res.total_rollouts == 36
    assert res.pass_at_g >= res.pass_at_1
    assert res.mean_prefix_cache_ratio > 0.60  # shared system + group prompt prefix caching!
    assert res.radix_tree_hit_rate > 0.60
    assert jsonl_path.exists()
    lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 36
    first = json.loads(lines[0])
    assert "advantage" in first and "reward" in first
