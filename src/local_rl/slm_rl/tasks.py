"""Deterministic, zero-cost verifiable-reward RL task suite for 0.5B-3B SLMs.

Tasks are specifically sized so small open-weight models can solve them reliably
while producing dense reward variance across GRPO rollouts — with zero external
LLM-as-a-judge API calls.
"""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

SHARED_RL_SYSTEM_PROMPT = (
    "You are a concise, precise reasoning assistant operating inside an on-device "
    "reinforcement learning environment. Always think briefly inside <think>...</think> "
    "tags and place ONLY the final answer inside <answer>...</answer> tags."
)

_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class RLTask:
    """Single verifiable RL problem with shared system prefix for RadixAttention reuse."""

    task_id: str
    task_type: str  # "countdown" | "boolean" | "json"
    prompt: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class VerificationResult:
    """Deterministic grading breakdown for a single SLM completion."""

    reward: float
    format_reward: float
    correctness_reward: float
    exact_match: bool
    extracted_answer: str
    reason: str


def _extract_tags(text: str) -> tuple[bool, str | None]:
    has_think = _THINK_RE.search(text) is not None
    m_ans = _ANSWER_RE.search(text)
    return has_think, (m_ans.group(1).strip() if m_ans else None)


_SAFE_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_SAFE_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval_arithmetic(expr: str) -> tuple[float, list[int]]:
    """Safely evaluate a basic arithmetic expression and return ``(value, leaf_integers)``."""
    tree = ast.parse(expr, mode="eval")
    used_ints: list[int] = []

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            if isinstance(node.value, int):
                used_ints.append(node.value)
            else:
                raise ValueError("Only integer literals are allowed.")
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Div) and abs(right) < 1e-9:
                raise ZeroDivisionError("Division by zero.")
            return float(_SAFE_BIN_OPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
            return float(_SAFE_UNARY_OPS[type(node.op)](_eval(node.operand)))
        raise ValueError(f"Disallowed AST node: {type(node).__name__}")

    val = _eval(tree)
    return val, used_ints


def generate_countdown_task(task_id: str, seed: int) -> RLTask:
    """Generate a guaranteed-solvable 3-number Countdown arithmetic puzzle (TinyZero style)."""
    rng = np.random.default_rng(seed)
    nums = [int(rng.integers(2, 16)) for _ in range(3)]
    ops = [int(rng.integers(0, 3)) for _ in range(2)]  # 0:+, 1:-, 2:*

    def _apply(a: int, b: int, op_idx: int) -> int:
        if op_idx == 0:
            return a + b
        if op_idx == 1:
            return a - b
        return a * b

    step1 = _apply(nums[0], nums[1], ops[0])
    target = _apply(step1, nums[2], ops[1])
    shuffled = list(nums)
    rng.shuffle(shuffled)

    prompt = (
        f"{SHARED_RL_SYSTEM_PROMPT}\n\n"
        f"Task: Countdown Arithmetic.\n"
        f"Use +, -, * (and parentheses) with each given number at most once to equal Target.\n"
        f"Numbers: {shuffled} | Target: {target}\n"
        f"Response:"
    )
    return RLTask(
        task_id=task_id,
        task_type="countdown",
        prompt=prompt,
        metadata={"numbers": shuffled, "target": target},
    )


def generate_boolean_task(task_id: str, seed: int) -> RLTask:
    """Generate a deterministic boolean logic evaluation puzzle."""
    rng = np.random.default_rng(seed)
    vals = {k: bool(rng.integers(0, 2)) for k in ("A", "B", "C")}
    templates = [
        "(A AND B) OR (NOT C)",
        "(A OR B) AND (B XOR C)",
        "NOT (A AND C) XOR B",
        "(NOT A OR B) AND (C OR A)",
    ]
    expr = templates[int(rng.integers(0, len(templates)))]
    py_expr = (
        re.sub(r"\bXOR\b", "!=", expr)
        .replace("AND", "and")
        .replace("OR", "or")
        .replace("NOT", "not")
    )
    expected = bool(eval(py_expr, {"__builtins__": {}}, vals))

    assign_str = ", ".join(f"{k}={v}" for k, v in vals.items())
    prompt = (
        f"{SHARED_RL_SYSTEM_PROMPT}\n\n"
        f"Task: Boolean Logic Evaluation.\n"
        f"Assignments: {assign_str}\n"
        f"Evaluate: {expr}\n"
        f"Output True or False inside <answer>...</answer>.\n"
        f"Response:"
    )
    return RLTask(
        task_id=task_id,
        task_type="boolean",
        prompt=prompt,
        metadata={"assignments": vals, "expression": expr, "expected": expected},
    )


def generate_json_task(task_id: str, seed: int) -> RLTask:
    """Generate a structured JSON extraction task with exact key/value verification."""
    rng = np.random.default_rng(seed)
    devices = ["rtx3050", "rtx4060", "jetson_orin", "gtx1660"]
    quants = ["q4_k_m", "q5_k_m", "q8_0"]
    expected = {
        "device": devices[int(rng.integers(0, len(devices)))],
        "vram_gb": int(rng.choice([4, 6, 8])),
        "quant": quants[int(rng.integers(0, len(quants)))],
    }
    prompt = (
        f"{SHARED_RL_SYSTEM_PROMPT}\n\n"
        f"Task: Return strict JSON with the exact fields below inside <answer>...</answer>.\n"
        f"- device: {expected['device']}\n"
        f"- vram_gb: {expected['vram_gb']}\n"
        f"- quant: {expected['quant']}\n"
        f"Response:"
    )
    return RLTask(
        task_id=task_id,
        task_type="json",
        prompt=prompt,
        metadata={"expected": expected},
    )


def generate_task_suite(num_tasks: int = 9, seed: int = 0) -> list[RLTask]:
    """Generate a balanced suite of Countdown, Boolean, and JSON verifiable RL tasks."""
    tasks: list[RLTask] = []
    generators = [generate_countdown_task, generate_boolean_task, generate_json_task]
    for i in range(num_tasks):
        gen = generators[i % len(generators)]
        tasks.append(gen(task_id=f"task-{i:03d}", seed=seed * 101 + i + 1))
    return tasks


def verify_response(task: RLTask, response_text: str) -> VerificationResult:
    """Deterministically score an SLM completion in [0.0, 1.0]."""
    has_think, answer = _extract_tags(response_text)
    if answer is None:
        return VerificationResult(
            reward=0.0,
            format_reward=0.0,
            correctness_reward=0.0,
            exact_match=False,
            extracted_answer="",
            reason="Missing <answer>...</answer> tag.",
        )

    fmt_reward = 0.20 if has_think else 0.10

    if task.task_type == "countdown":
        allowed = Counter(task.metadata["numbers"])
        target = int(task.metadata["target"])
        cleaned = answer.split("=")[0].strip()
        try:
            val, used = _safe_eval_arithmetic(cleaned)
        except Exception as exc:
            return VerificationResult(
                reward=round(fmt_reward, 4),
                format_reward=fmt_reward,
                correctness_reward=0.0,
                exact_match=False,
                extracted_answer=answer,
                reason=f"Invalid expression: {exc}",
            )
        used_counts = Counter(used)
        if not used or any(used_counts[k] > allowed[k] for k in used_counts):
            return VerificationResult(
                reward=round(fmt_reward, 4),
                format_reward=fmt_reward,
                correctness_reward=0.0,
                exact_match=False,
                extracted_answer=answer,
                reason=f"Used disallowed numbers {used} (allowed: {task.metadata['numbers']}).",
            )
        err = abs(val - target)
        if err < 1e-6:
            corr = 0.80
            return VerificationResult(
                reward=round(fmt_reward + corr, 4),
                format_reward=fmt_reward,
                correctness_reward=corr,
                exact_match=True,
                extracted_answer=cleaned,
                reason="Exact target match.",
            )
        # Smooth proximity shaping so small models receive gradient signal on near misses
        corr = round(0.25 * math.exp(-err / max(abs(target), 10.0)), 4)
        return VerificationResult(
            reward=round(fmt_reward + corr, 4),
            format_reward=fmt_reward,
            correctness_reward=corr,
            exact_match=False,
            extracted_answer=cleaned,
            reason=f"Evaluated to {val:g}, expected {target}.",
        )

    if task.task_type == "boolean":
        expected = bool(task.metadata["expected"])
        norm = answer.strip().lower()
        parsed: bool | None = True if norm in {"true", "1", "yes"} else (False if norm in {"false", "0", "no"} else None)
        if parsed is None:
            return VerificationResult(
                reward=round(fmt_reward, 4),
                format_reward=fmt_reward,
                correctness_reward=0.0,
                exact_match=False,
                extracted_answer=answer,
                reason="Could not parse boolean answer.",
            )
        exact = parsed == expected
        corr = 0.80 if exact else 0.0
        return VerificationResult(
            reward=round(fmt_reward + corr, 4),
            format_reward=fmt_reward,
            correctness_reward=corr,
            exact_match=exact,
            extracted_answer=str(parsed),
            reason="Exact match." if exact else f"Got {parsed}, expected {expected}.",
        )

    if task.task_type == "json":
        expected_obj: dict[str, Any] = task.metadata["expected"]
        try:
            parsed_obj = json.loads(answer)
        except json.JSONDecodeError as exc:
            return VerificationResult(
                reward=round(fmt_reward, 4),
                format_reward=fmt_reward,
                correctness_reward=0.0,
                exact_match=False,
                extracted_answer=answer,
                reason=f"Invalid JSON: {exc}",
            )
        if not isinstance(parsed_obj, dict):
            return VerificationResult(
                reward=round(fmt_reward, 4),
                format_reward=fmt_reward,
                correctness_reward=0.0,
                exact_match=False,
                extracted_answer=answer,
                reason="JSON root must be an object.",
            )
        matched_keys = sum(1 for k, v in expected_obj.items() if parsed_obj.get(k) == v)
        exact = matched_keys == len(expected_obj) and set(parsed_obj.keys()) == set(expected_obj.keys())
        corr = 0.80 if exact else round(0.50 * (matched_keys / max(len(expected_obj), 1)), 4)
        return VerificationResult(
            reward=round(fmt_reward + corr, 4),
            format_reward=fmt_reward,
            correctness_reward=corr,
            exact_match=exact,
            extracted_answer=answer,
            reason="Exact JSON match." if exact else f"Matched {matched_keys}/{len(expected_obj)} fields.",
        )

    raise ValueError(f"Unknown task_type '{task.task_type}'.")
