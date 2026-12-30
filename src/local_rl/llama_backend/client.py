"""Zero-dependency HTTP client for llama-server plus a hardware-calibrated offline mock client."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from local_rl.hardware.memory_budget import estimate_decode_ms_per_token, estimate_prefill_ms
from local_rl.hardware.profiler import HardwareProfile, rtx3050_laptop_4gb_preset
from local_rl.hardware.slm_catalog import SLMSpec, get_slm_spec


@dataclass(frozen=True)
class CompletionResult:
    """Normalized output and KV-cache timing telemetry from a single completion call."""

    text: str
    slot_id: int
    prompt_tokens: int
    cached_tokens: int
    predicted_tokens: int
    prompt_ms: float
    predicted_ms: float
    tokens_per_second: float
    stopped_eos: bool = True


class LlamaClientProtocol(Protocol):
    def health(self) -> bool: ...

    def complete(
        self,
        prompt: str,
        max_tokens: int = 192,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stop: list[str] | None = None,
        slot_id: int = -1,
        cache_prompt: bool = True,
        seed: int | None = None,
    ) -> CompletionResult: ...


class LlamaServerClient:
    """Lightweight stdlib HTTP client for ``llama.cpp``'s ``llama-server``."""

    def __init__(self, base_url: str = "http://127.0.0.1:8080", timeout_s: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def _request_json(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
        else:
            req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def health(self) -> bool:
        try:
            data = self._request_json("/health")
            return data.get("status") == "ok"
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            return False

    def get_slots(self) -> list[dict[str, Any]]:
        url = f"{self.base_url}/slots"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        return raw if isinstance(raw, list) else []

    def complete(
        self,
        prompt: str,
        max_tokens: int = 192,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stop: list[str] | None = None,
        slot_id: int = -1,
        cache_prompt: bool = True,
        seed: int | None = None,
    ) -> CompletionResult:
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "cache_prompt": bool(cache_prompt),
            "id_slot": int(slot_id),
        }
        if stop:
            payload["stop"] = stop
        if seed is not None:
            payload["seed"] = int(seed)

        resp = self._request_json("/completion", payload=payload)
        timings = resp.get("timings", {})
        cached_n = int(resp.get("tokens_cached", timings.get("cache_n", 0)))
        prompt_n = int(timings.get("prompt_n", resp.get("tokens_evaluated", 0)))
        predicted_n = int(timings.get("predicted_n", resp.get("tokens_predicted", 0)))
        prompt_ms = float(timings.get("prompt_ms", 0.0))
        predicted_ms = float(timings.get("predicted_ms", 0.0))
        tok_s = float(
            timings.get(
                "predicted_per_second",
                (predicted_n / (predicted_ms / 1000.0)) if predicted_ms > 0 else 0.0,
            )
        )
        return CompletionResult(
            text=str(resp.get("content", "")),
            slot_id=int(resp.get("id_slot", slot_id)),
            prompt_tokens=prompt_n + cached_n,
            cached_tokens=cached_n,
            predicted_tokens=predicted_n,
            prompt_ms=round(prompt_ms, 2),
            predicted_ms=round(predicted_ms, 2),
            tokens_per_second=round(tok_s, 2),
            stopped_eos=bool(resp.get("stopped_eos", True)),
        )


class MockLlamaClient:
    """Hardware-calibrated offline mock of ``llama-server`` with per-slot KV prefix caching.

    Enables zero-download end-to-end testing of GRPO verifiable-reward rollouts,
    RadixAttention slot routing, and online bandit sampling adaptation.
    """

    def __init__(
        self,
        hardware: HardwareProfile | None = None,
        model_id: str = "qwen2.5-1.5b",
        num_slots: int = 4,
        seed: int = 0,
    ) -> None:
        self.hardware = hardware or rtx3050_laptop_4gb_preset()
        self.spec: SLMSpec = get_slm_spec(model_id)
        self.num_slots = max(num_slots, 1)
        self._rng = np.random.default_rng(seed)
        self._slot_cached_tokens: dict[int, list[str]] = {i: [] for i in range(self.num_slots)}

    def health(self) -> bool:
        return True

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\S+", text)

    def _longest_common_prefix(self, a: list[str], b: list[str]) -> int:
        n = min(len(a), len(b))
        i = 0
        while i < n and a[i] == b[i]:
            i += 1
        return i

    def _synthesize_response(self, prompt: str, temperature: float, rng: np.random.Generator) -> str:
        # Higher temperature increases exploration variance (and occasional errors)
        base_accuracy = float(np.clip(0.68 - 0.30 * abs(temperature - 0.65), 0.20, 0.85))
        succeed = float(rng.random()) < base_accuracy

        # Countdown arithmetic task
        m_cd = re.search(r"Numbers:\s*\[([^\]]+)\]\s*\|\s*Target:\s*(-?\d+)", prompt)
        if m_cd:
            nums = [int(x.strip()) for x in m_cd.group(1).split(",") if x.strip()]
            target = int(m_cd.group(2))
            if succeed and len(nums) >= 2:
                expr = self._solve_small_countdown(nums, target)
                if expr is not None:
                    return f"<think>Try combining {nums} to reach {target}: {expr} = {target}.</think><answer>{expr}</answer>"
            # Plausible wrong attempt or formatting noise
            if float(rng.random()) < 0.12:
                return f"I think the answer is {nums[0]} + {nums[1]}."
            wrong_expr = f"({nums[0]} + {nums[1]})" + (f" * {nums[2]}" if len(nums) > 2 else "")
            return f"<think>Attempt {wrong_expr} towards {target}.</think><answer>{wrong_expr}</answer>"

        # Boolean logic task
        m_bool = re.search(r"Evaluate:\s*(.+)", prompt)
        if m_bool and "Assignments:" in prompt:
            assigns: dict[str, bool] = {}
            for k, v in re.findall(r"\b([A-D])=(True|False)\b", prompt):
                assigns[k] = v == "True"
            expr_str = m_bool.group(1).strip().splitlines()[0]
            py_expr = (
                re.sub(r"\bXOR\b", "!=", expr_str)
                .replace("AND", "and")
                .replace("OR", "or")
                .replace("NOT", "not")
            )
            try:
                val = bool(eval(py_expr, {"__builtins__": {}}, assigns))
            except Exception:
                val = True
            ans = val if succeed else (not val)
            return f"<think>Substitute {assigns} into {expr_str} -> {ans}.</think><answer>{ans}</answer>"

        # Structured JSON extraction task
        if "Return strict JSON" in prompt:
            pairs = re.findall(r"- ([a-z_]+):\s*(.+)", prompt)
            obj: dict[str, Any] = {}
            for k, v in pairs:
                v_clean = v.strip()
                obj[k] = int(v_clean) if v_clean.isdigit() else v_clean
            if not succeed and obj:
                first_k = next(iter(obj))
                obj[first_k] = "unknown"
            return f"<think>Extract requested fields as JSON.</think><answer>{json.dumps(obj)}</answer>"

        return "<think>Reasoning step.</think><answer>42</answer>"

    @staticmethod
    def _solve_small_countdown(nums: list[int], target: int) -> str | None:
        """Tiny exact DFS solver (3-4 numbers) so the offline mock produces valid & invalid trajectories."""
        items: list[tuple[int, str]] = [(n, str(n)) for n in nums]

        def dfs(pool: list[tuple[int, str]]) -> str | None:
            for val, expr in pool:
                if val == target:
                    return expr
            if len(pool) == 1:
                return None
            n = len(pool)
            for i in range(n):
                for j in range(i + 1, n):
                    a, ea = pool[i]
                    b, eb = pool[j]
                    rest = [pool[k] for k in range(n) if k != i and k != j]
                    candidates = [
                        (a + b, f"({ea} + {eb})"),
                        (a - b, f"({ea} - {eb})"),
                        (b - a, f"({eb} - {ea})"),
                        (a * b, f"({ea} * {eb})"),
                    ]
                    for val, expr in candidates:
                        res = dfs(rest + [(val, expr)])
                        if res is not None:
                            return res
            return None

        return dfs(items)

    def complete(
        self,
        prompt: str,
        max_tokens: int = 192,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stop: list[str] | None = None,
        slot_id: int = -1,
        cache_prompt: bool = True,
        seed: int | None = None,
    ) -> CompletionResult:
        rng = np.random.default_rng(seed) if seed is not None else self._rng
        prompt_toks = self._tokenize(prompt)

        chosen_slot = slot_id if 0 <= slot_id < self.num_slots else 0
        if slot_id < 0:
            # Pick slot with longest common prefix automatically (mimicking llama-server)
            best_lcp = -1
            for s_id, cached in self._slot_cached_tokens.items():
                lcp = self._longest_common_prefix(prompt_toks, cached)
                if lcp > best_lcp:
                    best_lcp = lcp
                    chosen_slot = s_id

        cached_n = (
            self._longest_common_prefix(prompt_toks, self._slot_cached_tokens[chosen_slot])
            if cache_prompt
            else 0
        )
        uncached_n = max(len(prompt_toks) - cached_n, 0)

        text = self._synthesize_response(prompt, temperature=temperature, rng=rng)
        out_toks = self._tokenize(text)[:max_tokens]
        pred_n = max(len(out_toks), 1)

        if cache_prompt:
            self._slot_cached_tokens[chosen_slot] = prompt_toks + out_toks

        prompt_ms = estimate_prefill_ms(self.hardware, self.spec, num_tokens=uncached_n)
        decode_ms_tok = estimate_decode_ms_per_token(
            self.hardware,
            self.spec,
            active_kv_tokens=len(prompt_toks) + pred_n // 2,
            batch_size=1,
        )
        predicted_ms = decode_ms_tok * pred_n
        tok_s = pred_n / max(predicted_ms / 1000.0, 1e-6)

        return CompletionResult(
            text=text,
            slot_id=chosen_slot,
            prompt_tokens=len(prompt_toks),
            cached_tokens=cached_n,
            predicted_tokens=pred_n,
            prompt_ms=round(prompt_ms, 2),
            predicted_ms=round(predicted_ms, 2),
            tokens_per_second=round(tok_s, 2),
            stopped_eos=True,
        )
