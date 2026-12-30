"""Pure-NumPy baseline heuristics and lightweight RL agents (REINFORCE/A2C & Double DQN).

Zero PyTorch/TensorFlow dependency — runs in seconds on CPU, avoids Windows
Application Control native-extension blocks, and saves/loads compact `.npz` weights.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Protocol

import numpy as np


class Policy(Protocol):
    name: str

    def act(self, obs: np.ndarray, info: dict[str, Any] | None = None, explore: bool = False) -> int: ...


class RandomPolicy:
    name = "random"

    def __init__(self, num_actions: int = 6, seed: int = 0) -> None:
        self.num_actions = num_actions
        self._rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray, info: dict[str, Any] | None = None, explore: bool = False) -> int:
        return int(self._rng.integers(0, self.num_actions))


class FCFSBaselinePolicy:
    """Traditional FIFO admission without Radix prefix reordering."""

    name = "fcfs_lru"

    def act(self, obs: np.ndarray, info: dict[str, Any] | None = None, explore: bool = False) -> int:
        waiting_norm = float(obs[4])
        running_norm = float(obs[3])
        if waiting_norm > 0.0 and running_norm < 1.0:
            return 1
        return 5


class RadixLRUPolicy:
    """Radix-prefix-first scheduler with active-memory watermark throttling."""

    name = "radix_lru"

    def __init__(self, active_high_watermark: float = 0.82) -> None:
        self.active_high_watermark = active_high_watermark

    def act(self, obs: np.ndarray, info: dict[str, Any] | None = None, explore: bool = False) -> int:
        gpu_util = float(obs[0])
        running_norm = float(obs[3])
        waiting_norm = float(obs[4])
        evictable_frac = float(obs[7])
        active_util = max(gpu_util - evictable_frac, 0.0)

        if waiting_norm > 0.0 and running_norm < 1.0 and (active_util < self.active_high_watermark or running_norm == 0.0):
            return 0  # admit highest prefix match (evicting LRU cached blocks on demand)
        return 5


class RadixOffloadHeuristicPolicy:
    """Radix-first scheduler that offloads cold GPU prefixes to host RAM before dropping."""

    name = "radix_cpu_offload"

    def act(self, obs: np.ndarray, info: dict[str, Any] | None = None, explore: bool = False) -> int:
        gpu_util = float(obs[0])
        cpu_util = float(obs[2])
        running_norm = float(obs[3])
        waiting_norm = float(obs[4])
        evictable_frac = float(obs[7])

        if gpu_util > 0.85 and evictable_frac > 0.05:
            return 4 if cpu_util < 0.85 else 3
        if waiting_norm > 0.0 and running_norm < 1.0:
            return 0
        return 5


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


class _AdamState:
    def __init__(self, shapes: dict[str, tuple[int, ...]]) -> None:
        self.m = {k: np.zeros(s, dtype=np.float64) for k, s in shapes.items()}
        self.v = {k: np.zeros(s, dtype=np.float64) for k, s in shapes.items()}
        self.t = 0

    def step(
        self,
        params: dict[str, np.ndarray],
        grads: dict[str, np.ndarray],
        lr: float,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        clip_norm: float = 5.0,
    ) -> None:
        self.t += 1
        total_sq = sum(float(np.sum(g * g)) for g in grads.values())
        scale = 1.0
        if total_sq > clip_norm * clip_norm:
            scale = clip_norm / (np.sqrt(total_sq) + 1e-12)
        for k, g in grads.items():
            g_clipped = g * scale
            self.m[k] = beta1 * self.m[k] + (1.0 - beta1) * g_clipped
            self.v[k] = beta2 * self.v[k] + (1.0 - beta2) * (g_clipped * g_clipped)
            m_hat = self.m[k] / (1.0 - beta1**self.t)
            v_hat = self.v[k] / (1.0 - beta2**self.t)
            params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)


class REINFORCEAgent:
    """Actor-Critic REINFORCE policy gradient agent with entropy bonus in pure NumPy."""

    name = "rl_reinforce"

    def __init__(
        self,
        obs_dim: int = 16,
        num_actions: int = 6,
        hidden_dim: int = 48,
        lr: float = 3e-3,
        gamma: float = 0.98,
        entropy_coef: float = 0.015,
        value_coef: float = 0.5,
        seed: int = 42,
    ) -> None:
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self._rng = np.random.default_rng(seed)

        self.params: dict[str, np.ndarray] = {
            "w1": self._rng.normal(0.0, np.sqrt(2.0 / obs_dim), (obs_dim, hidden_dim)),
            "b1": np.zeros(hidden_dim, dtype=np.float64),
            "w_pi": self._rng.normal(0.0, np.sqrt(1.0 / hidden_dim), (hidden_dim, num_actions)),
            "b_pi": np.zeros(num_actions, dtype=np.float64),
            "w_v": self._rng.normal(0.0, np.sqrt(1.0 / hidden_dim), (hidden_dim, 1)),
            "b_v": np.zeros(1, dtype=np.float64),
        }
        self._adam = _AdamState({k: v.shape for k, v in self.params.items()})
        self._traj_obs: list[np.ndarray] = []
        self._traj_act: list[int] = []
        self._traj_rew: list[float] = []

    def _forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h = np.tanh(x @ self.params["w1"] + self.params["b1"])
        logits = h @ self.params["w_pi"] + self.params["b_pi"]
        probs = _softmax(logits)
        values = (h @ self.params["w_v"] + self.params["b_v"]).squeeze(-1)
        return h, probs, values

    def act(self, obs: np.ndarray, info: dict[str, Any] | None = None, explore: bool = False) -> int:
        x = obs.astype(np.float64)[None, :]
        _, probs, _ = self._forward(x)
        p = probs[0]
        if explore:
            return int(self._rng.choice(self.num_actions, p=p))
        return int(np.argmax(p))

    def record_transition(self, obs: np.ndarray, action: int, reward: float) -> None:
        self._traj_obs.append(obs.astype(np.float64))
        self._traj_act.append(int(action))
        self._traj_rew.append(float(reward))

    def update_episode(self) -> dict[str, float]:
        if not self._traj_rew:
            return {"loss": 0.0, "entropy": 0.0}

        x = np.stack(self._traj_obs, axis=0)  # (T, D)
        actions = np.array(self._traj_act, dtype=np.int64)
        rewards = np.array(self._traj_rew, dtype=np.float64)
        t_len = len(rewards)

        # Discounted returns-to-go
        returns = np.zeros(t_len, dtype=np.float64)
        running = 0.0
        for i in range(t_len - 1, -1, -1):
            running = rewards[i] + self.gamma * running
            returns[i] = running

        h, probs, values = self._forward(x)
        adv = returns - values
        adv_std = float(np.std(adv))
        if adv_std > 1e-6:
            adv_norm = (adv - np.mean(adv)) / (adv_std + 1e-8)
        else:
            adv_norm = adv

        # Policy gradient w.r.t. logits: dL/dlogits = (probs - one_hot) * adv_norm / T
        one_hot = np.zeros_like(probs)
        one_hot[np.arange(t_len), actions] = 1.0
        d_logits = (probs - one_hot) * (adv_norm[:, None] / t_len)

        # Entropy bonus gradient: maximize H = -sum p log p -> minimize -entropy_coef * H
        log_p = np.log(np.clip(probs, 1e-12, 1.0))
        entropy = -np.sum(probs * log_p, axis=-1)
        mean_entropy = float(np.mean(entropy))
        # d(-H)/dlogits_j = p_j * (log p_j + H)
        d_logits += self.entropy_coef * (probs * (log_p + entropy[:, None])) / t_len

        # Value MSE loss gradient: 0.5 * (V - R)^2
        d_val = (self.value_coef * (values - returns) / t_len)[:, None]

        grads = {
            "w_pi": h.T @ d_logits,
            "b_pi": np.sum(d_logits, axis=0),
            "w_v": h.T @ d_val,
            "b_v": np.sum(d_val, axis=0),
        }
        d_h = d_logits @ self.params["w_pi"].T + d_val @ self.params["w_v"].T
        d_z1 = d_h * (1.0 - h * h)
        grads["w1"] = x.T @ d_z1
        grads["b1"] = np.sum(d_z1, axis=0)

        self._adam.step(self.params, grads, lr=self.lr)
        self._traj_obs.clear()
        self._traj_act.clear()
        self._traj_rew.clear()

        pg_loss = float(-np.mean(log_p[np.arange(t_len), actions] * adv_norm))
        val_loss = float(0.5 * np.mean((values - returns) ** 2))
        return {"loss": pg_loss + self.value_coef * val_loss, "entropy": mean_entropy}

    def save(self, path: str | Path) -> None:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez(dest, **self.params)

    def load(self, path: str | Path) -> None:
        data = np.load(Path(path))
        for k in self.params:
            self.params[k] = data[k].astype(np.float64)


class DoubleDQNAgent:
    """Pure-NumPy Double DQN agent with experience replay and target network."""

    name = "rl_double_dqn"

    def __init__(
        self,
        obs_dim: int = 16,
        num_actions: int = 6,
        hidden_dim: int = 48,
        lr: float = 2.5e-3,
        gamma: float = 0.97,
        batch_size: int = 32,
        buffer_size: int = 10_000,
        target_sync_every: int = 80,
        eps_start: float = 0.90,
        eps_end: float = 0.05,
        eps_decay_steps: int = 2_000,
        seed: int = 42,
    ) -> None:
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_sync_every = target_sync_every
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_steps = eps_decay_steps
        self._rng = np.random.default_rng(seed)
        self._train_steps = 0

        self.params: dict[str, np.ndarray] = {
            "w1": self._rng.normal(0.0, np.sqrt(2.0 / obs_dim), (obs_dim, hidden_dim)),
            "b1": np.zeros(hidden_dim, dtype=np.float64),
            "w2": self._rng.normal(0.0, np.sqrt(2.0 / hidden_dim), (hidden_dim, num_actions)),
            "b2": np.zeros(num_actions, dtype=np.float64),
        }
        self.target_params: dict[str, np.ndarray] = {k: v.copy() for k, v in self.params.items()}
        self._adam = _AdamState({k: v.shape for k, v in self.params.items()})
        self._buffer: deque[tuple[np.ndarray, int, float, np.ndarray, float]] = deque(maxlen=buffer_size)

    @property
    def epsilon(self) -> float:
        frac = min(self._train_steps / max(self.eps_decay_steps, 1), 1.0)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    @staticmethod
    def _q_forward(params: dict[str, np.ndarray], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z1 = x @ params["w1"] + params["b1"]
        h1 = np.maximum(z1, 0.0)
        q = h1 @ params["w2"] + params["b2"]
        return h1, q

    def act(self, obs: np.ndarray, info: dict[str, Any] | None = None, explore: bool = False) -> int:
        if explore and float(self._rng.random()) < self.epsilon:
            return int(self._rng.integers(0, self.num_actions))
        _, q = self._q_forward(self.params, obs.astype(np.float64)[None, :])
        return int(np.argmax(q[0]))

    def store(self, obs: np.ndarray, action: int, reward: float, next_obs: np.ndarray, done: bool) -> None:
        self._buffer.append(
            (obs.astype(np.float64), int(action), float(reward), next_obs.astype(np.float64), float(done))
        )

    def train_step(self) -> float | None:
        if len(self._buffer) < self.batch_size:
            return None
        indices = self._rng.choice(len(self._buffer), size=self.batch_size, replace=False)
        batch = [self._buffer[i] for i in indices]

        s = np.stack([b[0] for b in batch], axis=0)
        a = np.array([b[1] for b in batch], dtype=np.int64)
        r = np.array([b[2] for b in batch], dtype=np.float64)
        s_next = np.stack([b[3] for b in batch], axis=0)
        done = np.array([b[4] for b in batch], dtype=np.float64)

        h1, q_all = self._q_forward(self.params, s)
        q_pred = q_all[np.arange(self.batch_size), a]

        # Double DQN target: select argmax with online net, evaluate with target net
        _, q_next_online = self._q_forward(self.params, s_next)
        best_next_a = np.argmax(q_next_online, axis=-1)
        _, q_next_target = self._q_forward(self.target_params, s_next)
        target = r + self.gamma * (1.0 - done) * q_next_target[np.arange(self.batch_size), best_next_a]

        td_err = q_pred - target
        # Huber loss (delta = 1.0)
        d_q_pred = np.clip(td_err, -1.0, 1.0) / self.batch_size
        loss = float(np.mean(np.where(np.abs(td_err) <= 1.0, 0.5 * td_err**2, np.abs(td_err) - 0.5)))

        d_q_all = np.zeros_like(q_all)
        d_q_all[np.arange(self.batch_size), a] = d_q_pred

        grads = {
            "w2": h1.T @ d_q_all,
            "b2": np.sum(d_q_all, axis=0),
        }
        d_h1 = d_q_all @ self.params["w2"].T
        d_z1 = d_h1 * (h1 > 0.0)
        grads["w1"] = s.T @ d_z1
        grads["b1"] = np.sum(d_z1, axis=0)

        self._adam.step(self.params, grads, lr=self.lr)
        self._train_steps += 1
        if self._train_steps % self.target_sync_every == 0:
            self.target_params = {k: v.copy() for k, v in self.params.items()}
        return loss

    def save(self, path: str | Path) -> None:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez(dest, **self.params)

    def load(self, path: str | Path) -> None:
        data = np.load(Path(path))
        for k in self.params:
            self.params[k] = data[k].astype(np.float64)
            self.target_params[k] = self.params[k].copy()
