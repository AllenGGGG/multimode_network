"""Online intelligent agents for multimodal slice allocation."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, Optional, Tuple

import numpy as np


class BasePlacementAgent:
    """Common interface for placement agents used in the simulator."""

    algorithm = "base"

    def __init__(self, seed: int = 42, enabled: bool = True):
        self.enabled = enabled
        self.rng = np.random.default_rng(seed)
        self.stats = {
            "decisions": 0,
            "updates": 0,
            "explorations": 0,
            "avg_reward": 0.0,
            "last_reward": 0.0,
            "avg_loss": 0.0,
            "last_loss": 0.0,
        }

    def select(self, candidates: Iterable) -> Optional[object]:
        candidates = list(candidates)
        if not candidates:
            return None
        self.stats["decisions"] += 1
        return max(candidates, key=lambda c: c.score)

    def update(self, features: Iterable[float], action_key: str, reward: float) -> None:
        self._record_update(reward=reward, loss=0.0)

    def _record_update(self, reward: float, loss: float) -> None:
        self.stats["updates"] += 1
        n = self.stats["updates"]
        self.stats["avg_reward"] += (reward - self.stats["avg_reward"]) / max(n, 1)
        self.stats["last_reward"] = float(reward)
        self.stats["avg_loss"] += (loss - self.stats["avg_loss"]) / max(n, 1)
        self.stats["last_loss"] = float(loss)

    def snapshot(self) -> Dict[str, object]:
        return {**self.stats, "algorithm": self.algorithm}


class RandomPlacementAgent(BasePlacementAgent):
    """Randomly selects among feasible candidates.

    This is a weak baseline used to verify that the proposed agent is not only
    benefiting from candidate generation constraints.
    """

    algorithm = "random"

    def select(self, candidates: Iterable) -> Optional[object]:
        candidates = list(candidates)
        if not candidates:
            return None
        self.stats["decisions"] += 1
        self.stats["explorations"] += 1
        return candidates[int(self.rng.integers(0, len(candidates)))]


class EpsilonGreedyBanditAgent(BasePlacementAgent):
    """Non-contextual action-value baseline."""

    algorithm = "epsilon_bandit"

    def __init__(self, lr: float = 0.08, epsilon: float = 0.08, seed: int = 42, enabled: bool = True):
        super().__init__(seed=seed, enabled=enabled)
        self.lr = lr
        self.epsilon = epsilon
        self.action_value: Dict[str, float] = defaultdict(float)

    def select(self, candidates: Iterable) -> Optional[object]:
        candidates = list(candidates)
        if not candidates:
            return None
        self.stats["decisions"] += 1
        if self.rng.random() < self.epsilon:
            self.stats["explorations"] += 1
            return candidates[int(self.rng.integers(0, len(candidates)))]
        return max(candidates, key=lambda c: c.score + self.action_value[c.agent_action_key])

    def update(self, features: Iterable[float], action_key: str, reward: float) -> None:
        pred = self.action_value[action_key]
        err = float(np.clip(reward - pred, -2.0, 2.0))
        self.action_value[action_key] += self.lr * err
        self._record_update(reward=reward, loss=err * err)

    def snapshot(self) -> Dict[str, object]:
        return {**super().snapshot(), "learned_actions": len(self.action_value)}


class UCBBanditAgent(BasePlacementAgent):
    """Upper-confidence-bound bandit baseline."""

    algorithm = "ucb_bandit"

    def __init__(self, lr: float = 0.08, confidence: float = 0.18, seed: int = 42, enabled: bool = True):
        super().__init__(seed=seed, enabled=enabled)
        self.lr = lr
        self.confidence = confidence
        self.action_value: Dict[str, float] = defaultdict(float)
        self.action_count: Dict[str, int] = defaultdict(int)

    def select(self, candidates: Iterable) -> Optional[object]:
        candidates = list(candidates)
        if not candidates:
            return None
        self.stats["decisions"] += 1
        total = max(self.stats["decisions"], 1)

        def value(candidate) -> float:
            key = candidate.agent_action_key
            count = self.action_count[key]
            bonus = self.confidence * np.sqrt(np.log(total + 1.0) / max(count, 1))
            return candidate.score + self.action_value[key] + bonus

        return max(candidates, key=value)

    def update(self, features: Iterable[float], action_key: str, reward: float) -> None:
        pred = self.action_value[action_key]
        err = float(np.clip(reward - pred, -2.0, 2.0))
        self.action_count[action_key] += 1
        self.action_value[action_key] += self.lr * err
        self._record_update(reward=reward, loss=err * err)

    def snapshot(self) -> Dict[str, object]:
        return {**super().snapshot(), "learned_actions": len(self.action_value)}


class TabularQAgent(BasePlacementAgent):
    """Tabular Q-learning baseline for one-step placement decisions.

    Each placement is treated as a contextual one-step MDP: the state is a
    discretized candidate feature vector and the reward is the observed QoS
    feedback of the selected slice placement.
    """

    algorithm = "q_learning"

    def __init__(self, lr: float = 0.10, epsilon: float = 0.06, seed: int = 42, enabled: bool = True):
        super().__init__(seed=seed, enabled=enabled)
        self.lr = lr
        self.epsilon = epsilon
        self.q_value: Dict[Tuple[Tuple[int, ...], str], float] = defaultdict(float)

    def select(self, candidates: Iterable) -> Optional[object]:
        candidates = list(candidates)
        if not candidates:
            return None
        self.stats["decisions"] += 1
        if self.rng.random() < self.epsilon:
            self.stats["explorations"] += 1
            return candidates[int(self.rng.integers(0, len(candidates)))]
        return max(candidates, key=lambda c: c.score + self._q(c.agent_features, c.agent_action_key))

    def update(self, features: Iterable[float], action_key: str, reward: float) -> None:
        state = self._state(features)
        key = (state, action_key)
        pred = self.q_value[key]
        td_error = float(np.clip(reward - pred, -2.0, 2.0))
        self.q_value[key] += self.lr * td_error
        self._record_update(reward=reward, loss=td_error * td_error)

    def _q(self, features: Iterable[float], action_key: str) -> float:
        return self.q_value[(self._state(features), action_key)]

    def _state(self, features: Iterable[float]) -> Tuple[int, ...]:
        arr = np.asarray(list(features), dtype=float)
        if arr.size <= 1:
            return (0,)
        # Skip the constant bias term and discretize into 5 bins for finer resolution.
        clipped = np.clip(arr[1:], -1.0, 1.0)
        return tuple(np.digitize(clipped, [-0.40, -0.10, 0.20, 0.50]).astype(int).tolist())

    def snapshot(self) -> Dict[str, object]:
        actions = {key[1] for key in self.q_value}
        return {**super().snapshot(), "learned_actions": len(actions), "learned_states": len({key[0] for key in self.q_value})}


class ContextualSliceAgent(BasePlacementAgent):
    """A lightweight contextual bandit used as the slice allocation agent.

    The environment still generates feasible candidates by hard network
    constraints. The agent learns how to rank those candidates from observed
    QoS reward, so the final allocation policy is not a fixed hand-written
    score.
    """

    algorithm = "contextual_bandit"

    def __init__(self, feature_dim: int = 9, lr: float = 0.035, epsilon: float = 0.015, seed: int = 42, enabled: bool = True):
        super().__init__(seed=seed, enabled=enabled)
        self.enabled = enabled
        self.lr = lr
        self.epsilon = epsilon
        self.weights = np.zeros(feature_dim, dtype=float)
        self.action_bias: Dict[str, float] = defaultdict(float)

    def select(self, candidates: Iterable) -> Optional[object]:
        candidates = list(candidates)
        if not candidates:
            return None
        if not self.enabled:
            return max(candidates, key=lambda c: c.score)

        self.stats["decisions"] += 1
        if self.rng.random() < self.epsilon:
            self.stats["explorations"] += 1
            return candidates[int(self.rng.integers(0, len(candidates)))]

        return max(candidates, key=self._policy_value)

    def update(self, features: Iterable[float], action_key: str, reward: float) -> None:
        if not self.enabled:
            return
        x = np.asarray(list(features), dtype=float)
        pred = float(np.dot(self.weights, x) + self.action_bias[action_key])
        err = float(np.clip(reward - pred, -2.0, 2.0))
        loss = err * err
        self.weights += self.lr * err * x
        self.action_bias[action_key] += self.lr * err
        self._record_update(reward=reward, loss=loss)

    def _policy_value(self, candidate) -> float:
        x = np.asarray(candidate.agent_features, dtype=float)
        return float(candidate.score + np.dot(self.weights, x) + self.action_bias[candidate.agent_action_key])

    def snapshot(self) -> Dict[str, object]:
        return {
            **super().snapshot(),
            "weights": self.weights.round(5).tolist(),
            "learned_actions": len(self.action_bias),
        }


class DQNAgent(BasePlacementAgent):
    """Deep Q-Network agent using a 2-layer MLP with experience replay and target network.

    Architecture:
        Input (feature_dim) → 64 → ReLU → 64 → ReLU → scalar Q-value
    Each candidate is scored independently; the agent selects argmax Q among feasible candidates.
    Target network is soft-updated every `target_update_freq` steps to stabilize learning.
    """

    algorithm = "dqn"

    def __init__(
        self,
        feature_dim: int = 10,
        lr: float = 0.002,
        epsilon: float = 0.10,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.997,
        gamma: float = 0.95,
        buffer_size: int = 2000,
        batch_size: int = 64,
        target_update_freq: int = 40,
        hidden: int = 64,
        seed: int = 42,
        enabled: bool = True,
    ):
        super().__init__(seed=seed, enabled=enabled)
        self.lr = lr
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.hidden = hidden
        self.feature_dim = feature_dim
        self._step = 0

        # ── MLP weights (online network) ───────────────────────────────────────
        rng = np.random.default_rng(seed)
        scale1 = np.sqrt(2.0 / feature_dim)
        scale2 = np.sqrt(2.0 / hidden)
        self.W1 = rng.normal(0.0, scale1, (hidden, feature_dim))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0.0, scale2, (hidden, hidden))
        self.b2 = np.zeros(hidden)
        self.W3 = rng.normal(0.0, np.sqrt(2.0 / hidden), (1, hidden))
        self.b3 = np.zeros(1)

        # ── Target network (copy of online) ────────────────────────────────────
        self.tW1 = self.W1.copy()
        self.tb1 = self.b1.copy()
        self.tW2 = self.W2.copy()
        self.tb2 = self.b2.copy()
        self.tW3 = self.W3.copy()
        self.tb3 = self.b3.copy()

        # ── Adam optimizer state ───────────────────────────────────────────────
        self._adam_m: list = [np.zeros_like(p) for p in self._params()]
        self._adam_v: list = [np.zeros_like(p) for p in self._params()]
        self._adam_t = 0
        self._adam_beta1 = 0.9
        self._adam_beta2 = 0.999
        self._adam_eps = 1e-8

        # ── Experience replay buffer ───────────────────────────────────────────
        self._buf_s: list = []        # state features at decision time
        self._buf_r: list = []        # observed reward
        self._buf_size = buffer_size

    # ── Private helpers ─────────────────────────────────────────────────────────

    def _params(self):
        return [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]

    def _forward(self, x: np.ndarray, use_target: bool = False) -> float:
        W1, b1, W2, b2, W3, b3 = (
            (self.tW1, self.tb1, self.tW2, self.tb2, self.tW3, self.tb3)
            if use_target
            else (self.W1, self.b1, self.W2, self.b2, self.W3, self.b3)
        )
        h1 = np.maximum(0.0, W1 @ x + b1)   # ReLU
        h2 = np.maximum(0.0, W2 @ h1 + b2)  # ReLU
        return float((W3 @ h2 + b3)[0])

    def _forward_with_cache(self, x: np.ndarray):
        """Forward pass returning (q_value, cache) for backprop."""
        h1_pre = self.W1 @ x + self.b1
        h1 = np.maximum(0.0, h1_pre)
        h2_pre = self.W2 @ h1 + self.b2
        h2 = np.maximum(0.0, h2_pre)
        q = float((self.W3 @ h2 + self.b3)[0])
        return q, (x, h1_pre, h1, h2_pre, h2)

    def _backward(self, cache, td_error: float):
        x, h1_pre, h1, h2_pre, h2 = cache
        # Output layer gradients
        dq = np.array([[-td_error]])          # MSE loss gradient: -(target - pred) = -td_error
        dW3 = dq * h2[None, :]
        db3 = dq[0]
        # Hidden layer 2
        dh2 = (self.W3.T @ dq).flatten()
        dh2 *= (h2_pre > 0).astype(float)    # ReLU mask
        dW2 = np.outer(dh2, h1)
        db2 = dh2
        # Hidden layer 1
        dh1 = (self.W2.T @ dh2)
        dh1 *= (h1_pre > 0).astype(float)    # ReLU mask
        dW1 = np.outer(dh1, x)
        db1 = dh1
        return [dW1, db1, dW2, db2, dW3, db3]

    def _adam_step(self, grads: list) -> None:
        self._adam_t += 1
        t = self._adam_t
        b1, b2, eps = self._adam_beta1, self._adam_beta2, self._adam_eps
        params = self._params()
        for i, (p, g, m, v) in enumerate(zip(params, grads, self._adam_m, self._adam_v)):
            m[:] = b1 * m + (1 - b1) * g
            v[:] = b2 * v + (1 - b2) * g * g
            m_hat = m / (1 - b1 ** t)
            v_hat = v / (1 - b2 ** t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

    def _soft_update_target(self, tau: float = 1.0) -> None:
        """Copy online → target (hard update by default, tau=1)."""
        for src, dst in [
            (self.W1, self.tW1), (self.b1, self.tb1),
            (self.W2, self.tW2), (self.b2, self.tb2),
            (self.W3, self.tW3), (self.b3, self.tb3),
        ]:
            dst[:] = tau * src + (1 - tau) * dst

    def _push_buffer(self, features, reward: float) -> None:
        if len(self._buf_s) >= self._buf_size:
            self._buf_s.pop(0)
            self._buf_r.pop(0)
        self._buf_s.append(np.asarray(features, dtype=float))
        self._buf_r.append(float(reward))

    def _sample_batch(self):
        n = min(self.batch_size, len(self._buf_s))
        idx = self.rng.integers(0, len(self._buf_s), size=n)
        return [self._buf_s[i] for i in idx], [self._buf_r[i] for i in idx]

    # ── Public interface ─────────────────────────────────────────────────────────

    def select(self, candidates) -> Optional[object]:
        candidates = list(candidates)
        if not candidates:
            return None
        self.stats["decisions"] += 1
        if self.rng.random() < self.epsilon:
            self.stats["explorations"] += 1
            return candidates[int(self.rng.integers(0, len(candidates)))]
        return max(candidates, key=lambda c: self._forward(np.asarray(c.agent_features, dtype=float)))

    def update(self, features, action_key: str, reward: float) -> None:
        x = np.asarray(list(features), dtype=float)
        self._push_buffer(x, reward)
        self._step += 1

        if len(self._buf_s) < max(self.batch_size // 4, 8):
            self._record_update(reward=reward, loss=0.0)
            return

        batch_s, batch_r = self._sample_batch()
        total_loss = 0.0
        grads_acc = [np.zeros_like(p) for p in self._params()]

        for s_i, r_i in zip(batch_s, batch_r):
            # Single-step return: target = r  (no next-state transition stored)
            target = float(np.clip(r_i, -1.0, 1.0))
            q_val, cache = self._forward_with_cache(s_i)
            td_error = target - q_val
            total_loss += td_error * td_error
            grads = self._backward(cache, td_error)
            for acc, g in zip(grads_acc, grads):
                acc += g / len(batch_s)

        self._adam_step(grads_acc)

        if self._step % self.target_update_freq == 0:
            self._soft_update_target(tau=1.0)

        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self._record_update(reward=reward, loss=total_loss / max(len(batch_s), 1))

    def snapshot(self) -> Dict[str, object]:
        return {
            **super().snapshot(),
            "epsilon": round(self.epsilon, 5),
            "buffer_size": len(self._buf_s),
            "target_updates": self._step // self.target_update_freq,
        }


class A2CAgent(BasePlacementAgent):
    """Advantage Actor-Critic agent (online, single-step).

    The actor is a linear softmax over candidate scores + learned weights.
    The critic is a separate MLP that estimates V(s) as a baseline to reduce
    policy gradient variance.

    Because placement is a selection problem (choose one from k candidates),
    we treat each feasible candidate as an action and the policy as a softmax
    distribution over candidate Q-scores.
    """

    algorithm = "a2c"

    def __init__(
        self,
        feature_dim: int = 10,
        lr_actor: float = 0.003,
        lr_critic: float = 0.006,
        entropy_coef: float = 0.02,
        exploration_rate: float = 0.03,
        hidden: int = 48,
        seed: int = 42,
        enabled: bool = True,
    ):
        super().__init__(seed=seed, enabled=enabled)
        self.lr_actor = lr_actor
        self.lr_critic = lr_critic
        self.entropy_coef = entropy_coef
        self.exploration_rate = exploration_rate
        self.feature_dim = feature_dim

        rng = np.random.default_rng(seed)
        # Actor: linear weights over features → per-candidate logit adjustment
        self.actor_w = rng.normal(0.0, 0.05, feature_dim)

        # Critic: 2-layer MLP, feature_dim → hidden → 1
        scale1 = np.sqrt(2.0 / feature_dim)
        scale2 = np.sqrt(2.0 / hidden)
        self.cW1 = rng.normal(0.0, scale1, (hidden, feature_dim))
        self.cb1 = np.zeros(hidden)
        self.cW2 = rng.normal(0.0, scale2, (hidden, 1))
        self.cb2 = np.zeros(1)

    def _critic_forward(self, x: np.ndarray):
        h = np.maximum(0.0, self.cW1 @ x + self.cb1)
        return float((self.cW2.T @ h + self.cb2)[0]), h

    def select(self, candidates) -> Optional[object]:
        candidates = list(candidates)
        if not candidates:
            return None
        self.stats["decisions"] += 1

        feats = np.stack([np.asarray(c.agent_features, dtype=float) for c in candidates])
        # Logit = heuristic score + actor adjustment
        logits = np.array([c.score for c in candidates]) + feats @ self.actor_w
        logits -= logits.max()  # numerical stability
        probs = np.exp(logits)
        probs /= probs.sum()

        if self.rng.random() < self.exploration_rate:
            self.stats["explorations"] += 1
            idx = int(self.rng.choice(len(candidates), p=probs))
        else:
            idx = int(np.argmax(probs))
        return candidates[idx]

    def update(self, features, action_key: str, reward: float) -> None:
        # QoS rewards are reported asynchronously for concrete slice instances,
        # so train on the feature vector attached to that slice instead of the
        # most recent select() call.
        x = np.asarray(list(features), dtype=float)
        r = float(np.clip(reward, -1.0, 1.0))

        # Critic value estimate + advantage
        v, h = self._critic_forward(x)
        advantage = r - v

        # Single-step actor update for the realized placement feature.
        actor_update = advantage * x
        self.actor_w += self.lr_actor * actor_update

        # Critic gradient: MSE loss ∇ = -advantage * dV/dw
        dout = np.array([-advantage])
        dcW2 = np.outer(h, dout)
        dcb2 = dout
        dh = (self.cW2 @ dout).flatten() * (h > 0).astype(float)
        dcW1 = np.outer(dh, x)
        dcb1 = dh
        self.cW2 -= self.lr_critic * dcW2
        self.cb2 -= self.lr_critic * dcb2
        self.cW1 -= self.lr_critic * dcW1
        self.cb1 -= self.lr_critic * dcb1

        loss = advantage * advantage
        self._record_update(reward=reward, loss=float(loss))

    def snapshot(self) -> Dict[str, object]:
        return {
            **super().snapshot(),
            "actor_norm": float(np.linalg.norm(self.actor_w)),
            "exploration_rate": self.exploration_rate,
        }


def build_agent(kind: str, feature_dim: int = 9, lr: float = 0.035, epsilon: float = 0.015, seed: int = 42, enabled: bool = True) -> BasePlacementAgent:
    """Create a placement agent by experiment name."""

    if not enabled or kind == "heuristic":
        return BasePlacementAgent(seed=seed, enabled=False)
    if kind == "random":
        return RandomPlacementAgent(seed=seed, enabled=True)
    if kind == "epsilon_bandit":
        return EpsilonGreedyBanditAgent(lr=max(lr, 0.06), epsilon=max(epsilon, 0.08), seed=seed, enabled=True)
    if kind == "ucb_bandit":
        return UCBBanditAgent(lr=max(lr, 0.06), seed=seed, enabled=True)
    if kind == "q_learning":
        return TabularQAgent(lr=max(lr, 0.08), epsilon=max(epsilon, 0.06), seed=seed, enabled=True)
    if kind == "contextual_bandit":
        return ContextualSliceAgent(feature_dim=feature_dim, lr=lr, epsilon=epsilon, seed=seed, enabled=True)
    if kind == "dqn":
        return DQNAgent(feature_dim=feature_dim, lr=0.002, epsilon=0.10, seed=seed, enabled=True)
    if kind == "a2c":
        return A2CAgent(feature_dim=feature_dim, lr_actor=0.003, lr_critic=0.006, seed=seed, enabled=True)
    raise ValueError(f"unknown agent kind: {kind}")
