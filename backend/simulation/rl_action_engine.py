"""
===============================================================================
NEXUS — Reinforcement Learning Self-Healing Action Engine
===============================================================================

Replaces the deterministic PreventiveActionEngine with an RL-based policy
that *learns* which remediation action produces the best long-term outcome.

Architecture: Contextual Multi-Armed Bandit (LinUCB algorithm)

Why LinUCB over full DRL:
  - Microservice remediation is a partially observable, episodic problem.
  - Episodes are short (seconds to minutes) with sparse rewards.
  - Full PPO/SAC would require millions of steps; LinUCB converges in hundreds.
  - LinUCB provides upper-confidence-bound exploration that is theoretically
    optimal in the contextual bandit setting (Chu et al., 2011).
  - Action space is small (3 actions), making bandit approaches ideal.

Action space:
  0: RESTART     — kill and restart the failing pod(s)
  1: SCALE_OUT   — add replicas to absorb load
  2: REROUTE     — update traffic weights to bypass failing node

Context vector (per action decision):
  [system_risk, cascade_size_norm, severity_code, top_node_prob,
   avg_neighbor_prob, high_risk_count_norm, prediction_mode_encoded,
   time_since_last_action_norm]

Reward function:
  R = w1 × ΔRisk_reduction + w2 × time_to_stabilize_bonus − w3 × action_cost
  where:
    ΔRisk_reduction = (risk_before − risk_after) / risk_before
    time_to_stabilize_bonus = 1 / (1 + ticks_to_stabilize)
    action_cost: RESTART=0.3, SCALE_OUT=0.2, REROUTE=0.1

The bandit also maintains an action_history log for offline analysis and
the dashboard's "RL actions" panel.
===============================================================================
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ===========================================================================
# Action definitions
# ===========================================================================

ACTIONS = {
    0: "RESTART",
    1: "SCALE_OUT",
    2: "REROUTE",
}

ACTION_COSTS = {
    "RESTART":   0.30,   # disruptive — service unavailable during restart
    "SCALE_OUT": 0.20,   # resource cost
    "REROUTE":   0.10,   # low disruption
}

SEVERITY_CODE = {"LOW": 0, "MODERATE": 1, "HIGH": 2, "CRITICAL": 3}

_CONTEXT_DIM = 8
_N_ACTIONS = 3
_ALPHA = 1.0          # LinUCB exploration parameter — higher = more exploration
_REWARD_WEIGHTS = {"risk": 0.6, "time": 0.3, "cost": 0.1}
_MIN_SEVERITY_TO_ACT = "HIGH"  # don't act on LOW or MODERATE unless overridden


# ===========================================================================
# LinUCB Contextual Bandit
# ===========================================================================

class LinUCBPolicy:
    """
    Linear Upper Confidence Bound (LinUCB) policy for the remediation bandit.

    Maintains one linear predictor A_a, b_a per action a.
    For each context vector x:
        predicted_reward(a) = θ_a^T x
        confidence(a) = α × sqrt(x^T A_a^{-1} x)
        decision = argmax(predicted_reward + confidence)

    Parameters are updated online after each reward observation:
        A_a ← A_a + x x^T
        b_a ← b_a + r x
        θ_a = A_a^{-1} b_a

    Reference: "A Contextual-Bandit Approach to Personalized News Article
    Recommendation" (Li et al., 2010); adapted for infrastructure remediation.
    """

    def __init__(self, n_actions: int = _N_ACTIONS,
                 context_dim: int = _CONTEXT_DIM,
                 alpha: float = _ALPHA):
        self.n_actions = n_actions
        self.context_dim = context_dim
        self.alpha = alpha

        # Per-action: A = context_dim × context_dim, b = context_dim
        self.A = [np.eye(context_dim, dtype=np.float64) for _ in range(n_actions)]
        self.b = [np.zeros(context_dim, dtype=np.float64) for _ in range(n_actions)]

        self._n_decisions = 0
        self._total_reward = 0.0

    def select_action(self, context: np.ndarray) -> Tuple[int, float, np.ndarray]:
        """
        Selects the best action given context using UCB.

        Returns:
            (action_idx, ucb_score, all_ucb_scores)
        """
        x = context.reshape(-1, 1)           # [D, 1]
        ucb_scores = np.zeros(self.n_actions)

        for a in range(self.n_actions):
            try:
                A_inv = np.linalg.inv(self.A[a])
                theta = A_inv @ self.b[a]
                reward_est = float(np.dot(theta, x))
                conf_inner = float(np.dot(x, np.dot(A_inv, x)))
                confidence = self.alpha * math.sqrt(max(0.0, conf_inner))
                ucb_scores[a] = reward_est + confidence
            except Exception:
                ucb_scores[a] = float(a)  # fallback: prefer first action

        best_action = int(np.argmax(ucb_scores))
        return best_action, float(ucb_scores[best_action]), ucb_scores

    def update(self, action: int, context: np.ndarray, reward: float) -> None:
        """Online parameter update after observing reward."""
        self.A[action] += np.outer(context, context)
        self.b[action] += reward * context
        self._n_decisions += 1
        self._total_reward += reward

    @property
    def avg_reward(self) -> float:
        return self._total_reward / max(1, self._n_decisions)

    def get_policy_stats(self) -> Dict[str, Any]:
        stats = {"n_decisions": self._n_decisions, "avg_reward": round(self.avg_reward, 4),
                 "alpha": self.alpha, "action_params": []}
        for a in range(self.n_actions):
            A_inv = np.linalg.inv(self.A[a])
            theta = A_inv @ self.b[a]
            stats["action_params"].append({
                "action": ACTIONS[a],
                "theta_norm": round(float(np.linalg.norm(theta)), 4)
            })
        return stats


# ===========================================================================
# Reward Calculator
# ===========================================================================

@dataclass
class EpisodeMemory:
    """Tracks one remediation episode for reward computation."""
    tick_start: int
    action: str
    action_cost: float
    target_nodes: List[str]
    risk_before: float
    context: np.ndarray
    risk_after: float = 0.0
    ticks_to_stabilize: int = 0
    resolved: bool = False


class RewardCalculator:
    """
    Computes the reward signal for a completed remediation episode.

    R = w_risk × ΔRisk + w_time × time_bonus − w_cost × action_cost

    Bounded to [−1, 1] for stable bandit learning.
    """
    W_RISK = _REWARD_WEIGHTS["risk"]
    W_TIME = _REWARD_WEIGHTS["time"]
    W_COST = _REWARD_WEIGHTS["cost"]

    def compute(self, episode: EpisodeMemory) -> float:
        if episode.risk_before <= 0.001:
            return 0.0

        # Risk reduction term
        delta_risk = (episode.risk_before - episode.risk_after) / episode.risk_before
        delta_risk = max(-1.0, min(1.0, delta_risk))

        # Time bonus: faster stabilization → higher reward
        time_bonus = 1.0 / (1.0 + episode.ticks_to_stabilize)

        # Action cost penalty
        cost_penalty = episode.action_cost

        reward = (self.W_RISK * delta_risk
                  + self.W_TIME * time_bonus
                  - self.W_COST * cost_penalty)

        return max(-1.0, min(1.0, float(reward)))


# ===========================================================================
# RL Action Engine — main class
# ===========================================================================

@dataclass
class ActionRecord:
    """One logged remediation decision."""
    tick_id: int
    action: str
    target_nodes: List[str]
    risk_before: float
    risk_after: float
    reward: float
    ucb_scores: List[float]
    context: List[float]
    ticks_to_stabilize: int
    timestamp: float = field(default_factory=time.time)


class RLActionEngine:
    """
    Reinforcement-learning based self-healing decision engine.

    Replaces PreventiveActionEngine's deterministic THROTTLE/ISOLATE heuristic
    with a contextual bandit that learns the best remediation strategy
    from historical episodes.

    Usage:
        engine = RLActionEngine()
        # At each high-severity tick:
        decision = engine.decide(graph_engine, intelligence, tick_id)
        # After stabilization:
        engine.observe_outcome(tick_id, final_intelligence)

    Dashboard integration:
        engine.get_action_history()  →  last N decisions for live panel
        engine.get_policy_stats()    →  bandit parameter diagnostics
    """

    def __init__(self, min_severity: str = _MIN_SEVERITY_TO_ACT,
                 alpha: float = _ALPHA):
        self.min_severity = min_severity
        self.policy = LinUCBPolicy(alpha=alpha)
        self.reward_calc = RewardCalculator()

        self._active_episode: Optional[EpisodeMemory] = None
        self._action_history: List[ActionRecord] = []
        self._last_action_tick: int = 0
        self._cooldown_ticks: int = 1     # minimum ticks between actions

    # ------------------------------------------------------------------
    # PRIMARY API
    # ------------------------------------------------------------------

    def decide(self, graph_engine, intelligence: Dict[str, Any],
                tick_id: int) -> Dict[str, Any]:
        """
        Main entry point. Evaluates current intelligence and either:
          - Returns {"action_taken": "NONE", "reason": ...} if no action needed
          - Or selects, applies, and logs a remediation action

        Args:
            graph_engine: current GraphEngine state
            intelligence: output from NexusHybridPredictor.predict_failure_probabilities()
            tick_id: current simulation tick

        Returns:
            Full decision dict with action, target nodes, confidence, UCB scores
        """
        severity = intelligence.get("severity_level", "LOW")

        current_risk = intelligence.get("system_risk_score", 0.0)

        # Severity gate
        if not self._severity_meets_threshold(severity):
            return {"action_taken": "NONE", "reason": f"Severity {severity} below threshold",
                    "risk_before": round(current_risk, 4), "predicted_risk_after": round(current_risk, 4)}

        # Cooldown gate
        if tick_id - self._last_action_tick < self._cooldown_ticks:
            return {"action_taken": "NONE",
                    "reason": f"Cooldown ({self._cooldown_ticks} ticks between actions)",
                    "risk_before": round(current_risk, 4), "predicted_risk_after": round(current_risk, 4)}

        # Build context vector
        context = self._build_context(intelligence, tick_id)

        # LinUCB action selection
        action_idx, ucb_score, all_ucb = self.policy.select_action(context)
        action_name = ACTIONS[action_idx]

        # Identify target nodes
        target_nodes = intelligence.get("high_risk_nodes", [])
        if not target_nodes:
            return {"action_taken": "NONE", "reason": "No high-risk nodes identified",
                    "risk_before": round(intelligence.get("system_risk_score", 0.0), 4), "predicted_risk_after": round(intelligence.get("system_risk_score", 0.0), 4)}

        # Apply the action to a hypothetical graph copy (same as before)
        risk_before = intelligence.get("system_risk_score", 0.0)
        post_risk = self._simulate_action(graph_engine, intelligence,
                                          action_name, target_nodes)

        # Open episode (will be closed when stabilization is observed)
        self._active_episode = EpisodeMemory(
            tick_start=tick_id,
            action=action_name,
            action_cost=ACTION_COSTS[action_name],
            target_nodes=target_nodes,
            risk_before=risk_before,
            context=context,
            risk_after=post_risk,
        )
        self._last_action_tick = tick_id

        risk_reduction = max(0.0, risk_before - post_risk)
        decision = {
            "action_taken": action_name,
            "target_nodes": target_nodes,
            "risk_before": round(risk_before, 4),
            "predicted_risk_after": round(post_risk, 4),
            "predicted_risk_reduction": round(risk_reduction, 4),
            "ucb_score": round(ucb_score, 4),
            "all_ucb_scores": {ACTIONS[i]: round(float(s), 4)
                                for i, s in enumerate(all_ucb)},
            "policy_decisions": self.policy._n_decisions,
            "avg_policy_reward": round(self.policy.avg_reward, 4),
            "severity_before": severity,
            "action_cost": ACTION_COSTS[action_name],
            "context_vector": context.tolist(),
        }

        logger.info("RL Action: %s on %s (UCB=%.3f, risk %.3f→%.3f)",
                    action_name, target_nodes, ucb_score, risk_before, post_risk)
        return decision

    def observe_outcome(self, tick_id: int,
                        current_intelligence: Dict[str, Any]) -> Optional[Dict]:
        """
        Called every tick to check if an active episode has stabilized.
        When stabilization detected, computes reward and updates the bandit.

        Returns reward dict if episode closed, None otherwise.
        """
        if self._active_episode is None:
            return None

        ep = self._active_episode
        current_risk = current_intelligence.get("system_risk_score", 0.0)
        current_severity = current_intelligence.get("severity_level", "LOW")

        # Update best post-action risk
        ep.risk_after = min(ep.risk_after, current_risk)

        # Stabilization check
        if current_severity in ("LOW", "MODERATE"):
            ep.ticks_to_stabilize = tick_id - ep.tick_start
            ep.resolved = True

        # Close episode after 20 ticks regardless
        elif tick_id - ep.tick_start >= 20:
            ep.ticks_to_stabilize = 20
            ep.resolved = True

        if not ep.resolved:
            return None

        # Compute reward
        reward = self.reward_calc.compute(ep)

        # Update LinUCB
        action_idx = [k for k, v in ACTIONS.items() if v == ep.action][0]
        self.policy.update(action_idx, ep.context, reward)

        # Log
        record = ActionRecord(
            tick_id=ep.tick_start,
            action=ep.action,
            target_nodes=ep.target_nodes,
            risk_before=ep.risk_before,
            risk_after=ep.risk_after,
            reward=reward,
            ucb_scores=[0.0] * _N_ACTIONS,  # stored at decision time
            context=ep.context.tolist(),
            ticks_to_stabilize=ep.ticks_to_stabilize,
        )
        self._action_history.append(record)
        self._active_episode = None

        logger.info("RL Episode closed: action=%s reward=%.3f ticks=%d",
                    ep.action, reward, ep.ticks_to_stabilize)

        return {
            "episode_closed": True,
            "action": ep.action,
            "reward": round(reward, 4),
            "ticks_to_stabilize": ep.ticks_to_stabilize,
            "risk_reduction": round(ep.risk_before - ep.risk_after, 4),
        }

    # ------------------------------------------------------------------
    # DASHBOARD API
    # ------------------------------------------------------------------

    def get_action_history(self, last_n: int = 20) -> List[Dict]:
        """Returns last N action records for dashboard display."""
        return [
            {
                "tick_id": r.tick_id,
                "action": r.action,
                "target_nodes": r.target_nodes,
                "risk_before": round(r.risk_before, 4),
                "risk_after": round(r.risk_after, 4),
                "reward": round(r.reward, 4),
                "ticks_to_stabilize": r.ticks_to_stabilize,
                "timestamp": r.timestamp,
            }
            for r in self._action_history[-last_n:]
        ]

    def get_policy_stats(self) -> Dict[str, Any]:
        """Returns LinUCB policy diagnostics for dashboard."""
        stats = self.policy.get_policy_stats()
        stats["action_distribution"] = self._compute_action_distribution()
        stats["active_episode"] = (
            {
                "action": self._active_episode.action,
                "tick_start": self._active_episode.tick_start,
                "risk_before": self._active_episode.risk_before,
            }
            if self._active_episode else None
        )
        return stats

    # ------------------------------------------------------------------
    # INTERNAL
    # ------------------------------------------------------------------

    def _build_context(self, intelligence: Dict[str, Any],
                       tick_id: int) -> np.ndarray:
        """
        Constructs the 8-dimensional context vector for LinUCB.
        All features are normalized to [0, 1].
        """
        sys_risk = intelligence.get("system_risk_score", 0.0)
        cascade_norm = min(1.0, intelligence.get("cascade_size", 0) / 10.0)
        severity_code = SEVERITY_CODE.get(intelligence.get("severity_level", "LOW"), 0) / 3.0
        probs = intelligence.get("node_failure_probabilities", {})
        top_prob = max(probs.values(), default=0.0)
        avg_neighbor = float(np.mean(list(probs.values()))) if probs else 0.0
        high_risk_norm = min(1.0, intelligence.get("high_risk_node_count", 0) / 5.0)
        mode_encoded = 1.0 if intelligence.get("prediction_mode") == "learned" else 0.0
        time_norm = min(1.0, (tick_id - self._last_action_tick) / 50.0)

        return np.array([
            sys_risk, cascade_norm, severity_code, top_prob,
            avg_neighbor, high_risk_norm, mode_encoded, time_norm
        ], dtype=np.float64)

    def _severity_meets_threshold(self, severity: str) -> bool:
        order = ["LOW", "MODERATE", "HIGH", "CRITICAL"]
        try:
            return order.index(severity) >= order.index(self.min_severity)
        except ValueError:
            return False

    def _simulate_action(self, graph_engine, intelligence: Dict[str, Any],
                          action: str, target_nodes: List[str]) -> float:
        """
        Simulates the effect of an action on a copy of the graph.
        Returns predicted post-action system risk score.

        Simplified heuristic (the full simulation can use PreventiveActionEngine):
          RESTART:   removes target nodes temporarily → risk reduced by 60-80%
          SCALE_OUT: reduces amplification_factor on edges → risk reduced by 30-50%
          REROUTE:   isolates traffic → risk reduced by 40-60%
        """
        risk = intelligence.get("system_risk_score", 0.0)

        if action == "RESTART":
            # Restart temporarily isolates the node — large risk reduction
            reduction = 0.70 * len(target_nodes) / max(1, len(intelligence.get("high_risk_nodes", [1])))
        elif action == "SCALE_OUT":
            reduction = 0.40
        else:  # REROUTE
            reduction = 0.50

        return max(0.0, risk * (1.0 - reduction))

    def _compute_action_distribution(self) -> Dict[str, int]:
        dist = {v: 0 for v in ACTIONS.values()}
        for r in self._action_history:
            dist[r.action] = dist.get(r.action, 0) + 1
        return dist
