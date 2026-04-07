from dataclasses import dataclass
from typing import Dict, List
import random


@dataclass
class RoutingContext:
    priority: int
    backlog: int
    anomaly_score: float
    est_cost_pressure: float


@dataclass
class RewardWeights:
    alpha: float = 1.0
    beta: float = 1.0
    gamma: float = 1.0


class AdaptiveRoutingEngine:
    """Hybrid rule + epsilon-greedy multi-armed bandit routing."""

    def __init__(self, lanes: List[str] | None = None, epsilon: float = 0.1) -> None:
        self.lanes = lanes or ["high_performance", "low_cost", "fallback"]
        self.epsilon = epsilon
        self.fast_bias = 0.5
        self.q_values: Dict[str, float] = {lane: 0.0 for lane in self.lanes}
        self.arm_counts: Dict[str, int] = {lane: 0 for lane in self.lanes}

    @staticmethod
    def compute_reward(cost: float, latency: float, failure_rate: float, w: RewardWeights) -> float:
        return -1.0 * (w.alpha * cost + w.beta * latency + w.gamma * failure_rate)

    def update_reward(self, lane: str, reward: float) -> None:
        self.arm_counts[lane] += 1
        n = self.arm_counts[lane]
        self.q_values[lane] += (reward - self.q_values[lane]) / n
        self.fast_bias = max(0.1, min(0.9, self.fast_bias + 0.01 * reward))

    def choose_lane(self, override: str = "") -> str:
        if override in self.q_values:
            return override
        if random.random() < self.epsilon:
            return random.choice(self.lanes)
        return max(self.q_values, key=self.q_values.get)

    def decide_lane(self, ctx: RoutingContext, override: str = "") -> str:
        """Context-aware prior + bandit decision."""
        if override in self.q_values:
            return override

        if ctx.anomaly_score > 0.9 or ctx.priority >= 9:
            return "high_performance"
        if ctx.est_cost_pressure > 0.8 or ctx.backlog > 50_000:
            return "low_cost"
        return self.choose_lane()
