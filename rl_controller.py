from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, Tuple


class RLAdaptiveController:
    """Lightweight Q-learning policy for weights selection."""

    ACTIONS = [
        {"latency": 1.4, "error": 1.2, "cost": 0.8, "util": 1.0, "risk": 1.4},
        {"latency": 1.0, "error": 1.0, "cost": 1.2, "util": 1.0, "risk": 1.0},
        {"latency": 0.8, "error": 1.5, "cost": 1.0, "util": 1.2, "risk": 1.6},
    ]

    def __init__(self, epsilon: float = 0.15, alpha: float = 0.2, gamma: float = 0.9):
        self.epsilon = epsilon
        self.alpha = alpha
        self.gamma = gamma
        self.q = defaultdict(lambda: [0.0 for _ in self.ACTIONS])

    @staticmethod
    def state_bucket(risk: float, pressure: float) -> Tuple[int, int]:
        return int(risk * 5), int(pressure * 5)

    def act(self, risk: float, pressure: float) -> int:
        s = self.state_bucket(risk, pressure)
        if random.random() < self.epsilon:
            return random.randrange(len(self.ACTIONS))
        return max(range(len(self.ACTIONS)), key=lambda a: self.q[s][a])

    def update(self, risk: float, pressure: float, action: int, reward: float, next_risk: float, next_pressure: float) -> None:
        s = self.state_bucket(risk, pressure)
        s2 = self.state_bucket(next_risk, next_pressure)
        td = reward + self.gamma * max(self.q[s2]) - self.q[s][action]
        self.q[s][action] += self.alpha * td

    def action_weights(self, action: int) -> Dict[str, float]:
        return self.ACTIONS[action]
