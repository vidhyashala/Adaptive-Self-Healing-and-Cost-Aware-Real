from __future__ import annotations

from dataclasses import dataclass
import random


@dataclass
class PipelineResult:
    lane: str
    latency_ms: float
    cost_usd: float
    failed: bool


class PipelineExecutor:
    """Simulated lane execution model for reproducible experiments."""

    profiles = {
        "high_performance": {"latency_ms": 50, "cost_usd": 0.000010, "fail_prob": 0.005},
        "low_cost": {"latency_ms": 220, "cost_usd": 0.000003, "fail_prob": 0.015},
        "fallback": {"latency_ms": 120, "cost_usd": 0.000006, "fail_prob": 0.008},
    }

    def execute(self, lane: str, load_factor: float, failure_injection: float = 0.0) -> PipelineResult:
        p = self.profiles[lane]
        latency = p["latency_ms"] * (1 + 0.7 * load_factor) * random.uniform(0.9, 1.1)
        cost = p["cost_usd"] * (1 + 0.3 * load_factor)
        fail_prob = min(0.9, p["fail_prob"] + failure_injection)
        failed = random.random() < fail_prob
        return PipelineResult(lane=lane, latency_ms=latency, cost_usd=cost, failed=failed)
