"""Multi-objective reward for cloud warehouse query optimization."""
from __future__ import annotations

from typing import Dict

from execution_simulator import ExecutionResult


def compute_reward(
    baseline: Dict[str, float],
    result: ExecutionResult,
    weights: Dict[str, float],
) -> float:
    lat_red = (baseline["latency"] - result.latency_s) / max(baseline["latency"], 1e-6)
    cost_red = (baseline["cost"] - result.cost_usd) / max(baseline["cost"], 1e-6)
    efficiency = result.utilization - baseline["utilization"]

    drift_penalty = result.drift_score
    failure_penalty = 1.0 if result.failed else 0.0
    energy_penalty = max(0.0, result.energy_proxy - baseline["energy"]) / max(baseline["energy"], 1e-6)

    reward = (
        weights["w1"] * lat_red
        + weights["w2"] * cost_red
        + weights["w3"] * efficiency
        - weights["w4"] * drift_penalty
        - weights["w5"] * failure_penalty
        - weights["w6"] * energy_penalty
    )
    return float(reward)
