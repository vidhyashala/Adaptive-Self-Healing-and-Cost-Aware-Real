"""BigQuery-like execution simulator for latency/cost/resource dynamics."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class ExecutionResult:
    latency_s: float
    cost_usd: float
    utilization: float
    energy_proxy: float
    failed: bool
    drift_score: float


class BigQueryExecutionSimulator:
    """Approximate BigQuery behavior with slot, skew, and planning interactions."""

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

    def run(self, state: Dict[str, float], actions: Dict[str, int]) -> ExecutionResult:
        scan_gb = state["scan_gb"]
        joins = state["joins"]
        predicates = state["predicates"]
        skew = state["skew"]
        slots_in_use = state["slot_usage"]

        join_order_action = actions["join_order"]  # 0=heuristic,1=left-deep,2=bushy
        exec_strategy = actions["execution"]  # 0=hash,1=broadcast,2=adaptive
        slot_alloc = actions["slots"]  # 0..3 => 100..400
        pruning = actions["pruning"]  # 0=none,1=partition,2=partition+cluster

        slot_target = 100 + 100 * slot_alloc
        slot_efficiency = 1.0 - abs(slot_target - slots_in_use) / 500
        slot_efficiency = max(0.35, slot_efficiency)

        join_penalty = [1.15, 1.05, 0.9][join_order_action]
        strategy_penalty = [1.0 + 0.1 * skew, 1.0 + 0.25 * max(0, skew - 0.3), 0.85 + 0.1 * skew][exec_strategy]
        pruning_gain = [1.0, 0.82, 0.7][pruning]

        base_latency = 1.5 + 0.32 * scan_gb + 0.8 * joins + 0.25 * predicates
        latency = base_latency * join_penalty * strategy_penalty * pruning_gain / slot_efficiency
        latency *= self.rng.normal(1.0, 0.04)

        cost = 0.015 * scan_gb * pruning_gain + 0.0025 * slot_target * (latency / 10)
        cost *= 1.0 + 0.3 * skew

        utilization = min(1.0, 0.35 + 0.15 * joins + 0.45 * slot_efficiency - 0.1 * (slot_alloc == 3))
        energy = 0.4 * slot_target / 100 + 0.09 * latency + 0.2 * skew

        drift = abs(skew - state["historical_skew"]) + abs(latency - state["historical_latency"]) / 20
        fail_prob = max(0.01, 0.02 + 0.07 * skew + 0.06 * (slot_alloc == 0 and joins >= 3) + 0.04 * (pruning == 0))
        failed = self.rng.random() < min(0.45, fail_prob)

        if failed:
            latency *= 1.35
            cost *= 1.18
            utilization *= 0.75
            energy *= 1.2

        return ExecutionResult(
            latency_s=float(latency),
            cost_usd=float(cost),
            utilization=float(utilization),
            energy_proxy=float(energy),
            failed=bool(failed),
            drift_score=float(drift),
        )
