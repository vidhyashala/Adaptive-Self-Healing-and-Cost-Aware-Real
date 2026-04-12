"""Execution simulator for Q-SAGE experiments."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass
class SimulationResult:
    latency: float
    cost: float
    failed: bool
    adaptability: float


class ExecutionSimulator:
    def __init__(self, seed: int = 7):
        self.rng = np.random.default_rng(seed)

    def _scenario_factors(self, scenario: str) -> Dict[str, float]:
        mapping = {
            "normal": {"load": 0.3, "skew": 0.1, "failure_bias": 0.05},
            "skewed": {"load": 0.5, "skew": 0.8, "failure_bias": 0.15},
            "failure": {"load": 0.7, "skew": 0.4, "failure_bias": 0.45},
            "high_load": {"load": 0.95, "skew": 0.3, "failure_bias": 0.25},
        }
        return mapping[scenario]

    def run(self, strategy: str, scenario: str, mutation_action: str) -> SimulationResult:
        f = self._scenario_factors(scenario)
        base_latency = 80 + 90 * f["load"] + 50 * f["skew"]
        base_cost = 40 + 65 * f["load"] + 35 * f["skew"]

        strategy_bonus = {
            "static": (1.0, 1.0, 0.0),
            "rl": (0.9, 0.92, 0.1),
            "random": (1.15, 1.1, -0.05),
            "q_sage": (0.82, 0.85, 0.25),
        }[strategy]

        mutation_effect = {
            "increase_parallelism": (-10, 8, 0.15),
            "guarded_spill_to_disk": (8, -6, 0.1),
            "switch_join_strategy": (-7, -4, 0.12),
            "partial_result_checkpoint": (12, 5, 0.22),
            "reorder_joins": (-9, -3, 0.14),
            "dynamic_predicate_pushdown": (-5, -2, 0.09),
            "activate_cache": (-6, -4, 0.1),
        }.get(mutation_action, (0, 0, 0.0))

        latency = base_latency * strategy_bonus[0] + mutation_effect[0] + self.rng.normal(0, 4)
        cost = base_cost * strategy_bonus[1] + mutation_effect[1] + self.rng.normal(0, 3)

        fail_prob = np.clip(f["failure_bias"] + (1 - strategy_bonus[0]) * 0.08 - mutation_effect[2] * 0.2 + self.rng.normal(0, 0.03), 0.01, 0.9)
        failed = bool(self.rng.random() < fail_prob)
        adaptability = float(np.clip(strategy_bonus[2] + mutation_effect[2] + (0.2 if scenario in {"failure", "high_load"} else 0.0), 0.0, 1.0))
        return SimulationResult(latency=float(max(20, latency)), cost=float(max(8, cost)), failed=failed, adaptability=adaptability)


def scenario_queries() -> List[Dict[str, str]]:
    return [
        {"id": "q1", "sql": "SELECT region, SUM(sales) FROM fact GROUP BY region", "scenario": "normal"},
        {"id": "q2", "sql": "SELECT * FROM orders o JOIN users u ON o.uid=u.id JOIN items i ON i.id=o.item_id", "scenario": "skewed"},
        {"id": "q3", "sql": "SELECT user_id, COUNT(*) FROM clicks WHERE ts > now()-interval '1 day' GROUP BY user_id", "scenario": "high_load"},
        {"id": "q4", "sql": "SELECT a.* FROM huge_a a JOIN huge_b b ON a.k=b.k WHERE b.status='x'", "scenario": "failure"},
    ]
