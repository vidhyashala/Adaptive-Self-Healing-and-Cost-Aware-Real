"""RL environment wrapping query encoder + execution simulator."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch

from execution_simulator import BigQueryExecutionSimulator
from query_encoder import QueryDNAEncoder
from reward import compute_reward


@dataclass
class QueryWorkload:
    sql: str
    table_stats: Dict[str, float]
    trace_stats: Dict[str, float]


class WarehouseOptimizationEnv:
    def __init__(self, workloads: List[QueryWorkload], seed: int = 123):
        self.workloads = workloads
        self.encoder = QueryDNAEncoder()
        self.simulator = BigQueryExecutionSimulator(seed=seed)
        self.rng = np.random.default_rng(seed)
        self.weights = {"w1": 0.4, "w2": 0.25, "w3": 0.15, "w4": 0.1, "w5": 0.08, "w6": 0.02}
        self.baseline = {"latency": 15.0, "cost": 3.0, "utilization": 0.5, "energy": 1.5}
        self.idx = 0

    @property
    def state_dim(self) -> int:
        return 64 + 6

    @property
    def action_dims(self) -> Dict[str, int]:
        return {"join_order": 3, "execution": 3, "slots": 4, "pruning": 3}

    def reset(self) -> torch.Tensor:
        self.idx = int(self.rng.integers(0, len(self.workloads)))
        return self._encode_state(self.workloads[self.idx])

    def _encode_state(self, w: QueryWorkload) -> torch.Tensor:
        qf = self.encoder.encode(w.sql, w.table_stats, w.trace_stats)
        extra = torch.tensor(
            [
                w.table_stats["scan_gb"],
                w.table_stats["skew"],
                w.trace_stats["slot_usage"],
                w.trace_stats["latency_mean"],
                w.trace_stats["latency_std"],
                float(qf.join_count),
            ],
            dtype=torch.float32,
        )
        return torch.cat([qf.embedding, extra], dim=0)

    def step(self, action: Dict[str, int]) -> Tuple[torch.Tensor, float, bool, Dict[str, float]]:
        w = self.workloads[self.idx]
        sim_state = {
            "scan_gb": w.table_stats["scan_gb"],
            "joins": float(w.sql.lower().count(" join ")),
            "predicates": float(w.sql.lower().count(" and ") + w.sql.lower().count(" where ")),
            "skew": w.table_stats["skew"],
            "slot_usage": w.trace_stats["slot_usage"],
            "historical_skew": w.trace_stats["historical_skew"],
            "historical_latency": w.trace_stats["latency_mean"],
        }
        result = self.simulator.run(sim_state, action)
        reward = compute_reward(self.baseline, result, self.weights)

        info = {
            "latency": result.latency_s,
            "cost": result.cost_usd,
            "utilization": result.utilization,
            "energy": result.energy_proxy,
            "failed": float(result.failed),
            "drift": result.drift_score,
        }

        # One-step episodic setting per query; next query sampled.
        done = True
        next_state = self.reset()
        return next_state, reward, done, info
