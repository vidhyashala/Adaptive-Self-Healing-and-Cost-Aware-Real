"""Query Consciousness Module (QCM).

Stores per-query identity memory, risk profile, and learned adaptation traces.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List

import numpy as np


@dataclass
class QueryMemory:
    query_id: str
    executions: int = 0
    avg_latency: float = 0.0
    avg_cost: float = 0.0
    risk_profile: float = 0.0
    failure_rate: float = 0.0
    adaptation_history: Deque[str] = field(default_factory=lambda: deque(maxlen=30))


class QueryConsciousnessModule:
    """Self-awareness state for each query signature."""

    def __init__(self):
        self.memories: Dict[str, QueryMemory] = {}

    def get_or_create(self, query_id: str) -> QueryMemory:
        if query_id not in self.memories:
            self.memories[query_id] = QueryMemory(query_id=query_id)
        return self.memories[query_id]

    def update(self, query_id: str, latency: float, cost: float, failed: bool, action: str) -> QueryMemory:
        mem = self.get_or_create(query_id)
        mem.executions += 1
        alpha = 1.0 / mem.executions
        mem.avg_latency = (1 - alpha) * mem.avg_latency + alpha * latency
        mem.avg_cost = (1 - alpha) * mem.avg_cost + alpha * cost
        mem.failure_rate = (1 - alpha) * mem.failure_rate + alpha * float(failed)
        mem.risk_profile = float(np.clip(0.5 * mem.failure_rate + 0.3 * (mem.avg_latency / 200.0) + 0.2 * (mem.avg_cost / 120.0), 0.0, 1.0))
        mem.adaptation_history.append(action)
        return mem

    def summarize(self) -> List[Dict[str, float]]:
        return [
            {
                "query_id": m.query_id,
                "executions": m.executions,
                "avg_latency": m.avg_latency,
                "avg_cost": m.avg_cost,
                "risk": m.risk_profile,
                "failure_rate": m.failure_rate,
            }
            for m in self.memories.values()
        ]
