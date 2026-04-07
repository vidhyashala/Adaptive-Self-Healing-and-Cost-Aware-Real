from __future__ import annotations

from dataclasses import dataclass, asdict
from statistics import mean
from typing import List


@dataclass
class EventMetric:
    scenario: str
    strategy: str
    lane: str
    latency_ms: float
    cost_usd: float
    failed: int
    is_anomaly: int
    pred_anomaly: int


class MetricsStore:
    def __init__(self):
        self.rows: List[EventMetric] = []

    def add(self, m: EventMetric):
        self.rows.append(m)

    @staticmethod
    def percentile(values: list[float], p: float) -> float:
        if not values:
            return 0.0
        values = sorted(values)
        k = int(round((p / 100.0) * (len(values) - 1)))
        return float(values[k])

    def summary(self):
        lat = [r.latency_ms for r in self.rows]
        costs = [r.cost_usd for r in self.rows]
        fails = [r.failed for r in self.rows]
        return {
            "count": len(self.rows),
            "throughput_eps": len(self.rows) / 60.0,
            "latency_p50": self.percentile(lat, 50),
            "latency_p95": self.percentile(lat, 95),
            "latency_p99": self.percentile(lat, 99),
            "cost_per_event": float(mean(costs)) if costs else 0.0,
            "failure_rate": float(mean(fails)) if fails else 0.0,
        }

    def as_dicts(self):
        return [asdict(r) for r in self.rows]
