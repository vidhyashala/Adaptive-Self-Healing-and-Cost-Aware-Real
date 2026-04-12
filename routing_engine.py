from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass
class RouteState:
    route_id: str
    latency_ms: float
    error_rate: float
    cost_per_mb: float
    capacity: float
    load: float = 0.0

    @property
    def utilization(self) -> float:
        return min(1.0, self.load / max(self.capacity, 1e-6))


class AdaptiveRoutingEngine:
    """ARE++: multi-objective route scoring with health-aware adaptation."""

    def __init__(self, routes: List[RouteState]):
        self.routes: Dict[str, RouteState] = {r.route_id: r for r in routes}

    def update_route_metrics(self, route_id: str, latency_ms: float, error_rate: float, capacity: float) -> None:
        route = self.routes[route_id]
        route.latency_ms = latency_ms
        route.error_rate = error_rate
        route.capacity = capacity

    def choose_route(self, size_mb: float, risk_score: float, weights: Dict[str, float]) -> str:
        scores = {}
        for rid, route in self.routes.items():
            projected_util = (route.load + size_mb) / max(route.capacity, 1e-6)
            score = (
                weights.get("latency", 1.0) * route.latency_ms
                + weights.get("error", 1.0) * route.error_rate * 1000
                + weights.get("cost", 1.0) * route.cost_per_mb * size_mb
                + weights.get("util", 1.0) * projected_util * 100
                + weights.get("risk", 1.0) * risk_score * (1 + route.error_rate) * 50
            )
            scores[rid] = score

        chosen = min(scores, key=scores.get)
        self.routes[chosen].load += size_mb
        return chosen

    def decay_load(self, factor: float = 0.92) -> None:
        for route in self.routes.values():
            route.load *= factor

    def snapshot(self) -> Dict[str, Dict[str, float]]:
        return {
            rid: {
                "latency": r.latency_ms,
                "error": r.error_rate,
                "cost": r.cost_per_mb,
                "util": r.utilization,
            }
            for rid, r in self.routes.items()
        }
