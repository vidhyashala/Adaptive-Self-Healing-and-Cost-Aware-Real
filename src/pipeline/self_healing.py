from dataclasses import dataclass


@dataclass
class HealthState:
    backlog: int
    failure_rate: float
    p95_latency_ms: float


class SelfHealingController:
    def __init__(self, backlog_th=20000, failure_th=0.03, latency_th=300):
        self.backlog_th = backlog_th
        self.failure_th = failure_th
        self.latency_th = latency_th

    def action(self, hs: HealthState) -> str:
        if hs.failure_rate > self.failure_th:
            return "reroute_to_fallback"
        if hs.backlog > self.backlog_th:
            return "prefer_low_cost"
        if hs.p95_latency_ms > self.latency_th:
            return "prefer_high_performance"
        return "none"
