from dataclasses import dataclass


@dataclass
class RoutingContext:
    priority: int
    backlog: int
    anomaly_score: float
    est_cost_pressure: float


class AdaptiveRoutingEngine:
    """Hybrid rule + reward-updated scorer (bandit-like)."""

    def __init__(self) -> None:
        self.fast_bias = 0.5

    def update_reward(self, reward: float) -> None:
        self.fast_bias = max(0.1, min(0.9, self.fast_bias + 0.05 * reward))

    def decide_lane(self, ctx: RoutingContext, override: str = "") -> str:
        if override in {"fast", "batch"}:
            return override

        fast_score = (
            0.45 * (ctx.priority / 10.0)
            + 0.20 * ctx.anomaly_score
            + 0.25 * (1.0 if ctx.backlog < 10000 else 0.0)
            + 0.10 * self.fast_bias
            - 0.35 * ctx.est_cost_pressure
        )
        return "fast" if fast_score >= 0.45 else "batch"
