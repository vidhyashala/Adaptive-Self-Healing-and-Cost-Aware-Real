"""Live Query Mutation Engine (LQME)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


ACTIONS = [
    "reorder_joins",
    "switch_join_strategy",
    "increase_parallelism",
    "activate_cache",
    "dynamic_predicate_pushdown",
    "guarded_spill_to_disk",
    "partial_result_checkpoint",
]


@dataclass
class MutationDecision:
    action: str
    reason: str


class LiveQueryMutationEngine:
    def choose_action(self, forecast: Dict[str, float], plan_ops: List[str], state: Dict[str, float]) -> MutationDecision:
        if forecast["failure_prob"] > 0.6:
            return MutationDecision("partial_result_checkpoint", "High failure probability, preserving recoverability")
        if forecast["latency_spike"] > 0.55:
            return MutationDecision("increase_parallelism", "Latency spike predicted")
        if forecast["cost_explosion"] > 0.6:
            return MutationDecision("guarded_spill_to_disk", "Cost explosion risk due to memory pressure")
        if "broadcast_join" in plan_ops and state.get("skew", 0.0) > 0.5:
            return MutationDecision("switch_join_strategy", "Skew makes broadcast unstable")
        if "adaptive_partition" in plan_ops:
            return MutationDecision("reorder_joins", "Exploit adaptive partitions with better join ordering")
        return MutationDecision("dynamic_predicate_pushdown", "Default lightweight mutation for opportunistic pruning")
