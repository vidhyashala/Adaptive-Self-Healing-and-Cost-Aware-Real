"""Optimization policies and baseline strategies."""
from __future__ import annotations

from typing import Dict

import numpy as np


def rule_based_policy(state_vec) -> Dict[str, int]:
    scan_gb = float(state_vec[64].item())
    skew = float(state_vec[65].item())
    joins = int(state_vec[69].item())

    join_order = 2 if joins >= 2 else 1
    execution = 2 if skew > 0.25 else 0
    slots = 3 if scan_gb > 20 else 2
    pruning = 2 if scan_gb > 10 else 1
    return {"join_order": join_order, "execution": execution, "slots": slots, "pruning": pruning}


def random_policy(action_dims: Dict[str, int]) -> Dict[str, int]:
    return {k: int(np.random.randint(0, n)) for k, n in action_dims.items()}


def greedy_policy(state_vec) -> Dict[str, int]:
    # Optimizes latency greedily and may over-spend slots.
    joins = int(state_vec[69].item())
    skew = float(state_vec[65].item())
    return {
        "join_order": 2 if joins > 1 else 1,
        "execution": 2 if skew > 0.2 else 1,
        "slots": 3,
        "pruning": 2,
    }
