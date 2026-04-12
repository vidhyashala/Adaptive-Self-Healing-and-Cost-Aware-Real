"""Generative Plan Synthesizer (GPS).

Samples novel execution plans conditioned on query state and risk.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import random
import torch
import torch.nn as nn


PLAN_TOKENS = [
    "hash_join",
    "merge_join",
    "broadcast_join",
    "shuffle_agg",
    "stream_agg",
    "index_probe",
    "late_materialize",
    "adaptive_partition",
    "prefetch",
    "spill_guard",
]


@dataclass
class PlanCandidate:
    operations: List[str]
    novelty: float
    risk_alignment: float


class GenerativePlanSynthesizer(nn.Module):
    def __init__(self, in_dim: int = 64, hidden: int = 64):
        super().__init__()
        self.gen = nn.GRU(input_size=in_dim + 3, hidden_size=hidden, batch_first=True)
        self.head = nn.Linear(hidden, len(PLAN_TOKENS))

    def generate(self, emb: torch.Tensor, context: Dict[str, float], steps: int = 5) -> PlanCandidate:
        seed = torch.cat(
            [
                emb,
                torch.tensor([context.get("risk", 0.0), context.get("skew", 0.0), context.get("load", 0.0)], dtype=torch.float32),
            ]
        )
        seq_in = seed.unsqueeze(0).unsqueeze(0).repeat(1, steps, 1)
        out, _ = self.gen(seq_in)
        logits = self.head(out.squeeze(0))
        probs = torch.softmax(logits, dim=-1)

        ops = []
        entropy = 0.0
        for t in range(steps):
            dist = probs[t].detach().numpy()
            idx = int(np_choice(dist))
            ops.append(PLAN_TOKENS[idx])
            entropy += float(-(probs[t] * torch.log(probs[t] + 1e-8)).sum())

        novelty = min(1.0, entropy / steps / 2.5)
        risk_alignment = 1.0 - abs(context.get("risk", 0.0) - (0.2 + 0.1 * ops.count("spill_guard") + 0.1 * ops.count("adaptive_partition")))
        return PlanCandidate(operations=ops, novelty=max(0.0, novelty), risk_alignment=max(0.0, min(1.0, risk_alignment)))


def np_choice(probabilities):
    r = random.random()
    c = 0.0
    for i, p in enumerate(probabilities):
        c += float(p)
        if r <= c:
            return i
    return len(probabilities) - 1
