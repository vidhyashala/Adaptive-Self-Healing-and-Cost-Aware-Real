"""Predictive Failure Engine (PFE)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn


@dataclass
class FailureForecast:
    latency_spike: float
    failure_prob: float
    cost_explosion: float


class PredictiveFailureEngine(nn.Module):
    def __init__(self, in_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim + 5, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 3),
            nn.Sigmoid(),
        )

    def forward(self, emb: torch.Tensor, context: Dict[str, float]) -> FailureForecast:
        x = torch.cat(
            [
                emb,
                torch.tensor(
                    [
                        context.get("latency", 0.0) / 200.0,
                        context.get("cost", 0.0) / 100.0,
                        context.get("cpu", 0.0),
                        context.get("mem", 0.0),
                        context.get("risk", 0.0),
                    ],
                    dtype=torch.float32,
                ),
            ]
        )
        out = self.net(x)
        return FailureForecast(latency_spike=float(out[0]), failure_prob=float(out[1]), cost_explosion=float(out[2]))
