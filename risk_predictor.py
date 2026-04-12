from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import torch
import torch.nn as nn


class RiskNet(nn.Module):
    def __init__(self, in_dim: int = 6):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 24),
            nn.ReLU(),
            nn.Linear(24, 12),
            nn.ReLU(),
            nn.Linear(12, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


@dataclass
class PredictiveCorruptionEngine:
    model: RiskNet

    def predict(self, features: List[float]) -> float:
        x = torch.tensor(features, dtype=torch.float32).view(1, -1)
        with torch.no_grad():
            return float(self.model(x).item())


class RiskTrainer:
    def __init__(self, in_dim: int = 6, lr: float = 1e-3):
        self.model = RiskNet(in_dim)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn = nn.BCELoss()

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 10) -> RiskNet:
        x = torch.tensor(X, dtype=torch.float32)
        t = torch.tensor(y.reshape(-1, 1), dtype=torch.float32)
        for _ in range(epochs):
            self.opt.zero_grad()
            pred = self.model(x)
            loss = self.loss_fn(pred, t)
            loss.backward()
            self.opt.step()
        return self.model
