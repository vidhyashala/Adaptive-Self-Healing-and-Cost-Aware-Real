from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import mean, pstdev

try:
    import numpy as np
    from sklearn.ensemble import IsolationForest
except Exception:  # optional dependency fallback
    np = None
    IsolationForest = None


@dataclass
class HybridAnomalyConfig:
    z_threshold: float = 3.0
    iso_contamination: float = 0.05
    blend_weight: float = 0.6


class HybridAnomalyDetector:
    """Combines z-score with IsolationForest when available."""

    def __init__(self, cfg: HybridAnomalyConfig | None = None):
        self.cfg = cfg or HybridAnomalyConfig()
        self.model = IsolationForest(contamination=self.cfg.iso_contamination, random_state=42) if IsolationForest else None
        self.fitted = False
        self.mu = 0.0
        self.sigma = 1.0

    def fit(self, values):
        data = list(float(v) for v in values)
        if len(data) < 2:
            data = data + [data[0] + 1.0] if data else [0.0, 1.0]
        self.mu = float(mean(data))
        self.sigma = float(pstdev(data) + 1e-6)
        if self.model and np is not None:
            arr = np.array(data, dtype=float).reshape(-1, 1)
            self.model.fit(arr)
        self.fitted = True

    def score(self, value: float) -> float:
        if not self.fitted:
            self.fit([value])
        z = abs((value - self.mu) / self.sigma)
        z_prob = min(1.0, z / self.cfg.z_threshold)

        if self.model and np is not None:
            ml_raw = float(self.model.decision_function(np.array([[value]], dtype=float))[0])
            ml_prob = float(1.0 / (1.0 + math.exp(ml_raw)))
        else:
            ml_prob = z_prob

        return max(0.0, min(1.0, self.cfg.blend_weight * ml_prob + (1 - self.cfg.blend_weight) * z_prob))
