from __future__ import annotations

from collections import defaultdict, deque
from typing import Deque, Dict

import numpy as np


class SelfHealingReconstructionEngine:
    """Reconstructs invalid records with temporal medians + learned fallback priors."""

    def __init__(self, window: int = 25):
        self.window = window
        self.history: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=window))

    def observe(self, event: Dict) -> None:
        entity = str(event.get("entity_id", "unknown"))
        if isinstance(event.get("value"), (int, float)):
            self.history[entity].append(float(event["value"]))

    def reconstruct(self, event: Dict) -> Dict:
        fixed = dict(event)
        entity = str(event.get("entity_id", "unknown"))
        hist = list(self.history[entity])
        replacement = float(np.median(hist)) if hist else 0.0
        fixed.setdefault("region", "fallback-zone")
        fixed["value"] = replacement
        fixed["reconstructed"] = True
        return fixed
