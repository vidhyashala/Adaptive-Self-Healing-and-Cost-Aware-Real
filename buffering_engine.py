from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List


@dataclass
class BufferItem:
    event_id: int
    route_id: str
    payload: dict
    priority: float


class SmartBufferingMechanism:
    """SBM++: priority queues with backpressure-aware resizing."""

    def __init__(self, max_size: int = 5000):
        self.max_size = max_size
        self.buffer: Deque[BufferItem] = deque()

    def push(self, item: BufferItem) -> bool:
        if len(self.buffer) >= self.max_size:
            # drop lowest priority item under pressure
            min_idx = min(range(len(self.buffer)), key=lambda i: list(self.buffer)[i].priority)
            if item.priority <= list(self.buffer)[min_idx].priority:
                return False
            del self.buffer[min_idx]
        self.buffer.append(item)
        return True

    def pop_batch(self, n: int) -> List[BufferItem]:
        out: List[BufferItem] = []
        for _ in range(min(n, len(self.buffer))):
            out.append(self.buffer.popleft())
        return out

    def adapt(self, pressure: float) -> None:
        if pressure > 0.85:
            self.max_size = int(self.max_size * 1.2)
        elif pressure < 0.35 and self.max_size > 1000:
            self.max_size = int(self.max_size * 0.95)

    def stats(self) -> Dict[str, float]:
        return {
            "size": len(self.buffer),
            "max_size": self.max_size,
            "pressure": len(self.buffer) / max(self.max_size, 1),
        }
