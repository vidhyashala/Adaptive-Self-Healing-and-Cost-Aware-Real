from __future__ import annotations

import random
from typing import Dict, Generator


def generate_stream(n_events: int, scenario: str) -> Generator[Dict, None, None]:
    for i in range(n_events):
        base = random.gauss(300, 60)
        is_anomaly = 0
        failure_injection = 0.0
        load_factor = 0.2

        if scenario == "burst":
            load_factor = 1.0 if i % 100 < 50 else 0.4
        elif scenario == "failure_injection":
            failure_injection = 0.06 if i % 80 < 40 else 0.01
            load_factor = 0.6

        if random.random() < 0.04:
            base += random.gauss(700, 120)
            is_anomaly = 1

        yield {
            "event_id": f"sim-{scenario}-{i}",
            "priority": 10 if is_anomaly else random.randint(1, 8),
            "value": max(0.0, base),
            "is_anomaly": is_anomaly,
            "load_factor": load_factor,
            "failure_injection": failure_injection,
            "backlog": int(load_factor * 60_000),
        }
