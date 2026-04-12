from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd


@dataclass
class StreamScenario:
    throughput: int = 1200
    corruption_prob: float = 0.08
    schema_drift_prob: float = 0.05
    resource_stress_prob: float = 0.12


def generate_event(event_id: int, ts: int, scenario: StreamScenario) -> Dict:
    entity_id = f"entity_{random.randint(1, 80)}"
    region = random.choice(["us-east", "us-west", "eu", "apac"])
    value = np.random.normal(loc=100, scale=15)
    event = {"event_id": event_id, "entity_id": entity_id, "region": region, "value": float(value), "ts": ts}

    if random.random() < scenario.corruption_prob:
        event["value"] = float(value * random.uniform(2.5, 5.0))

    if random.random() < scenario.schema_drift_prob:
        event.pop(random.choice(["region", "value"]))

    if random.random() < scenario.resource_stress_prob:
        event["resource_stress"] = 1
    return event


def synthetic_training_data(n: int = 5000) -> pd.DataFrame:
    rows: List[Dict] = []
    for _ in range(n):
        latency = np.random.uniform(5, 120)
        err = np.random.uniform(0.0, 0.15)
        drift = np.random.binomial(1, 0.06)
        anomaly = np.random.uniform(0, 1)
        pressure = np.random.uniform(0, 1)
        stress = np.random.binomial(1, 0.15)
        risk = 1 if (err > 0.09 or drift == 1 or anomaly > 0.78 or (pressure > 0.85 and stress == 1)) else 0
        rows.append(
            {
                "latency": latency,
                "error": err,
                "drift": drift,
                "anomaly": anomaly,
                "pressure": pressure,
                "stress": stress,
                "risk": risk,
            }
        )
    return pd.DataFrame(rows)
