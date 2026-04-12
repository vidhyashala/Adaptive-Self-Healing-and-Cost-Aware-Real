from __future__ import annotations

import csv
import random
from pathlib import Path


def make_row() -> dict:
    latency = random.uniform(5, 160)
    error = random.uniform(0.0, 0.2)
    drift = 1 if random.random() < 0.08 else 0
    anomaly = random.random()
    pressure = random.random()
    stress = 1 if random.random() < 0.18 else 0
    burstiness = random.uniform(0, 1)
    route_instability = random.uniform(0, 1)
    risk = 1 if (error > 0.1 or drift == 1 or anomaly > 0.82 or (pressure > 0.85 and stress == 1) or route_instability > 0.9) else 0
    return {
        "latency": round(latency, 4),
        "error": round(error, 6),
        "drift": drift,
        "anomaly": round(anomaly, 6),
        "pressure": round(pressure, 6),
        "stress": stress,
        "burstiness": round(burstiness, 6),
        "route_instability": round(route_instability, 6),
        "risk": risk,
    }


def generate(path: Path, n: int = 20000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["latency", "error", "drift", "anomaly", "pressure", "stress", "burstiness", "route_instability", "risk"]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for _ in range(n):
            writer.writerow(make_row())


if __name__ == "__main__":
    out = Path("data/synapse_training_dataset.csv")
    generate(out, n=20000)
    print(f"wrote {out}")
