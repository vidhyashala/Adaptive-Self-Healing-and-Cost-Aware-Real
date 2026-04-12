"""Dataset utilities for Q-SAGE training."""
from __future__ import annotations

import csv
import os
import random
from typing import Dict, List

SCENARIOS = ["normal", "skewed", "failure", "high_load"]
TEMPLATES = {
    "normal": "SELECT region, SUM(amount) FROM sales_{n} WHERE day >= '{d}' GROUP BY region",
    "skewed": "SELECT * FROM orders_{n} o JOIN users_{n} u ON o.uid=u.id JOIN items_{n} i ON i.id=o.item_id",
    "failure": "SELECT a.* FROM huge_a_{n} a JOIN huge_b_{n} b ON a.k=b.k WHERE b.status='x' AND a.ts > '{d}'",
    "high_load": "SELECT user_id, COUNT(*) FROM clicks_{n} WHERE ts > '{d}' GROUP BY user_id",
}


def generate_huge_csv(path: str, rows: int = 25000, seed: int = 19) -> str:
    """Generate a large synthetic training CSV for offline experimentation."""
    random.seed(seed)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "query_id",
                "sql",
                "scenario",
                "cpu",
                "mem",
                "io",
                "skew",
                "joins",
                "observed_latency",
                "observed_cost",
                "failed",
            ]
        )
        for i in range(rows):
            scenario = random.choice(SCENARIOS)
            day = f"2026-03-{(i % 28) + 1:02d}"
            sql = TEMPLATES[scenario].format(n=i % 97, d=day)
            cpu = round(random.uniform(0.2, 0.98), 4)
            mem = round(random.uniform(0.2, 0.98), 4)
            io = round(random.uniform(0.1, 0.95), 4)
            skew = round(random.uniform(0.05, 0.95 if scenario == "skewed" else 0.6), 4)
            joins = sql.lower().count("join")
            latency = round(65 + cpu * 120 + skew * 40 + joins * 8 + random.uniform(-8, 10), 4)
            cost = round(35 + mem * 90 + io * 45 + joins * 6 + random.uniform(-6, 8), 4)
            failed = 1 if random.random() < (0.35 if scenario == "failure" else 0.06 + skew * 0.1) else 0
            w.writerow([f"q_{i:06d}", sql, scenario, cpu, mem, io, skew, joins, latency, cost, failed])
    return path


def load_training_rows(path: str, limit: int | None = None) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, r in enumerate(reader):
            rows.append(r)
            if limit is not None and i + 1 >= limit:
                break
    return rows
