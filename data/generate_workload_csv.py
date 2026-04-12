"""Generate a large synthetic BigQuery-centric training dataset as CSV."""
from __future__ import annotations

import csv
import random
from pathlib import Path

TEMPLATES = [
    "SELECT c_id, SUM(amount) FROM sales JOIN customer ON sales.c_id=customer.id WHERE region='US' AND amount>{thr} GROUP BY c_id",
    "SELECT p_id, COUNT(*) FROM clicks JOIN page ON clicks.p_id=page.id JOIN user ON clicks.u_id=user.id WHERE device='mobile' AND ts>'2025-01-01' GROUP BY p_id",
    "SELECT order_id FROM orders WHERE status='OPEN' AND priority>{thr}",
    "SELECT country, AVG(latency) FROM events JOIN geo ON events.g_id=geo.id WHERE event_type='checkout' GROUP BY country",
    "SELECT product_id, SUM(price) FROM lineitem JOIN part ON lineitem.p_id=part.id JOIN supplier ON supplier.id=part.s_id WHERE ship_date>'2024-01-01' AND discount<{thr} GROUP BY product_id",
    "SELECT account_id, COUNT(*) FROM transactions WHERE amount>{thr} AND status='OK' GROUP BY account_id",
]


def generate(path: str = "data/workload_train.csv", rows: int = 25000, seed: int = 11) -> None:
    random.seed(seed)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "query_id",
                "sql",
                "scan_gb",
                "skew",
                "slot_usage",
                "latency_mean",
                "latency_std",
                "historical_skew",
                "query_family",
            ]
        )
        for i in range(rows):
            family = i % len(TEMPLATES)
            thr = random.randint(5, 900)
            sql = TEMPLATES[family].format(thr=thr)
            scan_gb = round(random.uniform(1.5, 80.0), 4)
            skew = round(random.uniform(0.01, 0.95), 4)
            slot_usage = random.randint(60, 500)
            latency_mean = round(random.uniform(2.5, 35.0), 4)
            latency_std = round(random.uniform(0.05, 3.5), 4)
            historical_skew = round(random.uniform(0.01, 0.9), 4)
            writer.writerow(
                [
                    f"Q{i:06d}",
                    sql,
                    scan_gb,
                    skew,
                    slot_usage,
                    latency_mean,
                    latency_std,
                    historical_skew,
                    family,
                ]
            )


if __name__ == "__main__":
    generate()
    print("Generated data/workload_train.csv")
