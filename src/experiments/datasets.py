from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Tuple


def load_nab_csv(path: str) -> Tuple[List[float], List[int]]:
    """Expected columns: timestamp,value,label(optional)."""
    values, labels = [], []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            values.append(float(row.get("value", 0.0)))
            labels.append(int(row.get("label", 0)))
    return values, labels


def load_yahoo_webscope_csv(path: str) -> Tuple[List[float], List[int]]:
    """Expected columns similar to Yahoo A1Benchmark: value,is_anomaly."""
    values, labels = [], []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            values.append(float(row.get("value", 0.0)))
            labels.append(int(row.get("is_anomaly", row.get("anomaly", 0))))
    return values, labels


def load_dataset(path: str) -> Tuple[List[float], List[int]]:
    p = Path(path)
    if "nab" in p.name.lower() or "nab" in str(p.parent).lower():
        return load_nab_csv(path)
    return load_yahoo_webscope_csv(path)
