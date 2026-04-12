"""Dataset-driven training pipeline for Q-SAGE (dependency-free).

Trains a small logistic risk model on the generated CSV dataset so the
repository includes a concrete, executable training workflow.
"""
from __future__ import annotations

import csv
import json
import math
import os
import random
from typing import Dict, List, Tuple


def _features(row: Dict[str, str]) -> List[float]:
    return [
        float(row["cpu"]),
        float(row["mem"]),
        float(row["io"]),
        float(row["skew"]),
        float(row["joins"]),
        float(row["observed_latency"]) / 250.0,
        float(row["observed_cost"]) / 180.0,
    ]


def _sigmoid(x: float) -> float:
    if x > 35:
        return 1.0
    if x < -35:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def load_rows(path: str) -> List[Dict[str, str]]:
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def split_data(rows: List[Dict[str, str]], seed: int = 42) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]]]:
    rnd = random.Random(seed)
    rows = rows[:]
    rnd.shuffle(rows)
    n = len(rows)
    n_train = int(n * 0.7)
    n_val = int(n * 0.15)
    return rows[:n_train], rows[n_train : n_train + n_val], rows[n_train + n_val :]


def train_logistic(train_rows: List[Dict[str, str]], val_rows: List[Dict[str, str]], epochs: int = 8, lr: float = 0.08):
    dim = len(_features(train_rows[0]))
    w = [0.0] * dim
    b = 0.0

    def evaluate(rows: List[Dict[str, str]]):
        loss = 0.0
        correct = 0
        for r in rows:
            x = _features(r)
            y = float(r["failed"])
            z = sum(wi * xi for wi, xi in zip(w, x)) + b
            p = _sigmoid(z)
            p = min(max(p, 1e-6), 1 - 1e-6)
            loss += -(y * math.log(p) + (1 - y) * math.log(1 - p))
            pred = 1.0 if p >= 0.5 else 0.0
            if pred == y:
                correct += 1
        return loss / max(1, len(rows)), correct / max(1, len(rows))

    history = []
    for epoch in range(epochs):
        random.shuffle(train_rows)
        for r in train_rows:
            x = _features(r)
            y = float(r["failed"])
            z = sum(wi * xi for wi, xi in zip(w, x)) + b
            p = _sigmoid(z)
            grad = p - y
            for i in range(dim):
                w[i] -= lr * grad * x[i]
            b -= lr * grad

        train_loss, train_acc = evaluate(train_rows)
        val_loss, val_acc = evaluate(val_rows)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "train_acc": train_acc, "val_loss": val_loss, "val_acc": val_acc})

    return {"weights": w, "bias": b, "history": history}


def run(dataset_path: str = "data/huge_query_dataset.csv"):
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Missing dataset: {dataset_path}. Run build_training_dataset.py first.")
    rows = load_rows(dataset_path)
    train_rows, val_rows, test_rows = split_data(rows)
    result = train_logistic(train_rows, val_rows)

    # test metrics
    w = result["weights"]
    b = result["bias"]
    correct = 0
    for r in test_rows:
        x = _features(r)
        y = float(r["failed"])
        p = _sigmoid(sum(wi * xi for wi, xi in zip(w, x)) + b)
        pred = 1.0 if p >= 0.5 else 0.0
        if pred == y:
            correct += 1
    test_acc = correct / max(1, len(test_rows))

    os.makedirs("artifacts", exist_ok=True)
    output = {
        "dataset_rows": len(rows),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "test_rows": len(test_rows),
        "test_accuracy": test_acc,
        "training_history": result["history"],
    }
    with open("artifacts/training_summary.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    return output


if __name__ == "__main__":
    summary = run()
    print(json.dumps(summary, indent=2))
