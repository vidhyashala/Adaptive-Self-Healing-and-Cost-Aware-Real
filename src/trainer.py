"""Train/evaluate MARL query optimizer and generate experiment artifacts."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import List

import numpy as np
import torch

from agents import MARLCoordinator, StepRecord
from environment import QueryWorkload, WarehouseOptimizationEnv
from optimizer import greedy_policy, random_policy, rule_based_policy


def load_workload_from_csv(path: str = "data/workload_train.csv", limit: int | None = None) -> List[QueryWorkload]:
    rows: List[QueryWorkload] = []
    p = Path(path)
    if not p.exists():
        return rows

    with p.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, r in enumerate(reader):
            rows.append(
                QueryWorkload(
                    sql=r["sql"],
                    table_stats={
                        "scan_gb": float(r["scan_gb"]),
                        "skew": float(r["skew"]),
                    },
                    trace_stats={
                        "slot_usage": float(r["slot_usage"]),
                        "latency_mean": float(r["latency_mean"]),
                        "latency_std": float(r["latency_std"]),
                        "historical_skew": float(r["historical_skew"]),
                    },
                )
            )
            if limit is not None and idx + 1 >= limit:
                break
    return rows


def build_synthetic_workload(n: int = 220, seed: int = 5) -> List[QueryWorkload]:
    rng = np.random.default_rng(seed)
    templates = [
        "SELECT c_id, SUM(amount) FROM sales JOIN customer ON sales.c_id=customer.id WHERE region='US' AND amount>{thr} GROUP BY c_id",
        "SELECT p_id, COUNT(*) FROM clicks JOIN page ON clicks.p_id=page.id JOIN user ON clicks.u_id=user.id WHERE device='mobile' AND ts>'2025-01-01' GROUP BY p_id",
        "SELECT order_id FROM orders WHERE status='OPEN' AND priority>{thr}",
        "SELECT country, AVG(latency) FROM events JOIN geo ON events.g_id=geo.id WHERE event_type='checkout' GROUP BY country",
    ]
    out = []
    for i in range(n):
        sql = templates[i % len(templates)].format(thr=int(rng.integers(10, 800)))
        table_stats = {
            "scan_gb": float(rng.uniform(2, 55)),
            "skew": float(rng.uniform(0.05, 0.85)),
        }
        trace_stats = {
            "slot_usage": float(rng.integers(80, 440)),
            "latency_mean": float(rng.uniform(4, 26)),
            "latency_std": float(rng.uniform(0.1, 1.8)),
            "historical_skew": float(rng.uniform(0.04, 0.75)),
        }
        out.append(QueryWorkload(sql=sql, table_stats=table_stats, trace_stats=trace_stats))
    return out


def evaluate_policy(env: WarehouseOptimizationEnv, policy_name: str, episodes: int = 120, agent=None):
    stats = {"latency": [], "cost": [], "utilization": [], "reward": []}
    for _ in range(episodes):
        s = env.reset()
        if policy_name == "marl":
            action, _, _, _ = agent.act(s, eps=0.0)
        elif policy_name == "rule":
            action = rule_based_policy(s)
        elif policy_name == "greedy":
            action = greedy_policy(s)
        else:
            action = random_policy(env.action_dims)
        _, r, _, info = env.step(action)
        for k in ["latency", "cost", "utilization"]:
            stats[k].append(info[k])
        stats["reward"].append(r)
    return {k: float(np.mean(v)) for k, v in stats.items()}


def run_experiment(epochs: int = 70, steps_per_epoch: int = 40, out_dir: str = "outputs", dataset_path: str = "data/workload_train.csv"):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    workloads = load_workload_from_csv(dataset_path)
    if not workloads:
        workloads = build_synthetic_workload()

    env = WarehouseOptimizationEnv(workloads)
    agent = MARLCoordinator(env.state_dim, env.action_dims)

    history = {"epoch": [], "reward": [], "loss": [], "latency": [], "cost": [], "dataset_size": len(workloads)}

    global_step = 0
    for epoch in range(epochs):
        ep_rewards, ep_losses, ep_latency, ep_cost = [], [], [], []
        for _ in range(steps_per_epoch):
            s = env.reset()
            eps = max(0.04, 0.35 * (1 - global_step / (epochs * steps_per_epoch)))
            action, logits, qvals, emg = agent.act(s, eps=eps)
            _, r, _, info = env.step(action)
            rec = StepRecord(state=s, emg=emg, actions=action, logits=logits, qvals=qvals, reward=r)
            agent.store(rec, info["failed"])
            loss = agent.learn()

            ep_rewards.append(r)
            ep_losses.append(loss)
            ep_latency.append(info["latency"])
            ep_cost.append(info["cost"])
            global_step += 1

        if epoch % 5 == 0:
            agent.sync_targets()

        history["epoch"].append(epoch)
        history["reward"].append(float(np.mean(ep_rewards)))
        history["loss"].append(float(np.mean(ep_losses)))
        history["latency"].append(float(np.mean(ep_latency)))
        history["cost"].append(float(np.mean(ep_cost)))

    results = {
        "marl": evaluate_policy(env, "marl", agent=agent),
        "rule": evaluate_policy(env, "rule"),
        "greedy": evaluate_policy(env, "greedy"),
        "random": evaluate_policy(env, "random"),
    }

    with (out_path / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    with (out_path / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return history, results


if __name__ == "__main__":
    history, results = run_experiment()
    print("Training finished.")
    print(results)
