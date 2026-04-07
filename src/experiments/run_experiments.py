from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict
from statistics import mean
try:
    import yaml
except Exception:
    yaml = None

from src.anomaly.hybrid_detector import HybridAnomalyDetector
from src.common.routing import AdaptiveRoutingEngine, RewardWeights, RoutingContext
from src.observability.metrics import EventMetric, MetricsStore
from src.pipeline.processing import PipelineExecutor
from src.pipeline.self_healing import HealthState, SelfHealingController
from src.experiments.synthetic_stream import generate_stream
from src.experiments.datasets import load_dataset


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    vals = sorted(values)
    idx = int(round((p / 100.0) * (len(vals) - 1)))
    return float(vals[idx])


def f1_binary(y_true, y_pred) -> float:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0


def roc_auc_binary(y_true, y_score) -> float:
    pos = [s for t, s in zip(y_true, y_score) if t == 1]
    neg = [s for t, s in zip(y_true, y_score) if t == 0]
    if not pos or not neg:
        return 0.5
    wins = 0
    ties = 0
    total = len(pos) * len(neg)
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1
            elif p == n:
                ties += 1
    return (wins + 0.5 * ties) / total


def strategy_lane(strategy: str, router: AdaptiveRoutingEngine, ctx: RoutingContext) -> str:
    if strategy == "baseline_static":
        return "high_performance"
    if strategy == "ablation_no_routing":
        return "fallback"
    return router.decide_lane(ctx)


def run_strategy(strategy: str, scenarios, n_events: int, weights: RewardWeights):
    detector = HybridAnomalyDetector()
    router = AdaptiveRoutingEngine()
    executor = PipelineExecutor()
    healer = SelfHealingController()
    store = MetricsStore()

    for scenario in scenarios:
        lat_hist = []
        fail_hist = []
        for e in generate_stream(n_events, scenario):
            anomaly_score = detector.score(e["value"])
            ctx = RoutingContext(
                priority=e["priority"],
                backlog=e["backlog"],
                anomaly_score=anomaly_score,
                est_cost_pressure=min(1.0, e["backlog"] / 60_000),
            )

            lane = strategy_lane(strategy, router, ctx)
            if strategy != "ablation_no_self_healing":
                action = healer.action(
                    HealthState(
                        backlog=e["backlog"],
                        failure_rate=mean(fail_hist[-100:]) if fail_hist else 0.0,
                        p95_latency_ms=percentile(lat_hist[-200:], 95) if len(lat_hist) >= 20 else 0.0,
                    )
                )
                if action == "reroute_to_fallback":
                    lane = "fallback"
                elif action == "prefer_low_cost":
                    lane = "low_cost"
                elif action == "prefer_high_performance":
                    lane = "high_performance"

            result = executor.execute(lane, e["load_factor"], e["failure_injection"])
            lat_hist.append(result.latency_ms)
            fail_hist.append(1 if result.failed else 0)

            pred_anomaly = 1 if anomaly_score > 0.7 else 0
            if strategy != "ablation_no_routing":
                reward = router.compute_reward(
                    cost=result.cost_usd * 1e5,
                    latency=result.latency_ms / 100.0,
                    failure_rate=1.0 if result.failed else 0.0,
                    w=weights,
                )
                router.update_reward(result.lane, reward)

            store.add(
                EventMetric(
                    scenario=scenario,
                    strategy=strategy,
                    lane=result.lane,
                    latency_ms=result.latency_ms,
                    cost_usd=result.cost_usd,
                    failed=1 if result.failed else 0,
                    is_anomaly=e["is_anomaly"],
                    pred_anomaly=pred_anomaly,
                )
            )
    return store


def write_csv(rows: list[dict], path: Path):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="src/experiments/config/default.yaml")
    ap.add_argument("--dataset", default="")
    ap.add_argument("--output_dir", default="src/experiments/results")
    args = ap.parse_args()

    text = Path(args.config).read_text()
    if yaml is not None:
        cfg = yaml.safe_load(text)
    else:
        # minimal fallback for the shipped config format
        cfg = {"n_events_per_scenario": 3000, "scenarios": ["normal", "burst", "failure_injection"], "strategies": ["baseline_static", "ablation_no_routing", "ablation_no_self_healing", "adaptive_full"], "reward_weights": {"alpha": 1.2, "beta": 0.9, "gamma": 1.5}}
    scenarios = cfg["scenarios"]
    strategies = cfg["strategies"]
    n_events = int(cfg["n_events_per_scenario"])
    weights = RewardWeights(**cfg["reward_weights"])

    if args.dataset:
        values, labels = load_dataset(args.dataset)
        print(f"Loaded dataset rows={len(values)} anomalies={sum(labels)} from {args.dataset}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    summary_rows = []
    for strategy in strategies:
        store = run_strategy(strategy, scenarios, n_events, weights)
        rows = store.as_dicts()
        all_rows.extend(rows)

        y_true = [r["is_anomaly"] for r in rows]
        y_pred = [r["pred_anomaly"] for r in rows]
        f1 = f1_binary(y_true, y_pred)
        roc = roc_auc_binary(y_true, y_pred)

        summary = store.summary()
        summary.update({"strategy": strategy, "f1": float(f1), "roc_auc": float(roc)})
        summary_rows.append(summary)

    write_csv(all_rows, output_dir / "event_metrics.csv")
    write_csv(summary_rows, output_dir / "summary_metrics.csv")

    with open(output_dir / "summary_metrics.json", "w") as f:
        json.dump(summary_rows, f, indent=2)

    plot_tradeoff(summary_rows, output_dir)
    plot_resilience(all_rows, output_dir)
    print(f"Wrote outputs to {output_dir}")


def plot_tradeoff(summary_rows: list[dict], output_dir: Path):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        (output_dir / "cost_vs_latency.txt").write_text("matplotlib unavailable; inspect summary_metrics.csv")
        return

    plt.figure(figsize=(8, 5))
    x = [r["cost_per_event"] for r in summary_rows]
    y = [r["latency_p95"] for r in summary_rows]
    labels = [r["strategy"] for r in summary_rows]
    plt.scatter(x, y, s=80)
    for i, label in enumerate(labels):
        plt.annotate(label, (x[i], y[i]))
    plt.xlabel("Cost per event (USD)")
    plt.ylabel("Latency p95 (ms)")
    plt.title("Cost vs Latency Tradeoff")
    plt.tight_layout()
    plt.savefig(output_dir / "cost_vs_latency.png", dpi=160)
    plt.close()


def plot_resilience(rows: list[dict], output_dir: Path):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        (output_dir / "resilience.txt").write_text("matplotlib unavailable; inspect event_metrics.csv")
        return

    agg = defaultdict(lambda: {"failed": [], "count": 0})
    for r in rows:
        key = (r["scenario"], r["strategy"])
        agg[key]["failed"].append(r["failed"])
        agg[key]["count"] += 1

    scenario_values = defaultdict(list)
    for (scenario, strategy), v in agg.items():
        scenario_values[scenario].append((strategy, mean(v["failed"]), v["count"] / 60.0))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for scenario, entries in scenario_values.items():
        entries = sorted(entries, key=lambda x: x[0])
        ax[0].plot([e[0] for e in entries], [e[1] for e in entries], marker="o", label=scenario)
        ax[1].plot([e[0] for e in entries], [e[2] for e in entries], marker="o", label=scenario)

    ax[0].set_title("Resilience (Failure Rate)")
    ax[0].tick_params(axis="x", rotation=25)
    ax[0].legend()
    ax[1].set_title("Throughput")
    ax[1].tick_params(axis="x", rotation=25)
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(output_dir / "resilience.png", dpi=160)
    plt.close()


if __name__ == "__main__":
    main()
