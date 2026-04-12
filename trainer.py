"""Q-SAGE orchestration, simulation, evaluation, and visualization."""
from __future__ import annotations

import os
from collections import defaultdict
from typing import Dict, List

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from emg_graph import ExecutionMemoryGraph
from execution_simulator import ExecutionSimulator, scenario_queries
from failure_predictor import PredictiveFailureEngine
from generative_planner import GenerativePlanSynthesizer
from mutation_engine import LiveQueryMutationEngine
from qcm import QueryConsciousnessModule
from query_encoder import QueryEncoder


class MultiObjectiveOptimizer:
    """Balances latency, cost, and stability at every step."""

    def score(self, latency: float, cost: float, failure_prob: float, adaptability: float) -> float:
        return -0.45 * latency - 0.35 * cost - 100 * failure_prob + 25 * adaptability


class Q_SAGE_System:
    def __init__(self):
        self.encoder = QueryEncoder()
        self.qcm = QueryConsciousnessModule()
        self.emg = ExecutionMemoryGraph()
        self.pfe = PredictiveFailureEngine()
        self.gps = GenerativePlanSynthesizer()
        self.lqme = LiveQueryMutationEngine()
        self.optimizer = MultiObjectiveOptimizer()
        self.sim = ExecutionSimulator()

    def run_epoch(self, epoch: int, baselines: List[str]) -> Dict[str, List[Dict[str, float]]]:
        data = defaultdict(list)

        for item in scenario_queries():
            qid = item["id"]
            scenario = item["scenario"]
            features = {
                "cpu": np.random.uniform(0.2, 0.95),
                "mem": np.random.uniform(0.2, 0.95),
                "io": np.random.uniform(0.2, 0.95),
                "skew": 0.8 if scenario == "skewed" else np.random.uniform(0.05, 0.5),
                "joins": item["sql"].lower().count("join"),
            }
            encoded = self.encoder.encode(item["sql"], features)
            mem = self.qcm.get_or_create(qid)
            context = {
                "latency": mem.avg_latency or 100.0,
                "cost": mem.avg_cost or 60.0,
                "risk": mem.risk_profile,
                "skew": features["skew"],
                "load": features["cpu"],
                "cpu": features["cpu"],
                "mem": features["mem"],
            }

            forecast = self.pfe(encoded.embedding, context)
            plan = self.gps.generate(encoded.embedding, context, steps=6)
            mutation = self.lqme.choose_action(
                forecast={
                    "latency_spike": forecast.latency_spike,
                    "failure_prob": forecast.failure_prob,
                    "cost_explosion": forecast.cost_explosion,
                },
                plan_ops=plan.operations,
                state=context,
            )

            q_sage_result = self.sim.run("q_sage", scenario, mutation.action)
            mo_score = self.optimizer.score(
                latency=q_sage_result.latency,
                cost=q_sage_result.cost,
                failure_prob=float(q_sage_result.failed),
                adaptability=q_sage_result.adaptability,
            )
            self.qcm.update(qid, q_sage_result.latency, q_sage_result.cost, q_sage_result.failed, mutation.action)

            state_a = f"{qid}_e{epoch}_init"
            state_b = f"{qid}_e{epoch}_mut"
            self.emg.add_state(state_a, {"risk": context["risk"], "scenario": scenario})
            self.emg.add_state(state_b, {"risk": self.qcm.get_or_create(qid).risk_profile, "scenario": scenario})
            self.emg.add_transition(state_a, state_b, mutation.action, mo_score)

            data["q_sage"].append(
                {
                    "latency": q_sage_result.latency,
                    "cost": q_sage_result.cost,
                    "failed": float(q_sage_result.failed),
                    "adaptability": q_sage_result.adaptability,
                }
            )

            for b in baselines:
                res = self.sim.run(b, scenario, "dynamic_predicate_pushdown")
                data[b].append(
                    {
                        "latency": res.latency,
                        "cost": res.cost,
                        "failed": float(res.failed),
                        "adaptability": res.adaptability,
                    }
                )

        return data


def aggregate(metrics: Dict[str, List[Dict[str, float]]]) -> Dict[str, Dict[str, float]]:
    out = {}
    for method, rows in metrics.items():
        out[method] = {
            "latency": float(np.mean([r["latency"] for r in rows])),
            "cost": float(np.mean([r["cost"] for r in rows])),
            "failure_rate": float(np.mean([r["failed"] for r in rows])),
            "adaptability": float(np.mean([r["adaptability"] for r in rows])),
        }
    return out


def draw_learning_curve(history: Dict[str, List[float]], outdir: str):
    plt.figure(figsize=(8, 5))
    for name, vals in history.items():
        plt.plot(vals, label=name)
    plt.title("Q-SAGE Learning Behavior (higher is better)")
    plt.xlabel("Epoch")
    plt.ylabel("Composite utility")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "learning_behavior.png"), dpi=160)
    plt.close()


def draw_emg(emg: ExecutionMemoryGraph, outdir: str):
    plt.figure(figsize=(10, 7))
    g = emg.graph
    pos = nx.spring_layout(g, seed=2, k=0.7)
    nx.draw_networkx_nodes(g, pos, node_size=400, node_color="#9ad0f5")
    nx.draw_networkx_edges(g, pos, arrows=True, edge_color="#666")
    nx.draw_networkx_labels(g, pos, font_size=7)
    edge_labels = {(u, v): d["action"] for u, v, d in g.edges(data=True)}
    nx.draw_networkx_edge_labels(g, pos, edge_labels=edge_labels, font_size=6)
    plt.title("EMG++ Query Evolution Paths")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "query_evolution_paths.png"), dpi=180)
    plt.close()


def draw_failure_accuracy(y_true: List[float], y_pred: List[float], outdir: str):
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.75)
    plt.plot([0, 1], [0, 1], linestyle="--", color="red")
    plt.title("Failure Prediction Accuracy")
    plt.xlabel("Observed failure indicator")
    plt.ylabel("Predicted failure probability")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "failure_prediction_accuracy.png"), dpi=160)
    plt.close()


def draw_architecture(outdir: str):
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.axis("off")
    blocks = [
        (0.05, 0.55, 0.18, 0.25, "Query Encoder"),
        (0.28, 0.55, 0.18, 0.25, "QCM"),
        (0.51, 0.55, 0.18, 0.25, "PFE + GPS"),
        (0.74, 0.55, 0.2, 0.25, "LQME"),
        (0.28, 0.15, 0.18, 0.25, "EMG++"),
        (0.51, 0.15, 0.18, 0.25, "Multi-Objective\nOptimizer"),
        (0.74, 0.15, 0.2, 0.25, "Execution\nSimulator"),
    ]
    for x, y, w, h, label in blocks:
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=True, color="#dceffd", ec="#3f6c8c"))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=10)

    arrows = [
        ((0.23, 0.67), (0.28, 0.67)),
        ((0.46, 0.67), (0.51, 0.67)),
        ((0.69, 0.67), (0.74, 0.67)),
        ((0.84, 0.55), (0.84, 0.40)),
        ((0.74, 0.275), (0.69, 0.275)),
        ((0.51, 0.275), (0.46, 0.275)),
        ((0.37, 0.40), (0.37, 0.55)),
    ]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", lw=1.8, color="#1f4c6d"))

    ax.set_title("Q-SAGE Architecture: Self-Aware Generative Execution Engine", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "architecture_diagram.png"), dpi=170)
    plt.close()


def main():
    os.makedirs("artifacts", exist_ok=True)
    system = Q_SAGE_System()
    baselines = ["static", "rl", "random"]

    utility_history = defaultdict(list)
    y_true, y_pred = [], []
    final_metrics = None

    for epoch in range(1, 21):
        metrics = system.run_epoch(epoch, baselines=baselines)
        agg = aggregate(metrics)
        final_metrics = agg
        for method, vals in agg.items():
            utility = -0.45 * vals["latency"] - 0.35 * vals["cost"] - 100 * vals["failure_rate"] + 25 * vals["adaptability"]
            utility_history[method].append(utility)

        for item in scenario_queries():
            mem = system.qcm.get_or_create(item["id"])
            y_true.append(mem.failure_rate)
            y_pred.append(mem.risk_profile)

    draw_learning_curve(utility_history, "artifacts")
    draw_emg(system.emg, "artifacts")
    draw_failure_accuracy(y_true, y_pred, "artifacts")
    draw_architecture("artifacts")

    print("=== Final Evaluation (lower is better for latency/cost/failure) ===")
    for method, vals in final_metrics.items():
        print(
            f"{method:8s} latency={vals['latency']:.2f} cost={vals['cost']:.2f} "
            f"failure={vals['failure_rate']:.3f} adaptability={vals['adaptability']:.3f}"
        )


if __name__ == "__main__":
    main()
