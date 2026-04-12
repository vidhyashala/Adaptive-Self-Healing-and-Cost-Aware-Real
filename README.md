# AURA-QO: Self-Optimizing Query Execution in Cloud Data Warehouses (BigQuery-Centric)

## Project Structure

```text
.
├── README.md
├── data/
│   ├── generate_workload_csv.py
│   └── workload_train.csv
├── paper/
│   └── research_paper_draft.md
├── src/
│   ├── agents.py
│   ├── environment.py
│   ├── execution_simulator.py
│   ├── optimizer.py
│   ├── query_encoder.py
│   ├── reward.py
│   ├── trainer.py
│   ├── visualize.py
│   └── generate_artifacts.py
├── outputs/
│   ├── history.json
│   └── results.json
└── figures/
    ├── ablation_study.png
    ├── architecture_diagram.png
    ├── cost_vs_epoch.png
    ├── latency_vs_epoch.png
    └── rl_vs_baselines.png
```

## Dataset
- Main training dataset: `data/workload_train.csv` (25,000 rows, ~4.3MB).
- Regenerate dataset:

```bash
python data/generate_workload_csv.py
```

## Training and Visualization

```bash
python src/trainer.py
python src/visualize.py
```

> `trainer.py` now loads `data/workload_train.csv` by default and falls back to synthetic generation only if the CSV is missing.

## Framework Name
**AURA-QO**: Adaptive Unified Reinforcement Architecture for Query Optimization.

### Novel elements
- Multi-Agent RL decomposition (planner/resource/feedback)
- Query DNA encoding
- Execution Memory Graph (EMG)
- Self-healing meta-adaptation with failure-aware penalties
- Multi-objective reward for latency/cost/utilization/energy/failure tradeoff

## Notes on Artifacts
- Figure PNGs are intentionally generated at runtime (not kept in source diff-friendly workflows).
- Generate reproducible figures/JSON without external plotting libs:

```bash
python src/generate_artifacts.py
```
