# SYNAPSE-X++

**SYNAPSE-X++** (Self-Evolving Intelligent Streaming and Validation Framework for Zero-Downtime Cloud Systems) is a research-style architecture and implementation that unifies:

- Adaptive streaming pipeline optimization
- Predictive data validation
- Self-healing reconstruction
- Dynamic cost-latency optimization

## Modules

- `routing_engine.py` — ARE++ adaptive routing engine.
- `buffering_engine.py` — SBM++ smart adaptive buffering and backpressure management.
- `dna_encoder.py` — Validation DNA encoder.
- `stvg_graph.py` — Spatio-Temporal Validation Graph (STVG).
- `risk_predictor.py` — Predictive corruption engine (PyTorch).
- `rl_controller.py` — RL adaptive controller.
- `validation_engine.py` — real-time zero-downtime validation orchestration.
- `reconstruction_engine.py` — self-healing reconstruction.
- `cost_optimizer.py` — cost optimization engine.
- `stream_simulator.py` — synthetic stream with corruption, schema drift, resource stress.
- `trainer.py` — end-to-end orchestrator, evaluation, and graph generation.
- `train_from_dataset.py` — dedicated dataset-driven trainer for the corruption-risk model.
- `scripts/generate_dataset.py` — generator for large labeled training CSVs.
- `data/synapse_training_dataset.csv` — bundled large training dataset (20k rows).

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python trainer.py
python train_from_dataset.py --dataset data/synapse_training_dataset.csv --epochs 40
```

Artifacts are generated under `artifacts/`:

- `architecture_diagram.png`
- `latency_comparison.png`
- `cost_comparison.png`
- `accuracy_comparison.png`
- `downtime_comparison.png`
- `reconstruction_comparison.png`
- `synapse_metrics.csv`
- `summary.csv`

## Baselines Compared

- Traditional ETL validation
- Static streaming pipelines
- Sampling-based validation

Metrics include latency, cost, accuracy, downtime (near-zero target), and reconstruction success rate.
