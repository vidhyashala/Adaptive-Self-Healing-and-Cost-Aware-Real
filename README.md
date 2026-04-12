# Q-SAGE: Query Self-Aware Generative Execution Engine for Cloud Data Warehouses

Q-SAGE is an invention-style prototype that treats query execution as a **self-evolving cybernetic loop**:

1. Encode query + runtime state into semantic state vectors.
2. Persist query identity and risk in a Query Consciousness Module (QCM).
3. Represent transitions in an Execution Memory Graph (EMG++).
4. Predict instability via the Predictive Failure Engine (PFE).
5. Generate non-template execution plans in the Generative Plan Synthesizer (GPS).
6. Mutate a live execution path in the Live Query Mutation Engine (LQME).
7. Optimize utility over latency/cost/stability/adaptability.

## Modules

- `query_encoder.py`
- `qcm.py`
- `emg_graph.py`
- `failure_predictor.py`
- `generative_planner.py`
- `mutation_engine.py`
- `execution_simulator.py`
- `trainer.py`

## Dataset + Training Files

- `dataset_loader.py` (dataset generation/loading utilities)
- `build_training_dataset.py` (creates the large CSV training dataset)
- `training_pipeline.py` (dataset-driven training loop)
- `data/huge_query_dataset.csv` (large synthetic dataset; 25,000 rows)

Generate dataset:

```bash
python3 build_training_dataset.py
```

Train from dataset:

```bash
python3 training_pipeline.py
```

## Visual Artifacts (binary files are not committed)

Binary PNGs are intentionally **not stored in git** for compatibility with environments that reject binary blobs.
Generate them locally when needed:

```bash
python3 generate_artifacts.py
```

This writes:

- `artifacts/learning_behavior.png`
- `artifacts/query_evolution_paths.png`
- `artifacts/failure_prediction_accuracy.png`
- `artifacts/architecture_diagram.png`

## Run Core Simulation

```bash
python3 trainer.py
```

## Evaluation baselines

- Static optimizer
- RL optimizer surrogate
- Random strategy

Metrics:

- Latency
- Cost
- Failure rate
- Adaptability score
