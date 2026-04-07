# Adaptive Self-Healing and Cost-Aware Real-Time Data Pipeline Framework on Google Cloud using Pub/Sub and BigQuery

Production-grade and research-oriented framework for adaptive streaming analytics with reproducible benchmarking.

## 1) Architecture

### 1.1 Components
- **Ingestion layer**: Pub/Sub (`ingest-raw`) or Kafka-compatible adapter.
- **Adaptive Routing Engine**: hybrid contextual policy + epsilon-greedy multi-armed bandit.
- **Processing lanes**:
  - `high_performance` (low latency, higher cost)
  - `low_cost` (batch-friendly, lower cost)
  - `fallback` (resilience lane)
- **Anomaly Detection Layer**: hybrid statistical + ML (z-score + IsolationForest), Vertex AI-compatible gateway.
- **Self-Healing Controller**: backlog/failure/latency based action loop.
- **Cost Optimization Engine**: computes cost pressure and route override signals.
- **Observability module**: event-level metrics, summary KPIs, resilience analytics.

### 1.2 End-to-end control/data flow
```mermaid
flowchart LR
  P[Producer / Dataset Replayer] --> PS[(Pub/Sub ingest-raw)]
  PS --> DF[Beam/Dataflow Stream Job]
  DF --> AR[Adaptive Routing Engine]
  AR --> HP[High Performance Lane]
  AR --> LC[Low Cost Lane]
  AR --> FB[Fallback Lane]
  HP --> BQ1[(BigQuery realtime_events)]
  LC --> BQ2[(BigQuery buffered_events)]
  FB --> BQ3[(BigQuery fallback_events)]

  DF --> AD[Anomaly Layer]
  AD --> VAI[Vertex AI endpoint / local model]

  MON[Cloud Monitoring + MetricsStore] --> SH[Self-Healing Controller]
  MON --> CO[Cost Optimizer]
  SH --> AR
  CO --> AR

  SCH[Schema Evolution Service] --> BQ1
  SCH --> BQ2
  SCH --> BQ3
```

---

## 2) Research innovations

1. **Adaptive Routing with explicit reward**  
   \(reward = - (\alpha * cost + \beta * latency + \gamma * failure\_rate)\) implemented in bandit updates.
2. **Closed-loop self-healing rerouting** from health state (`backlog`, `failure_rate`, `p95_latency`).
3. **Hybrid anomaly detector** combining robust statistical detector and ML detector.
4. **Cost-aware decisioning** that biases toward low-cost lane under budget pressure.
5. **Reproducible experimental framework** with baseline + ablations + fault/burst simulation.

---

## 3) Repository layout

```
.
├── src/
│   ├── common/               # routing + config
│   ├── dataflow/             # Beam streaming pipeline
│   ├── producer/             # synthetic Pub/Sub producer
│   ├── services/             # Cloud Run microservices
│   ├── anomaly/              # hybrid anomaly detector
│   ├── pipeline/             # lane execution + self-healing logic
│   ├── observability/        # metrics store
│   ├── experiments/          # datasets + benchmarking runner
│   └── ml/                   # anomaly model training
├── terraform/                # GCP infrastructure
├── dashboards/               # BigQuery SQL dashboards
├── data/                     # sample NAB / Yahoo data
└── scripts/                  # setup + deployment scripts
```

---

## 4) Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional GCP bootstrap:
```bash
./scripts/bootstrap.sh <PROJECT_ID> us-central1
```

---

## 5) Infrastructure deployment (Terraform)

```bash
cd terraform
terraform init
terraform apply -var="project_id=<PROJECT_ID>" -var="region=us-central1"
```

---

## 6) Run streaming pipeline

```bash
python src/dataflow/main.py \
  --project=<PROJECT_ID> \
  --region=us-central1 \
  --runner=DataflowRunner \
  --temp_location=gs://<BUCKET>/tmp \
  --staging_location=gs://<BUCKET>/staging \
  --input_subscription=projects/<PROJECT_ID>/subscriptions/ingest-sub
```

Start producer:
```bash
python src/producer/producer.py --project <PROJECT_ID> --topic ingest-raw --qps 500 --duration_sec 300 --schema_drift_prob 0.1
```

---

## 7) Reproducible research experiments

### 7.1 Strategies
- `baseline_static`: static high-performance routing
- `ablation_no_routing`: fixed fallback lane
- `ablation_no_self_healing`: adaptive routing without self-healing interventions
- `adaptive_full`: full system

### 7.2 Scenarios
- `normal`
- `burst`
- `failure_injection`

### 7.3 Execute benchmark
```bash
python -m src.experiments.run_experiments \
  --config src/experiments/config/default.yaml \
  --dataset data/nab/nab_example.csv \
  --output_dir src/experiments/results
```

### 7.4 Outputs
- `event_metrics.csv`: per-event metrics/logs
- `summary_metrics.csv|json`: KPI summary
- `cost_vs_latency.png`: Pareto-style tradeoff
- `resilience.png`: failure-rate and throughput across scenarios

---

## 8) Metrics captured
- latency p50/p95/p99
- throughput
- cost per event
- failure rate
- anomaly detection F1
- anomaly detection ROC-AUC

---

## 9) Dataset integration
- **NAB** and **Yahoo-like** CSV loaders in `src/experiments/datasets.py`.
- Can replay real benchmark traces or synthetic streams.

---

## 10) Limitations and next steps
- IsolationForest is used for lightweight reproducibility; LSTM extension is planned.
- Cost model currently uses event-level approximation; can be connected to billing export tables.
- Future work: contextual Thompson Sampling, multi-region policy federation, and online continual learning.
