# Adaptive Self-Healing and Cost-Aware Real-Time Data Pipeline Framework on Google Cloud

A research-grade, modular framework for real-time ingestion, adaptive routing, self-healing control, schema evolution, anomaly-aware routing, and cost optimization on Google Cloud.

## Research novelty (Q1-oriented contributions)

1. **Adaptive Routing Engine (ARE)**: Hybrid policy (rule-based + contextual bandit style reward updates) routes events into `fast` vs `batch` lanes using priority, backlog, anomaly score, and budget pressure.
2. **Self-Healing Pipeline Controller (SHPC)**: Closed-loop controller that watches metrics (Pub/Sub backlog, Dataflow lag, error rates), triggers remediation (drain/restart, route override, alerting), and records interventions.
3. **Intelligent Schema Evolution Engine (ISEE)**: Runtime schema diffing + compatibility layer with BigQuery patch updates and schema version registry.
4. **AI Anomaly Detection Layer (A2DL)**: Vertex AI endpoint integration with local fallback model for resilient anomaly scoring.
5. **Cost-Aware Optimization Engine (COE)**: Monitors Dataflow and BigQuery spend/throughput KPIs and updates routing pressure and buffering policy in near real-time.
6. **Smart Buffering Mechanism (SBM)**: Adaptive micro-batching in-stream to reduce BigQuery streaming cost at high load while retaining low latency for critical events.

## End-to-end architecture

```mermaid
flowchart LR
  P[Producers IoT/Fin/Logs] --> T0[(Pub/Sub ingest.raw)]
  T0 --> DF[Dataflow Streaming Pipeline]
  DF -->|fast lane| T1[(Pub/Sub lane.fast)]
  DF -->|batch lane| T2[(Pub/Sub lane.batch)]
  DF -->|dlq| GCS[(Cloud Storage DLQ)]

  T1 --> BQ1[(BigQuery realtime_events)]
  T2 --> BQ2[(BigQuery buffered_events)]

  DF --> AG[Anomaly Gateway (Cloud Run)]
  AG --> VA[Vertex AI Endpoint]
  AG --> DF

  MON[Cloud Monitoring + Logs] --> SH[Self-Healing Controller]
  MON --> CO[Cost Optimizer]
  SH --> DF
  SH --> T1
  SH --> T2
  CO --> CFG[(Runtime Config in Firestore/Secret)]
  CFG --> DF

  SCH[Schema Evolution Service] --> BQ1
  SCH --> BQ2
  DF --> SCH

  BQ1 --> DASH[Looker Studio / SQL Dashboards]
  BQ2 --> DASH
```

## Microservices

- `self_healing_controller`: monitoring control loop + remediation hooks.
- `schema_evolution_service`: schema diff, patch, and registry write.
- `cost_optimizer_service`: pricing-aware control signal generation.
- `anomaly_gateway_service`: Vertex AI scoring and routing signal.

## Folder structure

```
.
├── src/
│   ├── common/
│   ├── producer/
│   ├── dataflow/
│   ├── services/
│   └── ml/
├── terraform/
├── dashboards/
├── scripts/
├── data/samples/
└── docs/
```

## Quick start

1. **Prerequisites**
   - Python 3.10+
   - `gcloud`, `bq`, `terraform`
   - GCP project with billing enabled
2. **Bootstrap**
   ```bash
   ./scripts/bootstrap.sh <PROJECT_ID> us-central1
   ```
3. **Provision infrastructure**
   ```bash
   cd terraform
   terraform init
   terraform apply -var="project_id=<PROJECT_ID>" -var="region=us-central1"
   ```
4. **Train anomaly model + upload artifact**
   ```bash
   python src/ml/train_anomaly_model.py --output model.joblib
   ```
5. **Build and deploy services**
   ```bash
   ./scripts/deploy_services.sh <PROJECT_ID> us-central1
   ```
6. **Run Dataflow job**
   ```bash
   python src/dataflow/main.py \
     --project=<PROJECT_ID> \
     --region=us-central1 \
     --runner=DataflowRunner \
     --temp_location=gs://<BUCKET>/tmp \
     --staging_location=gs://<BUCKET>/staging \
     --input_subscription=projects/<PROJECT_ID>/subscriptions/ingest-sub
   ```
7. **Start load simulation**
   ```bash
   python src/producer/producer.py --project <PROJECT_ID> --topic ingest-raw --mode mixed
   ```

## Experimental setup

- **High traffic**: run producer with `--qps 2000` for stress phase.
- **Schema drift**: enable `--schema_drift_prob 0.2` in producer.
- **Fault injection**: set env `INJECT_TRANSFORM_FAILURE=true` in Dataflow workers.
- Measure using SQL in `dashboards/queries.sql`.

## Research evaluation metrics

- Throughput events/s
- End-to-end latency (publish_ts to bq_ingest_ts)
- Cost/event (BQ + Dataflow)
- Error rate + auto-recovery MTTR

## Comparison with traditional pipelines

Traditional fixed-route streaming pipelines lack policy adaptation under variable cost and load. This framework introduces runtime policy feedback from anomaly and cost engines, plus automated schema management and self-healing loops to reduce operational burden and improve resilience.

## Limitations and future work

- Bandit policy is lightweight and not full deep RL.
- Cost model approximates pricing; monthly billing export integration is recommended for production precision.
- Future work: multi-region federated control plane, formal SLO-aware control proofs, and online continual learning.

