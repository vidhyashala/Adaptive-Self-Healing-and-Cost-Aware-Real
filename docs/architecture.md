# Control Loop Design

1. Collect telemetry from Cloud Monitoring and BigQuery (backlog, lag, cost, anomalies).
2. Self-healing controller evaluates thresholds and drift predicates.
3. Cost optimizer computes dynamic pressure and route override hints.
4. Routing engine in Dataflow updates lane choices using hybrid score.
5. Schema engine patches BigQuery schema when compatible additions are detected.
6. Alerts and interventions are logged for MTTR analysis.
