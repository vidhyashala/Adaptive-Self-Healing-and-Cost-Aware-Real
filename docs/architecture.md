# Adaptive Control Loop

## Reward function
`reward = - (alpha * cost + beta * latency + gamma * failure_rate)`

## Runtime loop
1. Collect telemetry from Dataflow and BigQuery.
2. Estimate cost pressure and backlog pressure.
3. Score anomaly probability using hybrid detector.
4. Routing engine chooses lane with contextual rule + epsilon-greedy bandit.
5. Self-healing controller overrides lane on degraded health.
6. Schema evolution endpoint patches additive schema changes.
7. Observability emits per-event + summary metrics for benchmarks.
