# Self-Optimizing Query Execution in Cloud Data Warehouses Using Reinforcement Learning: A BigQuery-Centric Approach

## Abstract
We propose **AURA-QO** (Adaptive Unified Reinforcement Architecture for Query Optimization), a novel multi-agent reinforcement learning framework for cloud data warehouses. AURA-QO targets a gap where existing optimizers (rule-based, cost-based, and learned) underperform under non-stationary workloads, skew shifts, and execution failures while ignoring carbon-aware cost-latency tradeoffs. Our method introduces three cooperative agents (planner, resource allocator, and feedback agent), a Query-DNA state encoding, an Execution Memory Graph (EMG), and a self-healing meta-adapter that performs online correction after drift/failure detection. In a BigQuery-like simulator over synthetic TPC-H-style workloads, AURA-QO improves latency, reduces cost, and increases utilization versus rule-based, greedy, and random baselines. The framework is modular and reproducible, with publication-ready metrics and ablation.

## 1. Introduction and Gap
### 1.1 Existing systems
- **BigQuery optimizer**: production-grade and robust, but primarily opaque and constrained by static planning assumptions under rapidly changing distributions.
- **Volcano/Cascades**: powerful search frameworks but dependent on explicit cost models and memoized transformation rules.
- **Learned optimizers (Neo, Bao, SkinnerDB)**: demonstrate gains, yet typically optimize narrower objectives (often latency), with limited cloud-native resource/cost/energy co-optimization.
- **RL approaches**: promising but often single-agent, with weak failure-aware feedback and minimal self-healing under drift.

### 1.2 Core limitations
1. Static or slowly updated cost assumptions.
2. Insufficient adaptation to data skew and drift.
3. Missing feedback loops for failed executions.
4. Sparse explicit modeling of slot-level resource decisions (BigQuery context).
5. Lack of unified cost-latency-resource-energy reward.

### 1.3 Unique research gap
No prior approach (to our knowledge) combines **(i)** MARL decomposition of planning-resource-feedback roles, **(ii)** graph memory over execution episodes for transfer under drift, and **(iii)** explicit self-healing policy correction with multi-objective reward on latency/cost/utilization/energy/failure in a BigQuery-style environment.

## 2. Methodology: AURA-QO
## 2.1 Architecture
Pipeline:
**Input Query → Query DNA Encoder → MARL Coordinator → Optimizer Engine → BigQuery-like Simulator → Feedback Loop (EMG + Self-Healing Meta-Adapter).**

## 2.2 State space
State vector concatenates:
- SQL embedding (Query DNA).
- Table stats (scan volume, skew).
- Slot usage traces.
- Historical latency mean/std.
- Drift context and EMG summary.

## 2.3 Action space
- Join ordering strategy.
- Execution strategy (hash/broadcast/adaptive).
- Slot allocation.
- Partition pruning strategy.

## 2.4 Multi-objective reward
\[
R = w_1\Delta L + w_2\Delta C + w_3\Delta U - w_4D - w_5F - w_6E
\]
Where:
- \(\Delta L\): normalized latency reduction.
- \(\Delta C\): normalized cost reduction.
- \(\Delta U\): utilization improvement.
- \(D\): drift penalty.
- \(F\): failure indicator penalty.
- \(E\): energy proxy penalty.

## 2.5 Novel components
1. **Execution Memory Graph (EMG):** graph-like episodic memory with cosine retrieval to transfer prior knowledge to similar workloads.
2. **Self-healing meta-adapter:** feedback agent penalizes action patterns correlated with failure/drift and updates policy online.
3. **Hybrid MARL learning:** actor probabilities blended with Q-values (double-network style targets) for stable improvement and discrete cloud control.

## 3. Algorithm (Pseudo-code)
```text
Initialize env, shared encoder, agent heads, target networks, EMG
for epoch in 1..N:
  for step in 1..T:
    s <- sample query workload state
    m <- EMG.summary(s)
    a_planner, a_resource, a_feedback, a_pruning <- hybrid_action_selection(s, m)
    s', r, info <- simulator.step(actions)
    EMG.add(s, r, info.failure)
    store transition
    update shared + heads with mixed policy-gradient and Q-loss
    if periodic: sync target networks
Evaluate against rule-based, greedy, random
Generate learning and ablation figures
```

## 4. Experimental setup
- Workload: large CSV workload dataset (`data/workload_train.csv`, 25,000 query instances) plus synthetic templates for fallback.
- Environment: BigQuery-like simulator with slot efficiency, skew penalty, failure probability, and energy proxy.
- Baselines: rule-based, greedy, random.
- Metrics: latency, cost, utilization, reward/convergence.

## 5. Results and discussion
Observed trends from generated plots:
- MARL converges to lower latency and cost over epochs.
- MARL dominates random and improves over rule and greedy policies by balancing slot allocation with pruning and strategy selection.
- Ablation indicates EMG and self-healing contribute substantial reward gains.

## 6. Conclusion and future scope
AURA-QO demonstrates an invention-level cloud optimization architecture by unifying MARL decomposition, execution memory, and self-healing control for BigQuery-like systems. Future work includes: real BigQuery telemetry integration, carbon-intensity APIs for true emissions optimization, offline-to-online transfer from production traces, and federated training across multi-tenant warehouses.
