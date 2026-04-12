from __future__ import annotations

from typing import Dict

import networkx as nx

from dna_encoder import DNAProfile


class SpatioTemporalValidationGraph:
    """STVG: graph of entity/time/schema transitions used for anomaly propagation."""

    def __init__(self):
        self.g = nx.DiGraph()

    def add_event(self, event_id: int, entity_id: str, ts: int, dna: DNAProfile) -> None:
        node = f"{entity_id}:{event_id}"
        self.g.add_node(node, ts=ts, schema_hash=dna.schema_hash, mean=dna.mean_signature, std=dna.std_signature)

        prev = [n for n, d in self.g.nodes(data=True) if n.startswith(f"{entity_id}:") and d["ts"] < ts]
        if prev:
            last = max(prev, key=lambda n: self.g.nodes[n]["ts"])
            self.g.add_edge(last, node, edge_type="temporal")

        schema_nodes = [n for n, d in self.g.nodes(data=True) if d["schema_hash"] == dna.schema_hash and n != node]
        if schema_nodes:
            self.g.add_edge(schema_nodes[-1], node, edge_type="schema")

    def anomaly_score(self, event_id: int, entity_id: str) -> float:
        node = f"{entity_id}:{event_id}"
        if node not in self.g:
            return 0.0
        nbrs = list(self.g.predecessors(node))
        if not nbrs:
            return 0.0
        m = self.g.nodes[node]["mean"]
        s = self.g.nodes[node]["std"]
        deltas = []
        for n in nbrs:
            deltas.append(abs(m - self.g.nodes[n]["mean"]) + abs(s - self.g.nodes[n]["std"]))
        return min(1.0, sum(deltas) / (len(deltas) * 100.0))
