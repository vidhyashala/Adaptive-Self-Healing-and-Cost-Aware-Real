"""Execution Memory Graph (EMG++).

Graph of state transitions: nodes are execution states, edges are transformations.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import networkx as nx


@dataclass
class EMGTransition:
    source: str
    target: str
    action: str
    reward: float


class ExecutionMemoryGraph:
    def __init__(self):
        self.graph = nx.DiGraph()

    def add_state(self, state_id: str, attrs: Dict):
        self.graph.add_node(state_id, **attrs)

    def add_transition(self, source: str, target: str, action: str, reward: float):
        self.graph.add_edge(source, target, action=action, reward=reward)

    def best_path(self, start: str, end: str) -> List[str]:
        if not (start in self.graph and end in self.graph):
            return []
        try:
            return nx.shortest_path(self.graph, start, end)
        except nx.NetworkXNoPath:
            return []

    def transitions(self) -> List[EMGTransition]:
        out: List[EMGTransition] = []
        for u, v, d in self.graph.edges(data=True):
            out.append(EMGTransition(source=u, target=v, action=d.get("action", "none"), reward=d.get("reward", 0.0)))
        return out

    def evolution_pairs(self) -> List[Tuple[str, str]]:
        return [(u, v) for u, v in self.graph.edges()]
