"""Query encoder for SQL workloads in a BigQuery-centric RL optimizer."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch

SQL_KEYWORDS = [
    "select",
    "from",
    "where",
    "join",
    "group",
    "order",
    "limit",
    "having",
    "with",
    "union",
    "on",
]


@dataclass
class QueryFeatures:
    """Container for query-specific engineered features."""

    embedding: torch.Tensor
    join_count: int
    predicate_count: int
    group_by_count: int
    estimated_scan_gb: float
    skew_score: float
    complexity_score: float


class QueryDNAEncoder:
    """Novel Query-DNA encoding that mixes token, structure and workload priors.

    The encoded vector contains:
    - Keyword frequency profile
    - Structural scalars (joins, predicates, grouping)
    - Table-level priors (row cardinality, skew)
    - Non-linear interaction terms for skew and complexity
    """

    def __init__(self, embedding_dim: int = 64, seed: int = 7):
        self.embedding_dim = embedding_dim
        self.rng = np.random.default_rng(seed)
        # Random projection matrix for lightweight differentiable embedding.
        self.proj = torch.tensor(
            self.rng.normal(0.0, 0.2, size=(len(SQL_KEYWORDS) + 8, embedding_dim)),
            dtype=torch.float32,
        )

    def _tokenize(self, sql: str) -> List[str]:
        return re.findall(r"[a-zA-Z_]+", sql.lower())

    def _keyword_profile(self, tokens: List[str]) -> np.ndarray:
        total = max(len(tokens), 1)
        return np.array([tokens.count(k) / total for k in SQL_KEYWORDS], dtype=np.float32)

    def encode(self, sql: str, table_stats: Dict[str, float], trace_stats: Dict[str, float]) -> QueryFeatures:
        tokens = self._tokenize(sql)
        kw = self._keyword_profile(tokens)

        join_count = sql.lower().count(" join ")
        predicate_count = sql.lower().count(" where ") + sql.lower().count(" and ")
        group_by_count = sql.lower().count(" group by ")

        base_scan = float(table_stats.get("scan_gb", 1.0))
        skew = float(table_stats.get("skew", 0.2))
        hist_volatility = float(trace_stats.get("latency_std", 0.1))

        complexity = 0.45 * join_count + 0.3 * predicate_count + 0.25 * group_by_count
        complexity = complexity / (1.0 + complexity)

        interaction = np.array(
            [
                math.log1p(base_scan),
                skew,
                complexity,
                hist_volatility,
                skew * complexity,
                complexity * hist_volatility,
                math.sqrt(max(base_scan, 1e-6)) * skew,
                float(join_count > 2),
            ],
            dtype=np.float32,
        )

        features = np.concatenate([kw, interaction]).astype(np.float32)
        embedding = torch.tanh(torch.tensor(features) @ self.proj)

        return QueryFeatures(
            embedding=embedding,
            join_count=join_count,
            predicate_count=predicate_count,
            group_by_count=group_by_count,
            estimated_scan_gb=base_scan,
            skew_score=skew,
            complexity_score=float(complexity),
        )
