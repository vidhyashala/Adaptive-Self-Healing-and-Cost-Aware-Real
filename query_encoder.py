"""Q-SAGE Query Encoder.

Encodes SQL text and runtime context into dense vectors used by all modules.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn as nn
from transformers import BertConfig, BertModel


@dataclass
class EncodedQuery:
    """Container for encoded query state."""

    embedding: torch.Tensor
    tokens: List[str]
    complexity: float


class QueryEncoder(nn.Module):
    """Lightweight transformer-based query encoder.

    Uses an in-memory randomly initialized tiny BERT model so the project has
    no external model download dependency while still using `transformers`.
    """

    def __init__(self, vocab_size: int = 30522, hidden_size: int = 64):
        super().__init__()
        config = BertConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=hidden_size * 2,
            max_position_embeddings=128,
        )
        self.model = BertModel(config)
        self.projection = nn.Sequential(
            nn.Linear(hidden_size + 4, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
        )

        self.vocab: Dict[str, int] = {"[PAD]": 0, "[UNK]": 1}

    def _tokenize(self, query: str) -> List[str]:
        query = query.lower().replace("(", " ").replace(")", " ").replace(",", " ")
        return [tok for tok in query.split() if tok]

    def _ids(self, tokens: List[str], max_len: int = 64) -> torch.Tensor:
        ids = []
        for token in tokens[:max_len]:
            if token not in self.vocab:
                self.vocab[token] = len(self.vocab)
            ids.append(self.vocab[token])
        while len(ids) < max_len:
            ids.append(0)
        return torch.tensor(ids, dtype=torch.long).unsqueeze(0)

    def encode(self, query: str, runtime_features: Dict[str, float]) -> EncodedQuery:
        tokens = self._tokenize(query)
        input_ids = self._ids(tokens)
        attention_mask = (input_ids != 0).long()

        with torch.no_grad():
            output = self.model(input_ids=input_ids, attention_mask=attention_mask)
            pooled = output.last_hidden_state.mean(dim=1)

        feats = torch.tensor(
            [
                runtime_features.get("cpu", 0.0),
                runtime_features.get("mem", 0.0),
                runtime_features.get("io", 0.0),
                runtime_features.get("skew", 0.0),
            ],
            dtype=torch.float32,
        ).unsqueeze(0)

        embedding = self.projection(torch.cat([pooled, feats], dim=1)).squeeze(0)
        complexity = min(1.0, (len(tokens) / 50.0) + runtime_features.get("joins", 0) * 0.05)
        return EncodedQuery(embedding=embedding, tokens=tokens, complexity=complexity)
