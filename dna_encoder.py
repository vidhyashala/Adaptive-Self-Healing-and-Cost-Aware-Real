from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass
class DNAProfile:
    schema_hash: int
    null_ratio: float
    mean_signature: float
    std_signature: float


class ValidationDNAEncoder:
    """Encodes event statistical identity into compact validation DNA."""

    @staticmethod
    def encode(event: Dict) -> DNAProfile:
        numeric = [float(v) for v in event.values() if isinstance(v, (int, float))]
        nulls = sum(v is None for v in event.values())
        schema_sig = tuple(sorted((k, type(v).__name__) for k, v in event.items()))
        if not numeric:
            numeric = [0.0]
        mean = sum(numeric) / len(numeric)
        var = sum((x - mean) ** 2 for x in numeric) / len(numeric)
        return DNAProfile(
            schema_hash=hash(schema_sig) % (2**31 - 1),
            null_ratio=nulls / max(len(event), 1),
            mean_signature=mean,
            std_signature=var ** 0.5,
        )
