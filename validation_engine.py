from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from dna_encoder import ValidationDNAEncoder
from stvg_graph import SpatioTemporalValidationGraph


@dataclass
class ValidationResult:
    valid: bool
    anomaly_score: float
    reason: str


class ValidationEngine:
    def __init__(self, stvg: SpatioTemporalValidationGraph):
        self.stvg = stvg

    def validate(self, event_id: int, event: Dict, ts: int) -> Tuple[ValidationResult, object]:
        dna = ValidationDNAEncoder.encode(event)
        entity_id = str(event.get("entity_id", "unknown"))
        self.stvg.add_event(event_id=event_id, entity_id=entity_id, ts=ts, dna=dna)
        score = self.stvg.anomaly_score(event_id=event_id, entity_id=entity_id)

        schema_ok = "value" in event and "entity_id" in event and "region" in event
        valid = schema_ok and score < 0.75
        reason = "ok" if valid else ("schema_drift" if not schema_ok else "anomalous_pattern")
        return ValidationResult(valid=valid, anomaly_score=score, reason=reason), dna
