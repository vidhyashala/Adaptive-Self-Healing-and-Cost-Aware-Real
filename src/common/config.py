from dataclasses import dataclass
import os


@dataclass
class RuntimeConfig:
    cost_threshold_per_million: float = float(os.getenv("COST_THRESHOLD_PER_MILLION", "2.5"))
    backlog_high: int = int(os.getenv("BACKLOG_HIGH", "20000"))
    anomaly_threshold: float = float(os.getenv("ANOMALY_THRESHOLD", "0.85"))
    base_buffer_size: int = int(os.getenv("BASE_BUFFER_SIZE", "200"))
    max_buffer_size: int = int(os.getenv("MAX_BUFFER_SIZE", "2000"))
    lane_override: str = os.getenv("LANE_OVERRIDE", "")


def clamp(value: int, low: int, high: int) -> int:
    return max(low, min(value, high))
