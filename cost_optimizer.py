from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CostProfile:
    cpu_cost: float
    mem_cost: float
    transfer_cost: float


class CostOptimizationEngine:
    def compute(self, throughput: float, validation_rate: float, reconstruction_rate: float) -> CostProfile:
        cpu = 0.02 * throughput + 0.4 * validation_rate + 0.6 * reconstruction_rate
        mem = 0.01 * throughput + 0.15 * validation_rate
        transfer = 0.03 * throughput
        return CostProfile(cpu_cost=cpu, mem_cost=mem, transfer_cost=transfer)

    @staticmethod
    def total(profile: CostProfile) -> float:
        return profile.cpu_cost + profile.mem_cost + profile.transfer_cost
