from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WorkloadSpec:
    seq_len: int
    micro_batch_size: int
    global_batch_size: int
    dtype: str = "fp8"
    moe_dispatch_imbalance_ratio: float = 1.2
    moe_combine_imbalance_ratio: float = 1.2
    moe_expert_compute_imbalance_ratio: float = 1.25
    capacity_factor: float = 1.0

    @property
    def tokens_per_microbatch(self) -> int:
        return self.seq_len * self.micro_batch_size
