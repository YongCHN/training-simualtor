from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


BoundType = Literal["compute", "memory", "network", "mixed"]


@dataclass(frozen=True)
class OperatorSpec:
    name: str
    op_type: str
    dtype: str
    shape: dict[str, float | int | str]
    flops: float = 0.0
    read_bytes: float = 0.0
    write_bytes: float = 0.0
    temp_bytes: float = 0.0
    communication_bytes: float = 0.0
    collective_type: str | None = None
    role: str | None = None
    overlap_group: str | None = None
    metadata: dict[str, float | int | str | bool] = field(default_factory=dict)

    @property
    def total_memory_bytes(self) -> float:
        return self.read_bytes + self.write_bytes + self.temp_bytes


@dataclass(frozen=True)
class OperatorEstimate:
    name: str
    latency_us: float
    compute_time_us: float
    memory_time_us: float
    communication_time_us: float
    bound_type: BoundType
    peak_memory_bytes: float
    overlap_visible_us: float
    source: str
    notes: tuple[str, ...] = ()
