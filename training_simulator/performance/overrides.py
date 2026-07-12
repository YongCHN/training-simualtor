from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from training_simulator.operators.base import OperatorSpec


@dataclass(frozen=True)
class OperatorOverride:
    name: str
    match: dict[str, Any]
    latency_us: float | None = None
    tflops: float | None = None
    bandwidth_gbps: float | None = None
    network_bandwidth_gbps: float | None = None
    launch_overhead_us: float | None = None
    min_latency_us: float = 0.0

    def matches(self, op: OperatorSpec) -> bool:
        for key, expected in self.match.items():
            actual = _lookup(op, key)
            if isinstance(expected, list) and len(expected) == 2 and all(isinstance(v, (int, float)) for v in expected):
                if actual is None or not (expected[0] <= float(actual) <= expected[1]):
                    return False
            elif actual != expected:
                return False
        return True

    @property
    def specificity(self) -> int:
        return len(self.match)


@dataclass(frozen=True)
class PerformanceProfile:
    name: str = "default"
    overrides: tuple[OperatorOverride, ...] = field(default_factory=tuple)

    @classmethod
    def from_json(cls, path: str | Path) -> "PerformanceProfile":
        profile_path = Path(path)
        with profile_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        overrides = tuple(
            OperatorOverride(
                name=item["name"],
                match=item.get("match", {}),
                latency_us=item.get("latency_us"),
                tflops=item.get("tflops"),
                bandwidth_gbps=item.get("bandwidth_gbps"),
                network_bandwidth_gbps=item.get("network_bandwidth_gbps"),
                launch_overhead_us=item.get("launch_overhead_us"),
                min_latency_us=float(item.get("min_latency_us", 0.0)),
            )
            for item in data.get("operator_overrides", [])
        )
        return cls(name=data.get("name", profile_path.stem), overrides=overrides)

    def find(self, op: OperatorSpec) -> OperatorOverride | None:
        matches = [override for override in self.overrides if override.matches(op)]
        if not matches:
            return None
        return sorted(matches, key=lambda item: item.specificity, reverse=True)[0]


def _lookup(op: OperatorSpec, key: str) -> Any:
    if hasattr(op, key):
        return getattr(op, key)
    if key in op.shape:
        return op.shape[key]
    if key in op.metadata:
        return op.metadata[key]
    return None
