from __future__ import annotations

import json
from pathlib import Path

from training_simulator.specs.hardware import HardwareSpec, TopologySpec
from training_simulator.strategy.enumerator import SearchSpace


def load_hardware(path: str | None) -> HardwareSpec:
    if not path:
        return HardwareSpec.h200_sxm()
    data = _read_json(path)
    return HardwareSpec(**data)


def load_topology(path: str | None, num_gpus: int, gpus_per_node: int) -> TopologySpec:
    if path:
        data = _read_json(path)
        return TopologySpec(**data)
    return TopologySpec(num_gpus=num_gpus, gpus_per_node=gpus_per_node, ib_bandwidth_gbps_per_node=3200.0)


def load_search_space(path: str | None) -> SearchSpace:
    if not path:
        return SearchSpace()
    data = _read_json(path)
    converted = {}
    for key, value in data.items():
        if isinstance(value, list):
            converted[key] = tuple(value)
        else:
            converted[key] = value
    return SearchSpace(**converted)


def _read_json(path: str):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)
