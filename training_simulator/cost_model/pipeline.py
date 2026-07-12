from __future__ import annotations


def assign_layers_to_stages(num_layers: int, pp: int) -> list[tuple[int, int]]:
    base = num_layers // pp
    remainder = num_layers % pp
    stages = []
    start = 0
    for idx in range(pp):
        count = base + (1 if idx < remainder else 0)
        end = start + count
        stages.append((start, end))
        start = end
    return stages


def simulate_1f1b_stage_time(stage_times_us: list[float], microbatches: int, vpp: int = 1) -> float:
    if not stage_times_us:
        return 0.0
    slowest = max(stage_times_us)
    if microbatches <= 0:
        return 0.0
    bubbles = max(0, len(stage_times_us) - 1)
    vpp_factor = max(1, vpp)
    bubble_discount = 1.0 / vpp_factor
    return slowest * (microbatches + bubbles * bubble_discount)
