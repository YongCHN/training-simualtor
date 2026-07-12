from __future__ import annotations

from dataclasses import dataclass, field

from training_simulator.cost_model.memory import MemoryBreakdown, estimate_memory
from training_simulator.cost_model.ops_builder import layer_ops
from training_simulator.cost_model.pipeline import assign_layers_to_stages, simulate_1f1b_stage_time
from training_simulator.operators.base import OperatorEstimate
from training_simulator.performance.roofline import RooflinePerformanceModel
from training_simulator.specs.hardware import HardwareSpec, TopologySpec
from training_simulator.specs.model import ModelSpec
from training_simulator.specs.workload import WorkloadSpec
from training_simulator.strategy.config import StrategyCandidate


@dataclass(frozen=True)
class StrategyResult:
    candidate: StrategyCandidate
    step_time_ms: float
    tokens_per_second: float
    samples_per_second: float
    mfu_estimate: float
    peak_memory_gb: float
    memory: MemoryBreakdown
    operator_estimates: tuple[OperatorEstimate, ...]
    communication_time_ms: float
    exposed_ep_a2a_ms: float
    bottleneck: str
    notes: tuple[str, ...] = field(default_factory=tuple)

    def as_row(self) -> dict[str, float | int | str | bool]:
        p = self.candidate.parallel
        o = self.candidate.overlap
        return {
            "tp": p.tp,
            "pp": p.pp,
            "cp": p.cp,
            "ep": p.ep,
            "etp": p.etp,
            "dp": p.dp,
            "vpp": p.vpp,
            "mbs": p.micro_batch_size,
            "conn": o.cuda_device_max_connections,
            "ep_overlap": o.ep_a2a_overlap,
            "delay_wgrad": o.delay_wgrad_compute,
            "step_time_ms": self.step_time_ms,
            "tokens_per_second": self.tokens_per_second,
            "peak_memory_gb": self.peak_memory_gb,
            "communication_time_ms": self.communication_time_ms,
            "exposed_ep_a2a_ms": self.exposed_ep_a2a_ms,
            "bottleneck": self.bottleneck,
        }


def estimate_strategy(
    model: ModelSpec,
    workload: WorkloadSpec,
    hardware: HardwareSpec,
    topology: TopologySpec,
    candidate: StrategyCandidate,
    perf_model: RooflinePerformanceModel,
) -> StrategyResult:
    parallel = candidate.parallel
    stage_ranges = assign_layers_to_stages(model.num_layers, parallel.pp)
    stage_times_us: list[float] = []
    all_estimates: list[OperatorEstimate] = []
    comm_us = 0.0
    ep_a2a_us = 0.0
    wgrad_us = 0.0

    for start, end in stage_ranges:
        stage_us = 0.0
        for layer_idx in range(start, end):
            is_moe = model.is_moe and layer_idx >= model.dense_layer_count()
            for op in layer_ops(model, workload, parallel, is_moe):
                group_size = _group_size(op.role, parallel)
                estimate = perf_model.estimate(op, group_size=group_size)
                all_estimates.append(estimate)
                stage_us += estimate.latency_us
                if op.collective_type:
                    comm_us += estimate.communication_time_us
                if op.role in {"moe_dispatch", "moe_combine"} and op.collective_type == "alltoall":
                    ep_a2a_us += estimate.communication_time_us
                if op.role == "moe_expert_wgrad":
                    wgrad_us += estimate.latency_us
        stage_times_us.append(stage_us)

    grad_accum = max(1, workload.global_batch_size // max(1, workload.micro_batch_size * parallel.dp))
    microbatches = max(1, grad_accum)
    raw_pipeline_us = simulate_1f1b_stage_time(stage_times_us, microbatches, parallel.vpp)
    exposed_ep_a2a_us = _visible_ep_a2a(candidate, ep_a2a_us, wgrad_us)
    raw_ep_a2a_us = ep_a2a_us
    step_us = raw_pipeline_us - max(0.0, raw_ep_a2a_us - exposed_ep_a2a_us)
    dp_comm_us = _dp_comm_us(model, workload, hardware, topology, parallel)
    if candidate.overlap.overlap_grad_reduce:
        dp_comm_visible = dp_comm_us * 0.35
    else:
        dp_comm_visible = dp_comm_us
    step_us += dp_comm_visible

    memory = estimate_memory(model, workload, parallel)
    tokens_per_step = workload.global_batch_size * workload.seq_len
    step_time_s = step_us / 1e6
    tokens_per_second = tokens_per_step / step_time_s if step_time_s > 0 else 0.0
    samples_per_second = workload.global_batch_size / step_time_s if step_time_s > 0 else 0.0
    total_flops = sum(e.compute_time_us for e in all_estimates) * hardware.peak_tflops(workload.dtype) * 1e12 / 1e6
    achieved = total_flops / step_time_s / max(1, topology.num_gpus) if step_time_s > 0 else 0.0
    mfu = min(1.0, achieved / (hardware.peak_tflops(workload.dtype) * 1e12))
    bottleneck = _bottleneck(all_estimates, stage_times_us, memory.total_gb, hardware.memory_gb)
    notes = tuple(candidate.warnings)
    return StrategyResult(
        candidate=candidate,
        step_time_ms=step_us / 1000.0,
        tokens_per_second=tokens_per_second,
        samples_per_second=samples_per_second,
        mfu_estimate=mfu,
        peak_memory_gb=memory.total_gb,
        memory=memory,
        operator_estimates=tuple(all_estimates),
        communication_time_ms=(comm_us + dp_comm_us) / 1000.0,
        exposed_ep_a2a_ms=exposed_ep_a2a_us / 1000.0,
        bottleneck=bottleneck,
        notes=notes,
    )


def _group_size(role: str | None, parallel) -> int:
    if role == "tp_comm":
        return parallel.tp
    if role == "cp_comm":
        return parallel.cp
    if role in {"moe_dispatch", "moe_combine"}:
        return parallel.ep
    return 1


def _visible_ep_a2a(candidate: StrategyCandidate, ep_a2a_us: float, wgrad_us: float) -> float:
    overlap = candidate.overlap
    if not overlap.ep_a2a_overlap or candidate.parallel.ep <= 1:
        return ep_a2a_us
    efficiency = 0.45
    if overlap.delay_wgrad_compute:
        efficiency = 0.75
    if overlap.cuda_device_max_connections <= 1:
        efficiency *= 0.35
    if candidate.parallel.tp > 1 or candidate.parallel.cp > 1:
        efficiency *= 0.80
    return max(0.0, ep_a2a_us - efficiency * wgrad_us)


def _dp_comm_us(model: ModelSpec, workload: WorkloadSpec, hardware: HardwareSpec, topology: TopologySpec, parallel) -> float:
    if parallel.dp <= 1:
        return 0.0
    param_bytes = (model.hidden_size * model.hidden_size * model.num_layers * 12) * 2 / max(1, parallel.tp * parallel.pp)
    bandwidth = topology.ib_bandwidth_gbps_per_node * 0.55
    latency = 10.0 + parallel.dp.bit_length() * 2.0
    return latency + param_bytes / (bandwidth * 1e9) * 1e6


def _bottleneck(estimates: list[OperatorEstimate], stage_times_us: list[float], peak_memory_gb: float, hardware_memory_gb: float) -> str:
    if peak_memory_gb > hardware_memory_gb:
        return "memory"
    if stage_times_us and max(stage_times_us) > (sum(stage_times_us) / len(stage_times_us)) * 1.20:
        return "pipeline_imbalance"
    totals = {"compute": 0.0, "memory": 0.0, "network": 0.0, "mixed": 0.0}
    for estimate in estimates:
        totals[estimate.bound_type] += estimate.latency_us
    return max(totals, key=totals.get)
