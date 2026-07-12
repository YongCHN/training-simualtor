from __future__ import annotations

from dataclasses import dataclass, field

from training_simulator.operators.base import OperatorEstimate, OperatorSpec
from training_simulator.performance.overrides import PerformanceProfile
from training_simulator.specs.hardware import HardwareSpec, TopologySpec


@dataclass(frozen=True)
class EfficiencyProfile:
    fp8_gemm: float = 0.45
    bf16_gemm: float = 0.42
    attention: float = 0.35
    memory_bound_bandwidth: float = 0.45
    moe_dispatch_pack_bandwidth: float = 0.30
    allreduce_network: float = 0.65
    alltoall_network: float = 0.55
    p2p_network: float = 0.70


@dataclass
class RooflinePerformanceModel:
    hardware: HardwareSpec
    topology: TopologySpec
    profile: PerformanceProfile = field(default_factory=PerformanceProfile)
    efficiency: EfficiencyProfile = field(default_factory=EfficiencyProfile)

    def estimate(self, op: OperatorSpec, group_size: int = 1) -> OperatorEstimate:
        override = self.profile.find(op)
        if override and override.latency_us is not None:
            return OperatorEstimate(
                name=op.name,
                latency_us=float(override.latency_us),
                compute_time_us=0.0,
                memory_time_us=0.0,
                communication_time_us=0.0,
                bound_type="mixed",
                peak_memory_bytes=op.temp_bytes,
                overlap_visible_us=float(override.latency_us),
                source=f"user_override:{override.name}",
            )

        compute_us = self._compute_time_us(op, override)
        memory_us = self._memory_time_us(op, override)
        communication_us = self._communication_time_us(op, group_size, override)
        latency = max(compute_us, memory_us, communication_us) + self._launch_overhead(op, override)
        latency = max(latency, override.min_latency_us if override else 0.0)
        bound_type = self._bound_type(compute_us, memory_us, communication_us)
        source = f"user_override:{override.name}" if override else "theoretical_roofline"
        return OperatorEstimate(
            name=op.name,
            latency_us=latency,
            compute_time_us=compute_us,
            memory_time_us=memory_us,
            communication_time_us=communication_us,
            bound_type=bound_type,
            peak_memory_bytes=op.temp_bytes,
            overlap_visible_us=latency,
            source=source,
        )

    def _compute_time_us(self, op: OperatorSpec, override) -> float:
        if op.flops <= 0:
            return 0.0
        tflops = override.tflops if override and override.tflops else self.hardware.peak_tflops(op.dtype) * self._compute_efficiency(op)
        return op.flops / (tflops * 1e12) * 1e6

    def _memory_time_us(self, op: OperatorSpec, override) -> float:
        bytes_count = op.total_memory_bytes
        if bytes_count <= 0:
            return 0.0
        bandwidth_gbps = override.bandwidth_gbps if override and override.bandwidth_gbps else self.hardware.hbm_bandwidth_tbps * 1000.0 * self._memory_efficiency(op)
        return bytes_count / (bandwidth_gbps * 1e9) * 1e6

    def _communication_time_us(self, op: OperatorSpec, group_size: int, override) -> float:
        if op.communication_bytes <= 0:
            return 0.0
        if override and override.network_bandwidth_gbps:
            bandwidth_gbps = override.network_bandwidth_gbps
        else:
            bandwidth_gbps = self._network_bandwidth_gbps(op, group_size)
        latency = 5.0 + 1.5 * max(0, group_size.bit_length() - 1)
        return latency + op.communication_bytes / (bandwidth_gbps * 1e9) * 1e6

    def _network_bandwidth_gbps(self, op: OperatorSpec, group_size: int) -> float:
        cross = self.topology.group_cross_node_fraction(group_size)
        intra = self.hardware.nvlink_bandwidth_gbps_per_gpu
        inter = self.topology.ib_bandwidth_gbps_per_node / max(1, self.topology.gpus_per_node)
        base = intra * (1.0 - cross) + inter * cross
        if op.collective_type == "alltoall":
            return base * self.efficiency.alltoall_network
        if op.collective_type in {"allreduce", "allgather", "reduce_scatter"}:
            return base * self.efficiency.allreduce_network
        return base * self.efficiency.p2p_network

    def _compute_efficiency(self, op: OperatorSpec) -> float:
        if op.role and "attention" in op.role:
            return self.efficiency.attention
        if op.dtype.lower() == "fp8":
            return self.efficiency.fp8_gemm
        if op.dtype.lower() in {"bf16", "fp16"}:
            return self.efficiency.bf16_gemm
        return 0.35

    def _memory_efficiency(self, op: OperatorSpec) -> float:
        if op.op_type.startswith("moe_dispatch"):
            return self.efficiency.moe_dispatch_pack_bandwidth
        return self.efficiency.memory_bound_bandwidth

    def _launch_overhead(self, op: OperatorSpec, override) -> float:
        if override and override.launch_overhead_us is not None:
            return override.launch_overhead_us
        return self.hardware.launch_overhead_us

    @staticmethod
    def _bound_type(compute_us: float, memory_us: float, communication_us: float) -> str:
        values = {"compute": compute_us, "memory": memory_us, "network": communication_us}
        winner = max(values, key=values.get)
        if values[winner] <= 0:
            return "mixed"
        second = sorted(values.values(), reverse=True)[1]
        return "mixed" if second > values[winner] * 0.75 else winner
