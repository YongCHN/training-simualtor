from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    memory_gb: float
    hbm_bandwidth_tbps: float
    fp8_tflops: float
    bf16_tflops: float
    fp32_tflops: float
    nvlink_bandwidth_gbps_per_gpu: float
    launch_overhead_us: float = 5.0

    @classmethod
    def h200_sxm(cls) -> "HardwareSpec":
        return cls(
            name="nvidia-h200-sxm",
            memory_gb=141.0,
            hbm_bandwidth_tbps=4.8,
            fp8_tflops=3958.0,
            bf16_tflops=1979.0,
            fp32_tflops=67.0,
            nvlink_bandwidth_gbps_per_gpu=900.0,
        )

    def peak_tflops(self, dtype: str) -> float:
        normalized = dtype.lower()
        if normalized in {"fp8", "e4m3", "e5m2"}:
            return self.fp8_tflops
        if normalized in {"bf16", "fp16"}:
            return self.bf16_tflops
        return self.fp32_tflops


@dataclass(frozen=True)
class TopologySpec:
    num_gpus: int
    gpus_per_node: int
    ib_bandwidth_gbps_per_node: float
    nic_count_per_node: int = 8

    @property
    def num_nodes(self) -> int:
        return (self.num_gpus + self.gpus_per_node - 1) // self.gpus_per_node

    def group_cross_node_fraction(self, group_size: int) -> float:
        if group_size <= self.gpus_per_node:
            return 0.0
        return min(1.0, (group_size - self.gpus_per_node) / group_size)
