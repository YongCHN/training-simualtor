from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ParallelConfig:
    tp: int = 1
    pp: int = 1
    cp: int = 1
    ep: int = 1
    etp: int = 1
    dp: int = 1
    vpp: int = 1
    micro_batch_size: int = 1

    @property
    def world_size(self) -> int:
        return self.tp * self.pp * self.cp * self.ep * self.dp

    def as_dict(self) -> dict[str, int]:
        return {
            "tp": self.tp,
            "pp": self.pp,
            "cp": self.cp,
            "ep": self.ep,
            "etp": self.etp,
            "dp": self.dp,
            "vpp": self.vpp,
            "micro_batch_size": self.micro_batch_size,
        }


@dataclass(frozen=True)
class OverlapConfig:
    ep_a2a_overlap: bool = False
    delay_wgrad_compute: bool = False
    tp_comm_overlap: bool = False
    cp_comm_overlap: bool = False
    overlap_grad_reduce: bool = True
    overlap_param_gather: bool = True
    cuda_device_max_connections: int = 1


@dataclass(frozen=True)
class StrategyCandidate:
    parallel: ParallelConfig
    overlap: OverlapConfig
    warnings: tuple[str, ...] = field(default_factory=tuple)
