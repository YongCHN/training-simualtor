from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

from training_simulator.specs.model import ModelSpec
from training_simulator.specs.topology_compat import unused_gpus
from training_simulator.strategy.config import OverlapConfig, ParallelConfig, StrategyCandidate


@dataclass(frozen=True)
class SearchSpace:
    tp: tuple[int, ...] = (1, 2, 4, 8)
    pp: tuple[int, ...] = (1, 2, 4, 5, 8, 10, 16)
    cp: tuple[int, ...] = (1, 2, 4, 8)
    ep: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
    etp: tuple[int, ...] = (1, 2, 4)
    vpp: tuple[int, ...] = (1, 2, 4)
    micro_batch_size: tuple[int, ...] = (1,)
    cuda_device_max_connections: tuple[int, ...] = (1, 16)
    ep_a2a_overlap: tuple[bool, ...] = (False, True)
    delay_wgrad_compute: tuple[bool, ...] = (False, True)
    allow_unused_gpus: bool = False
    max_candidates: int | None = None
    extra_warnings: tuple[str, ...] = field(default_factory=tuple)


def enumerate_strategies(model: ModelSpec, num_gpus: int, space: SearchSpace) -> list[StrategyCandidate]:
    candidates: list[StrategyCandidate] = []
    for tp, pp, cp, ep, etp, vpp, mb, conn, ep_overlap, delay_wgrad in product(
        space.tp,
        space.pp,
        space.cp,
        space.ep,
        space.etp,
        space.vpp,
        space.micro_batch_size,
        space.cuda_device_max_connections,
        space.ep_a2a_overlap,
        space.delay_wgrad_compute,
    ):
        base = tp * pp * cp * ep
        if base == 0 or base > num_gpus:
            continue
        if num_gpus % base != 0 and not space.allow_unused_gpus:
            continue
        dp = num_gpus // base
        if dp < 1:
            continue
        parallel = ParallelConfig(tp=tp, pp=pp, cp=cp, ep=ep, etp=etp, dp=dp, vpp=vpp, micro_batch_size=mb)
        warnings = _validate(model, parallel, num_gpus, space.allow_unused_gpus)
        if warnings is None:
            continue
        overlap = OverlapConfig(
            ep_a2a_overlap=ep_overlap,
            delay_wgrad_compute=delay_wgrad,
            tp_comm_overlap=tp > 1,
            cp_comm_overlap=cp > 1,
            cuda_device_max_connections=conn,
        )
        overlap_warnings = _validate_overlap(parallel, overlap)
        candidate = StrategyCandidate(parallel=parallel, overlap=overlap, warnings=tuple(warnings + overlap_warnings))
        candidates.append(candidate)
        if space.max_candidates and len(candidates) >= space.max_candidates:
            break
    return candidates


def _validate(model: ModelSpec, parallel: ParallelConfig, num_gpus: int, allow_unused: bool) -> list[str] | None:
    warnings: list[str] = []
    if model.hidden_size % parallel.tp != 0:
        return None
    if model.num_attention_heads % parallel.tp != 0:
        return None
    if model.num_key_value_heads % parallel.tp != 0:
        return None
    if parallel.cp > 1 and model.max_position_embeddings and model.max_position_embeddings % parallel.cp != 0:
        warnings.append("model max_position_embeddings is not divisible by CP")
    if model.is_moe:
        if model.num_experts % parallel.ep != 0:
            return None
        if parallel.etp > 1 and model.moe_intermediate_size % parallel.etp != 0:
            return None
        if parallel.tp > 1 and parallel.ep > 1:
            warnings.append("TP+EP requires sequence parallel in Megatron")
    elif parallel.ep > 1:
        return None
    if model.num_layers % parallel.pp != 0:
        warnings.append("layers are not evenly divisible by PP; custom pipeline layout is recommended")
    remaining = unused_gpus(num_gpus, parallel.world_size)
    if remaining and allow_unused:
        warnings.append(f"{remaining} GPUs are unused by this factorization")
    return warnings


def _validate_overlap(parallel: ParallelConfig, overlap: OverlapConfig) -> list[str]:
    warnings: list[str] = []
    if overlap.ep_a2a_overlap and parallel.ep <= 1:
        warnings.append("EP A2A overlap has no effect when EP=1")
    if overlap.ep_a2a_overlap and overlap.cuda_device_max_connections <= 1:
        warnings.append("EP A2A overlap usually needs CUDA_DEVICE_MAX_CONNECTIONS>1")
    if overlap.delay_wgrad_compute and not overlap.ep_a2a_overlap:
        warnings.append("delay_wgrad_compute is primarily useful with EP A2A overlap")
    if overlap.delay_wgrad_compute:
        warnings.append("delay_wgrad_compute requires transformer_engine implementation")
    if (parallel.tp > 1 or parallel.cp > 1) and overlap.ep_a2a_overlap and overlap.cuda_device_max_connections > 1:
        warnings.append("TP/CP overlap preference can conflict with EP overlap on H100/H200")
    return warnings
