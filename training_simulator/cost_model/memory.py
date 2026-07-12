from __future__ import annotations

from dataclasses import dataclass

from training_simulator.cost_model.ops_builder import dtype_bytes
from training_simulator.specs.model import ModelSpec
from training_simulator.specs.workload import WorkloadSpec
from training_simulator.strategy.config import ParallelConfig


@dataclass(frozen=True)
class MemoryBreakdown:
    parameters_gb: float
    gradients_gb: float
    optimizer_gb: float
    activations_gb: float
    communication_gb: float
    moe_buffers_gb: float
    workspace_gb: float
    fragmentation_gb: float

    @property
    def total_gb(self) -> float:
        return (
            self.parameters_gb
            + self.gradients_gb
            + self.optimizer_gb
            + self.activations_gb
            + self.communication_gb
            + self.moe_buffers_gb
            + self.workspace_gb
            + self.fragmentation_gb
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "parameters_gb": self.parameters_gb,
            "gradients_gb": self.gradients_gb,
            "optimizer_gb": self.optimizer_gb,
            "activations_gb": self.activations_gb,
            "communication_gb": self.communication_gb,
            "moe_buffers_gb": self.moe_buffers_gb,
            "workspace_gb": self.workspace_gb,
            "fragmentation_gb": self.fragmentation_gb,
            "total_gb": self.total_gb,
        }


def estimate_memory(model: ModelSpec, workload: WorkloadSpec, parallel: ParallelConfig, recompute: str = "selective") -> MemoryBreakdown:
    bytes_per = dtype_bytes(workload.dtype)
    dense_params = _attention_params(model) * model.num_layers + _dense_mlp_params(model) * model.dense_layer_count()
    moe_params = _moe_params(model) * model.moe_layer_count()
    sharded_params = dense_params / max(1, parallel.tp * parallel.pp) + moe_params / max(1, parallel.ep * parallel.etp * parallel.pp)
    parameters_gb = sharded_params * bytes_per / 1e9
    gradients_gb = sharded_params * 2 / 1e9
    optimizer_gb = sharded_params * 8 / max(1, parallel.dp) / 1e9
    act_factor = 4.0 if recompute == "none" else 1.8
    activations_gb = (
        workload.tokens_per_microbatch
        * model.hidden_size
        * bytes_per
        * model.num_layers
        * act_factor
        / max(1, parallel.cp * parallel.pp)
        / 1e9
    )
    communication_gb = workload.tokens_per_microbatch * model.hidden_size * bytes_per * max(1, parallel.tp + parallel.cp) / 1e9
    moe_buffers_gb = 0.0
    if model.is_moe:
        moe_buffers_gb = (
            workload.tokens_per_microbatch
            * model.hidden_size
            * bytes_per
            * model.num_experts_per_tok
            * max(workload.moe_dispatch_imbalance_ratio, workload.moe_combine_imbalance_ratio)
            / max(1, parallel.cp)
            / 1e9
        )
    workspace_gb = 2.0 + 0.02 * parameters_gb
    subtotal = parameters_gb + gradients_gb + optimizer_gb + activations_gb + communication_gb + moe_buffers_gb + workspace_gb
    fragmentation_gb = subtotal * 0.08
    return MemoryBreakdown(parameters_gb, gradients_gb, optimizer_gb, activations_gb, communication_gb, moe_buffers_gb, workspace_gb, fragmentation_gb)


def _attention_params(model: ModelSpec) -> int:
    qkv = model.hidden_size * (model.num_attention_heads + 2 * model.num_key_value_heads) * model.head_dim
    out = model.hidden_size * model.hidden_size
    norms = 2 * model.hidden_size
    return qkv + out + norms


def _dense_mlp_params(model: ModelSpec) -> int:
    return 3 * model.hidden_size * model.intermediate_size


def _moe_params(model: ModelSpec) -> int:
    if not model.is_moe:
        return 0
    return model.num_experts * 3 * model.hidden_size * model.moe_intermediate_size + model.hidden_size * model.num_experts
