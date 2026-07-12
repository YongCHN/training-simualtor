from __future__ import annotations

from training_simulator.operators.base import OperatorSpec
from training_simulator.specs.model import ModelSpec
from training_simulator.specs.workload import WorkloadSpec
from training_simulator.strategy.config import ParallelConfig


def dtype_bytes(dtype: str) -> int:
    return 1 if dtype.lower() in {"fp8", "e4m3", "e5m2"} else 2


def attention_ops(model: ModelSpec, workload: WorkloadSpec, parallel: ParallelConfig) -> list[OperatorSpec]:
    tokens = workload.tokens_per_microbatch / parallel.cp
    hidden = model.hidden_size
    tp_hidden = hidden / parallel.tp
    bytes_per = dtype_bytes(workload.dtype)
    qkv_out = (model.num_attention_heads + 2 * model.num_key_value_heads) * model.head_dim
    qkv_flops = 2 * tokens * hidden * qkv_out / parallel.tp
    out_flops = 2 * tokens * hidden * hidden / parallel.tp
    attn_flops = 4 * tokens * workload.seq_len * model.num_attention_heads * model.head_dim / parallel.cp / parallel.tp
    activation_bytes = tokens * hidden * bytes_per
    return [
        OperatorSpec(
            name="attention_qkv_gemm",
            op_type="gemm",
            dtype=workload.dtype,
            role="attention_qkv",
            shape={"m": tokens, "n": qkv_out / parallel.tp, "k": hidden},
            flops=qkv_flops,
            read_bytes=activation_bytes + hidden * qkv_out * bytes_per / parallel.tp,
            write_bytes=tokens * qkv_out * bytes_per / parallel.tp,
        ),
        OperatorSpec(
            name="flash_attention",
            op_type="attention",
            dtype=workload.dtype,
            role="attention_core",
            shape={"tokens": tokens, "seq_len": workload.seq_len, "heads": model.num_attention_heads / parallel.tp},
            flops=attn_flops,
            read_bytes=activation_bytes * 3,
            write_bytes=activation_bytes,
            temp_bytes=activation_bytes * 0.15,
        ),
        OperatorSpec(
            name="attention_output_gemm",
            op_type="gemm",
            dtype=workload.dtype,
            role="attention_output",
            shape={"m": tokens, "n": hidden, "k": tp_hidden},
            flops=out_flops,
            read_bytes=activation_bytes + hidden * hidden * bytes_per / parallel.tp,
            write_bytes=activation_bytes,
        ),
    ]


def dense_mlp_ops(model: ModelSpec, workload: WorkloadSpec, parallel: ParallelConfig) -> list[OperatorSpec]:
    tokens = workload.tokens_per_microbatch / parallel.cp
    hidden = model.hidden_size
    ffn = model.intermediate_size
    bytes_per = dtype_bytes(workload.dtype)
    flops_up = 2 * tokens * hidden * ffn / parallel.tp
    flops_down = 2 * tokens * ffn * hidden / parallel.tp
    return [
        OperatorSpec(
            name="dense_mlp_up_gemm",
            op_type="gemm",
            dtype=workload.dtype,
            role="dense_mlp_fprop",
            shape={"m": tokens, "n": ffn / parallel.tp, "k": hidden},
            flops=flops_up,
            read_bytes=tokens * hidden * bytes_per + hidden * ffn * bytes_per / parallel.tp,
            write_bytes=tokens * ffn * bytes_per / parallel.tp,
        ),
        OperatorSpec(
            name="dense_mlp_down_gemm",
            op_type="gemm",
            dtype=workload.dtype,
            role="dense_mlp_fprop",
            shape={"m": tokens, "n": hidden, "k": ffn / parallel.tp},
            flops=flops_down,
            read_bytes=tokens * ffn * bytes_per / parallel.tp + ffn * hidden * bytes_per / parallel.tp,
            write_bytes=tokens * hidden * bytes_per,
        ),
    ]


def moe_ops(model: ModelSpec, workload: WorkloadSpec, parallel: ParallelConfig) -> list[OperatorSpec]:
    tokens = workload.tokens_per_microbatch / parallel.cp
    hidden = model.hidden_size
    expert_ffn = model.moe_intermediate_size
    topk = model.num_experts_per_tok
    local_experts = model.num_experts / parallel.ep
    bytes_per = dtype_bytes(workload.dtype)
    avg_tokens_per_expert = tokens * topk / model.num_experts
    tail_tokens = avg_tokens_per_expert * workload.moe_expert_compute_imbalance_ratio
    dispatch_tokens = tokens * topk * workload.moe_dispatch_imbalance_ratio
    dispatch_bytes = dispatch_tokens * hidden * bytes_per
    expert_flops = 4 * tail_tokens * hidden * expert_ffn * local_experts / parallel.etp
    expert_bytes = tail_tokens * hidden * bytes_per * local_experts + 2 * hidden * expert_ffn * bytes_per * local_experts / parallel.etp
    return [
        OperatorSpec(
            name="moe_router",
            op_type="router",
            dtype="fp32",
            role="moe_router",
            shape={"tokens": tokens, "experts": model.num_experts, "topk": topk},
            flops=2 * tokens * hidden * model.num_experts,
            read_bytes=tokens * hidden * 2,
            write_bytes=tokens * model.num_experts * 4,
        ),
        OperatorSpec(
            name="moe_dispatch_pack",
            op_type="moe_dispatch_pack",
            dtype=workload.dtype,
            role="moe_dispatch",
            shape={"tokens": dispatch_tokens, "hidden": hidden},
            read_bytes=dispatch_bytes,
            write_bytes=dispatch_bytes,
            temp_bytes=dispatch_bytes,
        ),
        OperatorSpec(
            name="moe_dispatch_alltoall",
            op_type="collective",
            dtype=workload.dtype,
            role="moe_dispatch",
            shape={"tokens": dispatch_tokens, "hidden": hidden},
            communication_bytes=dispatch_bytes,
            collective_type="alltoall",
        ),
        OperatorSpec(
            name="moe_expert_fprop_gemm",
            op_type="gemm",
            dtype=workload.dtype,
            role="moe_expert_fprop",
            shape={"m": tail_tokens, "n": expert_ffn / parallel.etp, "k": hidden, "local_experts": local_experts},
            flops=expert_flops,
            read_bytes=expert_bytes,
            write_bytes=tail_tokens * expert_ffn * bytes_per * local_experts / parallel.etp,
            metadata={"avg_tokens_per_expert": avg_tokens_per_expert, "tail_tokens_per_expert": tail_tokens},
        ),
        OperatorSpec(
            name="moe_combine_alltoall",
            op_type="collective",
            dtype=workload.dtype,
            role="moe_combine",
            shape={"tokens": tokens * topk * workload.moe_combine_imbalance_ratio, "hidden": hidden},
            communication_bytes=tokens * topk * workload.moe_combine_imbalance_ratio * hidden * bytes_per,
            collective_type="alltoall",
        ),
        OperatorSpec(
            name="moe_expert_wgrad_gemm",
            op_type="gemm",
            dtype=workload.dtype,
            role="moe_expert_wgrad",
            shape={"m": hidden, "n": expert_ffn / parallel.etp, "k": tail_tokens, "local_experts": local_experts},
            flops=expert_flops,
            read_bytes=expert_bytes,
            write_bytes=2 * hidden * expert_ffn * bytes_per * local_experts / parallel.etp,
        ),
    ]


def normalization_ops(model: ModelSpec, workload: WorkloadSpec, parallel: ParallelConfig) -> list[OperatorSpec]:
    tokens = workload.tokens_per_microbatch / parallel.cp
    hidden = model.hidden_size
    bytes_per = dtype_bytes(workload.dtype)
    return [
        OperatorSpec(
            name="rmsnorm",
            op_type="rmsnorm",
            dtype=workload.dtype,
            role="norm",
            shape={"tokens": tokens, "hidden": hidden},
            flops=5 * tokens * hidden,
            read_bytes=tokens * hidden * bytes_per,
            write_bytes=tokens * hidden * bytes_per,
        )
    ]


def layer_ops(model: ModelSpec, workload: WorkloadSpec, parallel: ParallelConfig, is_moe_layer: bool) -> list[OperatorSpec]:
    ops = []
    ops.extend(normalization_ops(model, workload, parallel))
    ops.extend(attention_ops(model, workload, parallel))
    ops.extend(_tp_comm_ops(model, workload, parallel))
    ops.extend(normalization_ops(model, workload, parallel))
    ops.extend(moe_ops(model, workload, parallel) if is_moe_layer else dense_mlp_ops(model, workload, parallel))
    ops.extend(_tp_comm_ops(model, workload, parallel))
    ops.extend(_cp_comm_ops(model, workload, parallel))
    return ops


def _tp_comm_ops(model: ModelSpec, workload: WorkloadSpec, parallel: ParallelConfig) -> list[OperatorSpec]:
    if parallel.tp <= 1:
        return []
    bytes_per = dtype_bytes(workload.dtype)
    bytes_count = workload.tokens_per_microbatch * model.hidden_size * bytes_per / parallel.cp
    return [
        OperatorSpec(
            name="tp_reduce_scatter",
            op_type="collective",
            dtype=workload.dtype,
            role="tp_comm",
            shape={"group_size": parallel.tp},
            communication_bytes=bytes_count,
            collective_type="reduce_scatter",
        )
    ]


def _cp_comm_ops(model: ModelSpec, workload: WorkloadSpec, parallel: ParallelConfig) -> list[OperatorSpec]:
    if parallel.cp <= 1:
        return []
    bytes_per = dtype_bytes(workload.dtype)
    bytes_count = workload.tokens_per_microbatch * model.hidden_size * bytes_per / parallel.cp
    return [
        OperatorSpec(
            name="cp_attention_comm",
            op_type="collective",
            dtype=workload.dtype,
            role="cp_comm",
            shape={"group_size": parallel.cp},
            communication_bytes=bytes_count,
            collective_type="allgather",
        )
    ]
