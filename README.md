# Training Simulator

CPU-only simulator for searching distributed training strategies for large Transformer and MoE models. The initial target is Megatron-LM / Megatron Core style GPT and MoE training, including tensor parallelism, pipeline parallelism, context parallelism, expert parallelism, recompute-sensitive memory estimates, MoE token imbalance, EP All-to-All overlap, and delayed expert wgrad overlap.

This is an early modeling framework, not a replacement for cluster benchmarking. The design goal is to make the default theoretical model useful, then let measured kernel and communication profiles override individual operators until predictions approach real throughput.

## What It Models

- Strategy enumeration for `TP / PP / CP / EP / ETP / DP / VPP`.
- Hugging Face `config.json` parser for dense and MoE Transformer configs.
- Operator-level graph expansion for attention, RMSNorm, dense MLP, MoE router, MoE dispatch/combine, expert GEMMs, TP/CP/EP communication, and DP communication.
- Default roofline model:
  - compute-bound estimate from FLOPs and effective hardware TFLOPS
  - memory-bound estimate from bytes and effective HBM bandwidth
  - network-bound estimate from collective bytes, topology, group size, and collective type
- User operator overrides through JSON profiles.
- MoE routing imbalance knobs:
  - dispatch imbalance
  - combine imbalance
  - expert compute tail imbalance
- Megatron MoE overlap knobs:
  - `--overlap-moe-expert-parallel-comm`
  - `--delay-wgrad-compute`
  - `CUDA_DEVICE_MAX_CONNECTIONS`
- Pipeline stage imbalance and a simple 1F1B/VPP timeline estimate.
- HTML report with strategy comparison, memory breakdown, communication timing, and operator breakdown.

## Quick Start

Run the CPU-only unit tests:

```bash
python -m unittest discover -s tests
```

Run a small search:

```bash
python -m training_simulator.cli \
  --model-config examples/qwen3_235b_a22b_config.json \
  --num-gpus 64 \
  --gpus-per-node 8 \
  --seq-len 8192 \
  --global-batch-size 64 \
  --strategy-space examples/small_search_space.json \
  --operator-profile examples/operator_profile.json \
  --top-k 10 \
  --html-report reports/qwen3_64_h200.html
```

For a 4000 GPU H200 what-if search, start with a constrained search space first. Full enumeration across every dimension can be large.

```bash
python -m training_simulator.cli \
  --model-config examples/qwen3_235b_a22b_config.json \
  --num-gpus 4000 \
  --gpus-per-node 8 \
  --seq-len 8192 \
  --global-batch-size 4000 \
  --strategy-space examples/small_search_space.json \
  --top-k 20 \
  --html-report reports/qwen3_4000_h200.html
```

## Operator Overrides

The simulator uses a default theoretical roofline model unless a matching override is supplied.

```json
{
  "name": "example_h200_qwen3_calibration",
  "operator_overrides": [
    {
      "name": "fp8_expert_wgrad_calibrated",
      "match": {
        "op_type": "gemm",
        "role": "moe_expert_wgrad",
        "dtype": "fp8"
      },
      "tflops": 1180,
      "min_latency_us": 20
    },
    {
      "name": "ep_alltoall_cross_node_calibrated",
      "match": {
        "op_type": "collective",
        "collective_type": "alltoall"
      },
      "network_bandwidth_gbps": 1800,
      "launch_overhead_us": 10
    }
  ]
}
```

Match priority is specificity-based. If no override matches, the operator is estimated by the default roofline model.

## Current Limitations

The current implementation is an MVP. Important next steps for higher fidelity:

- Rank mapping and topology-aware process group placement.
- NCCL algorithm/protocol curves instead of a single bandwidth model.
- Event-level stream scheduler with SM, HBM, NVLink, NIC, and copy-engine resource constraints.
- Real Megatron timer, Nsight Systems, and NCCL log calibration.
- MoE routing distribution or trace input, instead of only scalar imbalance ratios.
- More accurate FlashAttention / Transformer Engine kernel models.
- Custom pipeline layout search compatible with Megatron `--pipeline-model-parallel-layout`.
- Data loader, checkpoint, validation, and host-side stalls for end-to-end throughput.

## References

Megatron / NVIDIA:

- [NVIDIA Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
- [Megatron Core Developer Guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/)
- [Megatron Core MoE](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/moe.html)
- [Megatron Core Parallelism Guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html)
- [Megatron Core Custom Pipeline Model Parallel Layout](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/pipeline_parallel_layout.html)
- [Megatron Core Fine-Grained Activation Offloading](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/fine_grained_activation_offloading.html)
- [NVIDIA NCCL Environment Variables](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)
- [NVIDIA H200 Tensor Core GPU](https://www.nvidia.com/en-us/data-center/h200/)

Model config:

- [Qwen3-235B-A22B-Instruct-2507-FP8 config.json](https://huggingface.co/Qwen/Qwen3-235B-A22B-Instruct-2507-FP8/blob/main/config.json)

Papers and systems:

- [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053)
- [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473)
- [GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism](https://arxiv.org/abs/1811.06965)
- [PipeDream: Generalized Pipeline Parallelism for DNN Training](https://arxiv.org/abs/1806.03377)
- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)
- [GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding](https://arxiv.org/abs/2006.16668)
- [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)
- [DeepSpeed-MoE](https://arxiv.org/abs/2201.05596)
- [Tutel: Adaptive Mixture-of-Experts at Scale](https://arxiv.org/abs/2206.03382)
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
- [Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed Deep Learning](https://arxiv.org/abs/2201.12023)
- [FlexFlow: Beyond Data and Model Parallelism for Deep Neural Networks](https://arxiv.org/abs/1807.05358)
- [Demystifying NCCL](https://arxiv.org/abs/2507.04786)
