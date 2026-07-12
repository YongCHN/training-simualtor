from __future__ import annotations

import argparse
import json
from pathlib import Path

from training_simulator.config import load_hardware, load_search_space, load_topology
from training_simulator.cost_model.throughput import estimate_strategy
from training_simulator.performance.overrides import PerformanceProfile
from training_simulator.performance.roofline import RooflinePerformanceModel
from training_simulator.reports.html import write_html_report
from training_simulator.specs.model import ModelSpec
from training_simulator.specs.workload import WorkloadSpec
from training_simulator.strategy.enumerator import SearchSpace, enumerate_strategies


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Search distributed training strategies for large Transformer/MoE models.")
    parser.add_argument("--model-config", required=True, help="Hugging Face config.json path")
    parser.add_argument("--hardware", help="Hardware JSON spec path. Defaults to H200 SXM.")
    parser.add_argument("--topology", help="Topology JSON spec path")
    parser.add_argument("--num-gpus", type=int, required=True)
    parser.add_argument("--gpus-per-node", type=int, default=8)
    parser.add_argument("--seq-len", type=int, required=True)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--global-batch-size", type=int, default=1024)
    parser.add_argument("--dtype", default="fp8")
    parser.add_argument("--moe-dispatch-imbalance-ratio", type=float, default=1.2)
    parser.add_argument("--moe-combine-imbalance-ratio", type=float, default=1.2)
    parser.add_argument("--moe-expert-compute-imbalance-ratio", type=float, default=1.25)
    parser.add_argument("--strategy-space", help="Search space JSON path")
    parser.add_argument("--operator-profile", help="Operator override profile JSON path")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--html-report", help="Output HTML report path")
    parser.add_argument("--json-output", help="Output machine-readable JSON results")
    args = parser.parse_args(argv)

    model = ModelSpec.from_hf_config(args.model_config)
    hardware = load_hardware(args.hardware)
    topology = load_topology(args.topology, args.num_gpus, args.gpus_per_node)
    search_space = load_search_space(args.strategy_space)
    if not args.strategy_space:
        search_space = SearchSpace(**{**search_space.__dict__, "micro_batch_size": (args.micro_batch_size,)})
    workload = WorkloadSpec(
        seq_len=args.seq_len,
        micro_batch_size=args.micro_batch_size,
        global_batch_size=args.global_batch_size,
        dtype=args.dtype,
        moe_dispatch_imbalance_ratio=args.moe_dispatch_imbalance_ratio,
        moe_combine_imbalance_ratio=args.moe_combine_imbalance_ratio,
        moe_expert_compute_imbalance_ratio=args.moe_expert_compute_imbalance_ratio,
    )
    profile = PerformanceProfile.from_json(args.operator_profile) if args.operator_profile else PerformanceProfile()
    perf_model = RooflinePerformanceModel(hardware=hardware, topology=topology, profile=profile)
    candidates = enumerate_strategies(model, args.num_gpus, search_space)
    results = [
        estimate_strategy(model, workload, hardware, topology, candidate, perf_model)
        for candidate in candidates
    ]
    valid_results = [result for result in results if result.peak_memory_gb <= hardware.memory_gb]
    ranked = sorted(valid_results or results, key=lambda item: item.tokens_per_second, reverse=True)[: args.top_k]
    _print_table(ranked)
    if args.html_report:
        write_html_report(args.html_report, model, workload, ranked)
        print(f"\nHTML report written to {Path(args.html_report).resolve()}")
    if args.json_output:
        rows = [result.as_row() | {"warnings": list(result.notes), "memory": result.memory.as_dict()} for result in ranked]
        Path(args.json_output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_output).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


def _print_table(results) -> None:
    header = "rank tp pp cp ep etp dp vpp conn ep_ov dly_wgrad tok/s step_ms mem_gb bottleneck"
    print(header)
    for idx, result in enumerate(results, 1):
        p = result.candidate.parallel
        o = result.candidate.overlap
        print(
            f"{idx:>4} {p.tp:>2} {p.pp:>2} {p.cp:>2} {p.ep:>3} {p.etp:>3} {p.dp:>3} {p.vpp:>3} "
            f"{o.cuda_device_max_connections:>4} {str(o.ep_a2a_overlap):>5} {str(o.delay_wgrad_compute):>9} "
            f"{result.tokens_per_second:>10.0f} {result.step_time_ms:>8.2f} {result.peak_memory_gb:>7.1f} {result.bottleneck}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
