from __future__ import annotations

from pathlib import Path
import unittest

from training_simulator.cost_model.throughput import estimate_strategy
from training_simulator.performance.overrides import PerformanceProfile
from training_simulator.performance.roofline import RooflinePerformanceModel
from training_simulator.reports.html import write_html_report
from training_simulator.specs.hardware import HardwareSpec, TopologySpec
from training_simulator.specs.model import ModelSpec
from training_simulator.specs.workload import WorkloadSpec
from training_simulator.strategy.enumerator import SearchSpace, enumerate_strategies


ROOT = Path(__file__).resolve().parents[1]


class SimulatorTest(unittest.TestCase):
    def test_hf_config_parser_reads_qwen_moe_fields(self):
        model = ModelSpec.from_hf_config(ROOT / "examples" / "qwen3_235b_a22b_config.json")
        self.assertEqual(model.num_layers, 94)
        self.assertEqual(model.num_experts, 128)
        self.assertEqual(model.num_experts_per_tok, 8)
        self.assertTrue(model.is_moe)

    def test_strategy_enumerator_filters_invalid_divisibility(self):
        model = ModelSpec.from_hf_config(ROOT / "examples" / "qwen3_235b_a22b_config.json")
        space = SearchSpace(tp=(3, 4), pp=(1,), cp=(1,), ep=(8,), etp=(1,), vpp=(1,), ep_a2a_overlap=(False,), delay_wgrad_compute=(False,))
        candidates = enumerate_strategies(model, 32, space)
        self.assertTrue(candidates)
        self.assertTrue(all(candidate.parallel.tp == 4 for candidate in candidates))

    def test_operator_override_is_used_in_estimate(self):
        model = ModelSpec.from_hf_config(ROOT / "examples" / "qwen3_235b_a22b_config.json")
        hardware = HardwareSpec.h200_sxm()
        topology = TopologySpec(num_gpus=64, gpus_per_node=8, ib_bandwidth_gbps_per_node=3200)
        workload = WorkloadSpec(seq_len=1024, micro_batch_size=1, global_batch_size=64)
        profile = PerformanceProfile.from_json(ROOT / "examples" / "operator_profile.json")
        perf_model = RooflinePerformanceModel(hardware, topology, profile)
        candidate = enumerate_strategies(
            model,
            64,
            SearchSpace(tp=(1,), pp=(1,), cp=(1,), ep=(8,), etp=(1,), vpp=(1,), ep_a2a_overlap=(False,), delay_wgrad_compute=(False,)),
        )[0]
        result = estimate_strategy(model, workload, hardware, topology, candidate, perf_model)
        self.assertTrue(any(op.source.startswith("user_override") for op in result.operator_estimates))

    def test_moe_imbalance_changes_throughput(self):
        model = ModelSpec.from_hf_config(ROOT / "examples" / "qwen3_235b_a22b_config.json")
        hardware = HardwareSpec.h200_sxm()
        topology = TopologySpec(num_gpus=64, gpus_per_node=8, ib_bandwidth_gbps_per_node=3200)
        candidate = enumerate_strategies(
            model,
            64,
            SearchSpace(tp=(1,), pp=(1,), cp=(1,), ep=(8,), etp=(1,), vpp=(1,), ep_a2a_overlap=(True,), delay_wgrad_compute=(True,), cuda_device_max_connections=(16,)),
        )[0]
        perf_model = RooflinePerformanceModel(hardware, topology)
        balanced = estimate_strategy(model, WorkloadSpec(seq_len=1024, micro_batch_size=1, global_batch_size=64, moe_expert_compute_imbalance_ratio=1.0), hardware, topology, candidate, perf_model)
        imbalanced = estimate_strategy(model, WorkloadSpec(seq_len=1024, micro_batch_size=1, global_batch_size=64, moe_expert_compute_imbalance_ratio=1.5), hardware, topology, candidate, perf_model)
        self.assertGreater(balanced.tokens_per_second, imbalanced.tokens_per_second)

    def test_html_report_is_written(self):
        model = ModelSpec.from_hf_config(ROOT / "examples" / "qwen3_235b_a22b_config.json")
        hardware = HardwareSpec.h200_sxm()
        topology = TopologySpec(num_gpus=16, gpus_per_node=8, ib_bandwidth_gbps_per_node=3200)
        workload = WorkloadSpec(seq_len=512, micro_batch_size=1, global_batch_size=16)
        candidate = enumerate_strategies(
            model,
            16,
            SearchSpace(tp=(1,), pp=(1,), cp=(1,), ep=(8,), etp=(1,), vpp=(1,), ep_a2a_overlap=(False,), delay_wgrad_compute=(False,)),
        )[0]
        result = estimate_strategy(model, workload, hardware, topology, candidate, RooflinePerformanceModel(hardware, topology))
        output = ROOT / "tmp_test_report.html"
        try:
            write_html_report(output, model, workload, [result])
            self.assertTrue(output.exists())
            self.assertIn("Strategy Comparison", output.read_text(encoding="utf-8"))
        finally:
            if output.exists():
                output.unlink()


if __name__ == "__main__":
    unittest.main()
