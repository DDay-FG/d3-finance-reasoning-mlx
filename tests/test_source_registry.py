import json
import tempfile
import unittest
from pathlib import Path

from scripts import source_registry


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")


class SourceRegistryTests(unittest.TestCase):
    def test_registry_maps_sources_to_hard_status_and_allowed_modes(self):
        source_report = {
            "records": [
                {
                    "repo_id": "macrolens/MacroLens",
                    "url": "https://huggingface.co/datasets/macrolens/MacroLens",
                    "license": "cc-by-4.0",
                    "score": {"recommendation": "candidate_use_after_sample_audit", "category": "macro_finance_reasoning"},
                },
                {
                    "repo_id": "FinWorkBench/Finch",
                    "url": "https://huggingface.co/datasets/FinWorkBench/Finch",
                    "license": "cc-by-3.0",
                    "score": {"recommendation": "eval_and_repair_seed", "category": "finance_benchmark_qa"},
                },
                {
                    "repo_id": "openai/gdpval",
                    "url": "https://huggingface.co/datasets/openai/gdpval",
                    "license": None,
                    "score": {"recommendation": "eval_only_do_not_train", "category": "professional_eval"},
                },
                {
                    "repo_id": "Jackrong/Claude-opus-4.7-TraceInversion-5000x",
                    "url": "https://huggingface.co/datasets/Jackrong/Claude-opus-4.7-TraceInversion-5000x",
                    "license": "apache-2.0",
                    "score": {"recommendation": "reject", "category": "synthetic_reasoning_trace"},
                },
            ]
        }
        deep_report = {
            "records": [
                {
                    "repo_id": "macrolens/MacroLens",
                    "decision": {"decision": "derive_checked_tasks_only"},
                },
                {
                    "repo_id": "FinWorkBench/Finch",
                    "decision": {"decision": "eval_and_adjacent_repair_seed"},
                },
            ]
        }

        registry = source_registry.build_registry(source_report, deep_report)
        by_id = source_registry.registry_by_id(registry)

        self.assertEqual(by_id["macrolens/MacroLens"]["hard_status"], "train")
        self.assertFalse(by_id["macrolens/MacroLens"]["allowed_modes"]["direct_sft"])
        self.assertTrue(by_id["macrolens/MacroLens"]["allowed_modes"]["derived_task"])
        self.assertIn("point_in_time", by_id["macrolens/MacroLens"]["required_gates"])

        self.assertEqual(by_id["FinWorkBench/Finch"]["hard_status"], "eval_only")
        self.assertTrue(by_id["FinWorkBench/Finch"]["allowed_modes"]["adjacent_repair_seed"])
        self.assertFalse(by_id["FinWorkBench/Finch"]["allowed_modes"]["direct_sft"])

        self.assertEqual(by_id["openai/gdpval"]["hard_status"], "eval_only")
        self.assertEqual(by_id["Jackrong/Claude-opus-4.7-TraceInversion-5000x"]["hard_status"], "reject")
        self.assertIn("official/sec_edgar", by_id)
        self.assertIn("public/cftc_occ_rates_derivatives_reference", by_id)
        self.assertIn("public/lbo_moic_irr_formula_reference", by_id)
        self.assertIn("public/private_fund_performance_formula_reference", by_id)
        self.assertIn("public/bond_ytm_formula_reference", by_id)
        bond_ref = by_id["public/bond_ytm_formula_reference"]
        self.assertEqual(bond_ref["hard_status"], "train")
        self.assertTrue(bond_ref["allowed_modes"]["retrieval_training"])
        self.assertFalse(bond_ref["allowed_modes"]["direct_sft"])
        self.assertIn("citation_span", bond_ref["required_gates"])
        self.assertIn("deterministic_answer_validation", bond_ref["required_gates"])
        fund_ref = by_id["public/private_fund_performance_formula_reference"]
        self.assertEqual(fund_ref["hard_status"], "train")
        self.assertTrue(fund_ref["allowed_modes"]["retrieval_training"])
        self.assertFalse(fund_ref["allowed_modes"]["direct_sft"])
        self.assertIn("citation_span", fund_ref["required_gates"])
        self.assertIn("deterministic_answer_validation", fund_ref["required_gates"])
        lbo_ref = by_id["public/lbo_moic_irr_formula_reference"]
        self.assertEqual(lbo_ref["hard_status"], "train")
        self.assertTrue(lbo_ref["allowed_modes"]["retrieval_training"])
        self.assertFalse(lbo_ref["allowed_modes"]["direct_sft"])
        self.assertIn("citation_span", lbo_ref["required_gates"])
        self.assertIn("deterministic_answer_validation", lbo_ref["required_gates"])
        rates_ref = by_id["public/cftc_occ_rates_derivatives_reference"]
        self.assertEqual(rates_ref["hard_status"], "train")
        self.assertTrue(rates_ref["allowed_modes"]["retrieval_training"])
        self.assertFalse(rates_ref["allowed_modes"]["direct_sft"])
        self.assertIn("citation_span", rates_ref["required_gates"])
        self.assertIn("license_review", rates_ref["required_gates"])
        self.assertEqual(by_id["distill_tutor/internal_hard_prompt_repairs"]["hard_status"], "train")
        self.assertTrue(by_id["distill_tutor/internal_hard_prompt_repairs"]["allowed_modes"]["derived_task"])
        self.assertFalse(by_id["distill_tutor/internal_hard_prompt_repairs"]["allowed_modes"]["direct_sft"])
        self.assertIn("synthetic_provenance", by_id["distill_tutor/internal_hard_prompt_repairs"]["required_gates"])

    def test_training_guard_fails_closed_for_eval_only_unknown_and_missing_gates(self):
        registry = {
            "sources": [
                {
                    "source_id": "macrolens/MacroLens",
                    "hard_status": "train",
                    "allowed_modes": {"direct_sft": False, "derived_task": True},
                    "required_gates": ["point_in_time", "deterministic_answer_validation"],
                },
                {
                    "source_id": "FinWorkBench/Finch",
                    "hard_status": "eval_only",
                    "allowed_modes": {"direct_sft": False, "adjacent_repair_seed": True},
                    "required_gates": ["benchmark_leakage"],
                },
            ]
        }

        missing_gate = source_registry.check_training_request(
            registry,
            source_ids=["macrolens/MacroLens"],
            use_mode="derived_task",
            passed_gates=["point_in_time"],
        )
        self.assertEqual(missing_gate["severity"], "fail")
        self.assertIn("missing required gates", missing_gate["violations"][0]["reason"])

        eval_only_direct = source_registry.check_training_request(
            registry,
            source_ids=["FinWorkBench/Finch"],
            use_mode="direct_sft",
            passed_gates=["benchmark_leakage"],
        )
        self.assertEqual(eval_only_direct["severity"], "fail")

        unknown = source_registry.check_training_request(
            registry,
            source_ids=["not/a-real-source"],
            use_mode="derived_task",
            passed_gates=[],
        )
        self.assertEqual(unknown["severity"], "fail")
        self.assertEqual(unknown["violations"][0]["reason"], "unknown source")

        allowed = source_registry.check_training_request(
            registry,
            source_ids=["macrolens/MacroLens"],
            use_mode="derived_task",
            passed_gates=["point_in_time", "deterministic_answer_validation"],
        )
        self.assertEqual(allowed["severity"], "pass")

    def test_cli_build_and_check_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source_path = root / "source.json"
            deep_path = root / "deep.json"
            registry_path = root / "registry.json"
            report_path = root / "registry.html"
            check_path = root / "check.json"
            write_json(
                source_path,
                {
                    "records": [
                        {
                            "repo_id": "AgenticFinLab/PortBench-QA",
                            "url": "https://huggingface.co/datasets/AgenticFinLab/PortBench-QA",
                            "license": "apache-2.0",
                            "score": {"recommendation": "eval_and_repair_seed", "category": "finance_benchmark_qa"},
                        }
                    ]
                },
            )
            write_json(
                deep_path,
                {"records": [{"repo_id": "AgenticFinLab/PortBench-QA", "decision": {"decision": "eval_and_adjacent_repair_seed"}}]},
            )

            self.assertEqual(
                source_registry.main(
                    [
                        "build",
                        "--source-report",
                        str(source_path),
                        "--deep-report",
                        str(deep_path),
                        "--output-json",
                        str(registry_path),
                        "--output-html",
                        str(report_path),
                    ]
                ),
                0,
            )
            self.assertTrue(registry_path.exists())
            self.assertTrue(report_path.exists())

            rc = source_registry.main(
                [
                    "check",
                    "--registry",
                    str(registry_path),
                    "--source",
                    "AgenticFinLab/PortBench-QA",
                    "--mode",
                    "direct_sft",
                    "--gate",
                    "benchmark_leakage",
                    "--output",
                    str(check_path),
                ]
            )
            self.assertEqual(rc, 1)
            self.assertIn("direct_sft", check_path.read_text())


if __name__ == "__main__":
    unittest.main()
