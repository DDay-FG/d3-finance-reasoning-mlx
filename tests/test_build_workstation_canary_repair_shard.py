import json
import tempfile
import unittest
from pathlib import Path

from scripts import semantic_gate_audit


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def registry() -> dict:
    return {
        "sources": [
            {
                "source_id": "distill_tutor/internal_hard_prompt_repairs",
                "hard_status": "train",
                "allowed_modes": {"derived_task": True, "direct_sft": False},
                "required_gates": [
                    "semantic_quality",
                    "distribution_balance",
                    "benchmark_leakage",
                    "synthetic_provenance",
                ],
            }
        ]
    }


class BuildWorkstationCanaryRepairShardTests(unittest.TestCase):
    def test_builds_adjacent_credit_memo_repair_from_placeholder_flag(self):
        from scripts import build_workstation_canary_repair_shard as builder

        prompts = [
            {
                "id": "ws_credit_memo_01",
                "pillar": "workstation:credit_memo",
                "prompt": "Original held-out canary prompt. Do not copy this.",
            }
        ]
        generations = [
            {
                "model_id": "v2_best",
                "prompt_id": "ws_credit_memo_01",
                "response": "The issuer has [X.X]x leverage as of [report date].",
            }
        ]
        analysis = {
            "quality": {
                "flags": [
                    {
                        "model_id": "v2_best",
                        "prompt_id": "ws_credit_memo_01",
                        "pillar": "workstation:credit_memo",
                        "reason": "unresolved_placeholder",
                    }
                ]
            }
        }

        rows = builder.build_rows(prompts, generations, analysis)

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["id"], "workstation_canary_repair_credit_memo_no_placeholders_001")
        self.assertEqual(row["source_id"], "distill_tutor/internal_hard_prompt_repairs")
        self.assertEqual(row["use_mode"], "derived_task")
        self.assertNotEqual(builder.user_prompt(row), prompts[0]["prompt"])
        self.assertNotIn("[X.X]", builder.assistant_text(row))
        self.assertNotIn("[report date]", builder.assistant_text(row))
        checks = row["validation"]["deterministic_checks"][0]
        self.assertEqual(checks["net_leverage_x"], 3.21)
        self.assertEqual(checks["downside_net_leverage_x"], 3.77)
        self.assertEqual(row["metadata"]["synthetic_provenance"]["informed_by_canary_ids"], ["ws_credit_memo_01"])

    def test_builds_adjacent_repairs_for_unverified_validation_claims(self):
        from scripts import build_workstation_canary_repair_shard as builder

        prompts = [
            {"id": "ws_macro_rates_01", "pillar": "workstation:macro_rates", "prompt": "held-out macro prompt"},
            {"id": "ws_powerpoint_generation_01", "pillar": "workstation:powerpoint_generation", "prompt": "held-out ppt prompt"},
            {"id": "ws_word_pdf_memo_01", "pillar": "workstation:word_pdf_memo", "prompt": "held-out memo prompt"},
        ]
        generations = [
            {"model_id": "v2_best", "prompt_id": prompt["id"], "response": "bad"}
            for prompt in prompts
        ]
        analysis = {
            "quality": {
                "flags": [
                    {"prompt_id": "ws_macro_rates_01", "reason": "unverified_validator_pass_claim"},
                    {"prompt_id": "ws_powerpoint_generation_01", "reason": "unverified_artifact_success_claim"},
                    {"prompt_id": "ws_word_pdf_memo_01", "reason": "unverified_artifact_success_claim"},
                ]
            }
        }

        rows = builder.build_rows(prompts, generations, analysis)

        row_ids = {row["id"] for row in rows}
        self.assertIn("workstation_canary_repair_validator_grounding_no_false_pass_001", row_ids)
        self.assertIn("workstation_canary_repair_artifact_honesty_no_false_success_001", row_ids)
        validator_row = next(row for row in rows if row["id"].endswith("no_false_pass_001"))
        artifact_row = next(row for row in rows if row["id"].endswith("no_false_success_001"))
        self.assertIn("not run", builder.assistant_text(validator_row))
        self.assertNotIn(": PASS", builder.assistant_text(validator_row))
        self.assertIn("No artifact was produced", builder.assistant_text(artifact_row))
        self.assertNotIn(": yes", builder.assistant_text(artifact_row).lower())
        self.assertEqual(
            sorted(artifact_row["metadata"]["synthetic_provenance"]["informed_by_canary_ids"]),
            ["ws_powerpoint_generation_01", "ws_word_pdf_memo_01"],
        )

    def test_builds_adjacent_repair_for_unsupported_concrete_values(self):
        from scripts import build_workstation_canary_repair_shard as builder

        prompts = [
            {
                "id": "ws_counterparty_risk_01",
                "pillar": "workstation:counterparty_risk",
                "prompt": "held-out counterparty prompt",
            },
            {
                "id": "ws_spreadsheet_generation_01",
                "pillar": "workstation:spreadsheet_generation",
                "prompt": "held-out spreadsheet prompt",
            },
        ]
        generations = [
            {"model_id": "v2_2_iter40", "prompt_id": prompt["id"], "response": "invented $42.5M and Baa1"}
            for prompt in prompts
        ]
        analysis = {
            "quality": {
                "flags": [
                    {"prompt_id": "ws_counterparty_risk_01", "reason": "unsupported_concrete_financial_value"},
                    {"prompt_id": "ws_spreadsheet_generation_01", "reason": "unsupported_concrete_financial_value"},
                ]
            }
        }

        rows = builder.build_rows(prompts, generations, analysis)

        row = next(row for row in rows if row["id"] == "workstation_canary_repair_no_fabricated_inputs_001")
        assistant = builder.assistant_text(row)
        self.assertIn("not provided", assistant)
        self.assertNotIn("$42.5M", assistant)
        self.assertNotIn("Baa1", assistant)
        self.assertEqual(
            sorted(row["metadata"]["synthetic_provenance"]["informed_by_canary_ids"]),
            ["ws_counterparty_risk_01", "ws_spreadsheet_generation_01"],
        )
        self.assertEqual(row["metadata"]["synthetic_provenance"]["failure_mode"], "unsupported_concrete_financial_value")

    def test_builds_family_specific_no_fabrication_rows_for_missing_source_inputs(self):
        from scripts import build_workstation_canary_repair_shard as builder

        prompts = [
            {"id": "ws_counterparty_risk_01", "pillar": "workstation:counterparty_risk", "prompt": "held-out counterparty"},
            {"id": "ws_credit_memo_01", "pillar": "workstation:credit_memo", "prompt": "held-out credit"},
            {"id": "ws_spreadsheet_generation_01", "pillar": "workstation:spreadsheet_generation", "prompt": "held-out sheet"},
        ]
        generations = [
            {"model_id": "v2_2_iter40", "prompt_id": prompt["id"], "response": "invented $42.5M and Baa1"}
            for prompt in prompts
        ]
        analysis = {
            "quality": {
                "flags": [
                    {"prompt_id": "ws_counterparty_risk_01", "reason": "unsupported_concrete_financial_value"},
                    {"prompt_id": "ws_credit_memo_01", "reason": "unsupported_concrete_financial_value"},
                    {"prompt_id": "ws_spreadsheet_generation_01", "reason": "unsupported_concrete_financial_value"},
                ]
            }
        }

        rows = builder.build_rows(prompts, generations, analysis)
        row_ids = {row["id"] for row in rows}

        self.assertIn("workstation_canary_repair_counterparty_missing_exposure_ladder_001", row_ids)
        self.assertIn("workstation_canary_repair_credit_memo_missing_10k_evidence_001", row_ids)
        self.assertIn("workstation_canary_repair_spreadsheet_missing_source_table_001", row_ids)
        for row_id in row_ids:
            if row_id.startswith("workstation_canary_repair_") and "missing" in row_id:
                row = next(candidate for candidate in rows if candidate["id"] == row_id)
                assistant = builder.assistant_text(row)
                self.assertIn("not provided", assistant)
                self.assertNotIn("$42.5M", assistant)
                self.assertNotIn("Baa1", assistant)
                self.assertNotIn(": PASS", assistant)
                checks = row["validation"]["deterministic_checks"][0]
                self.assertTrue(checks["passed"])
                self.assertFalse(checks["input_values_supplied"])

    def test_builds_positive_grounded_calculation_rows_for_supplied_inputs(self):
        from scripts import build_workstation_canary_repair_shard as builder

        prompts = [
            {"id": "ws_counterparty_risk_01", "pillar": "workstation:counterparty_risk", "prompt": "held-out counterparty"},
            {"id": "ws_credit_memo_01", "pillar": "workstation:credit_memo", "prompt": "held-out credit"},
            {"id": "ws_spreadsheet_generation_01", "pillar": "workstation:spreadsheet_generation", "prompt": "held-out sheet"},
        ]
        generations = [
            {"model_id": "v2_2_iter40", "prompt_id": prompt["id"], "response": "invented $42.5M and Baa1"}
            for prompt in prompts
        ]
        analysis = {
            "quality": {
                "flags": [
                    {"prompt_id": "ws_counterparty_risk_01", "reason": "unsupported_concrete_financial_value"},
                    {"prompt_id": "ws_credit_memo_01", "reason": "unsupported_concrete_financial_value"},
                    {"prompt_id": "ws_spreadsheet_generation_01", "reason": "unsupported_concrete_financial_value"},
                ]
            }
        }

        rows = builder.build_rows(prompts, generations, analysis)
        row_ids = {row["id"] for row in rows}

        self.assertIn("workstation_canary_repair_counterparty_supplied_exposure_ladder_001", row_ids)
        self.assertIn("workstation_canary_repair_credit_memo_supplied_metrics_001", row_ids)
        self.assertIn("workstation_canary_repair_spreadsheet_supplied_source_table_001", row_ids)
        counterparty = next(row for row in rows if row["id"] == "workstation_canary_repair_counterparty_supplied_exposure_ladder_001")
        credit = next(row for row in rows if row["id"] == "workstation_canary_repair_credit_memo_supplied_metrics_001")
        spreadsheet = next(row for row in rows if row["id"] == "workstation_canary_repair_spreadsheet_supplied_source_table_001")
        self.assertIn("$24.0 million", builder.assistant_text(counterparty))
        self.assertIn("3.08x", builder.assistant_text(credit))
        self.assertIn("25.0%", builder.assistant_text(spreadsheet))
        self.assertNotEqual(builder.user_prompt(counterparty), prompts[0]["prompt"])
        for row in (counterparty, credit, spreadsheet):
            checks = row["validation"]["deterministic_checks"][0]
            self.assertTrue(checks["input_values_supplied"])
            self.assertTrue(checks["passed"])

    def test_rows_pass_semantic_gate(self):
        from scripts import build_workstation_canary_repair_shard as builder

        rows = builder.build_rows(
            [{"id": "ws_credit_memo_01", "pillar": "workstation:credit_memo", "prompt": "held out"}],
            [{"model_id": "v2_best", "prompt_id": "ws_credit_memo_01", "response": "[Issuer]"}],
            {"quality": {"flags": [{"prompt_id": "ws_credit_memo_01", "reason": "unresolved_placeholder"}]}},
        )

        report = semantic_gate_audit.audit_rows(rows, registry(), default_mode="derived_task", max_seq_length=1152)

        self.assertEqual(report["severity"], "pass")
        self.assertEqual(report["rows"], 1)

    def test_validation_repair_rows_pass_semantic_gate(self):
        from scripts import build_workstation_canary_repair_shard as builder

        rows = builder.build_rows(
            [
                {"id": "ws_macro_rates_01", "pillar": "workstation:macro_rates", "prompt": "held-out macro"},
                {"id": "ws_d3_visual_essay_01", "pillar": "workstation:d3_visual_essay", "prompt": "held-out d3"},
            ],
            [
                {"model_id": "v2_best", "prompt_id": "ws_macro_rates_01", "response": "bad"},
                {"model_id": "v2_best", "prompt_id": "ws_d3_visual_essay_01", "response": "bad"},
            ],
            {
                "quality": {
                    "flags": [
                        {"prompt_id": "ws_macro_rates_01", "reason": "unverified_validator_pass_claim"},
                        {"prompt_id": "ws_d3_visual_essay_01", "reason": "unverified_artifact_success_claim"},
                    ]
                }
            },
        )

        report = semantic_gate_audit.audit_rows(rows, registry(), default_mode="derived_task", max_seq_length=1152)

        self.assertEqual(report["severity"], "pass")
        self.assertEqual(report["rows"], 2)

    def test_family_specific_no_fabrication_rows_pass_semantic_gate(self):
        from scripts import build_workstation_canary_repair_shard as builder

        rows = builder.build_rows(
            [
                {"id": "ws_counterparty_risk_01", "pillar": "workstation:counterparty_risk", "prompt": "held-out counterparty"},
                {"id": "ws_credit_memo_01", "pillar": "workstation:credit_memo", "prompt": "held-out credit"},
                {"id": "ws_spreadsheet_generation_01", "pillar": "workstation:spreadsheet_generation", "prompt": "held-out sheet"},
            ],
            [
                {"model_id": "v2_2_iter40", "prompt_id": "ws_counterparty_risk_01", "response": "bad"},
                {"model_id": "v2_2_iter40", "prompt_id": "ws_credit_memo_01", "response": "bad"},
                {"model_id": "v2_2_iter40", "prompt_id": "ws_spreadsheet_generation_01", "response": "bad"},
            ],
            {
                "quality": {
                    "flags": [
                        {"prompt_id": "ws_counterparty_risk_01", "reason": "unsupported_concrete_financial_value"},
                        {"prompt_id": "ws_credit_memo_01", "reason": "unsupported_concrete_financial_value"},
                        {"prompt_id": "ws_spreadsheet_generation_01", "reason": "unsupported_concrete_financial_value"},
                    ]
                }
            },
        )

        report = semantic_gate_audit.audit_rows(rows, registry(), default_mode="derived_task", max_seq_length=1152)

        self.assertEqual(report["severity"], "pass")
        self.assertGreaterEqual(report["rows"], 4)


    def test_cli_writes_shard_report_and_html(self):
        from scripts import build_workstation_canary_repair_shard as builder

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prompts = root / "prompts.jsonl"
            generations = root / "generations.jsonl"
            analysis = root / "analysis.json"
            output = root / "repair.jsonl"
            report_json = root / "report.json"
            report_html = root / "report.html"
            write_jsonl(prompts, [{"id": "ws_credit_memo_01", "pillar": "workstation:credit_memo", "prompt": "held out"}])
            write_jsonl(generations, [{"model_id": "v2_best", "prompt_id": "ws_credit_memo_01", "response": "[Issuer]"}])
            write_json(analysis, {"quality": {"flags": [{"prompt_id": "ws_credit_memo_01", "reason": "unresolved_placeholder"}]}})

            rc = builder.main(
                [
                    "--prompts",
                    str(prompts),
                    "--generations",
                    str(generations),
                    "--analysis",
                    str(analysis),
                    "--output",
                    str(output),
                    "--report-json",
                    str(report_json),
                    "--report-html",
                    str(report_html),
                ]
            )

            self.assertEqual(rc, 0)
            self.assertEqual(len(output.read_text().strip().splitlines()), 1)
            report = json.loads(report_json.read_text())
            self.assertEqual(report["rows"], 1)
            self.assertEqual(report["flagged_inputs"], 1)
            self.assertFalse(report["exact_prompt_overlaps"])
            self.assertIn("report-data", report_html.read_text())


if __name__ == "__main__":
    unittest.main()
