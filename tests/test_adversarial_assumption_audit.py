import json
import tempfile
import unittest
from pathlib import Path


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


class AdversarialAssumptionAuditTests(unittest.TestCase):
    def test_audit_holds_training_merge_when_canary_is_incomplete_even_if_repair_gate_passes(self):
        from scripts import adversarial_assumption_audit

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            canary = root / "analysis.json"
            repair = root / "repair.json"
            gate = root / "gate.json"
            rollup = root / "rollup.json"
            ledger = root / "cost_ledger_eval.jsonl"
            write_json(canary, {"status": "incomplete", "expected_jobs": 10, "completed_jobs": 3, "missing_jobs": 7})
            write_json(repair, {"rows": 1, "exact_prompt_overlaps": [], "distribution_buckets": ["credit_memo_no_placeholder_calculation"]})
            write_json(gate, {"severity": "pass", "rows": 1, "violations": []})
            write_json(
                rollup,
                {
                    "decision": "hold_mlx",
                    "audit_count": 5,
                    "latest": {"training_processes": []},
                    "blockers": [{"process_key": "WindowServer", "seen_in_audits": 5, "max_cpu": 65.0}],
                },
            )
            write_text(ledger, "")

            report = adversarial_assumption_audit.build_report(
                canary_analysis=canary,
                repair_report=repair,
                semantic_gate=gate,
                contention_rollup=rollup,
                cost_ledger=ledger,
            )

            self.assertEqual(report["decision"], "hold_and_collect_more_evidence")
            self.assertFalse(report["training_merge_allowed"])
            finding_ids = {finding["id"] for finding in report["findings"]}
            self.assertIn("incomplete_canary_blocks_merge", finding_ids)
            self.assertIn("contention_is_not_model_failure", finding_ids)
            self.assertIn("api_budget_preserved", finding_ids)

    def test_audit_fails_training_merge_when_repair_gate_fails(self):
        from scripts import adversarial_assumption_audit

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            canary = root / "analysis.json"
            repair = root / "repair.json"
            gate = root / "gate.json"
            rollup = root / "rollup.json"
            ledger = root / "cost_ledger_eval.jsonl"
            write_json(canary, {"status": "complete", "expected_jobs": 10, "completed_jobs": 10, "missing_jobs": 0})
            write_json(repair, {"rows": 1, "exact_prompt_overlaps": [], "distribution_buckets": ["credit"]})
            write_json(gate, {"severity": "fail", "rows": 1, "violations": [{"row_id": "bad"}]})
            write_json(rollup, {"decision": "resume_mlx", "latest": {"training_processes": []}, "blockers": []})
            write_text(ledger, "")

            report = adversarial_assumption_audit.build_report(
                canary_analysis=canary,
                repair_report=repair,
                semantic_gate=gate,
                contention_rollup=rollup,
                cost_ledger=ledger,
            )

            self.assertEqual(report["decision"], "repair_data_not_trainable")
            self.assertFalse(report["training_merge_allowed"])
            self.assertIn("semantic_gate_blocks_merge", {finding["id"] for finding in report["findings"]})

    def test_cli_writes_json_and_html_report_data(self):
        from scripts import adversarial_assumption_audit

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            paths = {
                "canary": root / "analysis.json",
                "repair": root / "repair.json",
                "gate": root / "gate.json",
                "rollup": root / "rollup.json",
                "ledger": root / "cost_ledger_eval.jsonl",
                "out_json": root / "report.json",
                "out_html": root / "report.html",
            }
            write_json(paths["canary"], {"status": "incomplete", "expected_jobs": 10, "completed_jobs": 3, "missing_jobs": 7})
            write_json(paths["repair"], {"rows": 1, "exact_prompt_overlaps": []})
            write_json(paths["gate"], {"severity": "pass", "rows": 1, "violations": []})
            write_json(paths["rollup"], {"decision": "hold_mlx", "latest": {"training_processes": []}, "blockers": []})
            write_text(paths["ledger"], "")

            rc = adversarial_assumption_audit.main(
                [
                    "--canary-analysis",
                    str(paths["canary"]),
                    "--repair-report",
                    str(paths["repair"]),
                    "--semantic-gate",
                    str(paths["gate"]),
                    "--contention-rollup",
                    str(paths["rollup"]),
                    "--cost-ledger",
                    str(paths["ledger"]),
                    "--output-json",
                    str(paths["out_json"]),
                    "--output-html",
                    str(paths["out_html"]),
                ]
            )

            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(paths["out_json"].read_text())["decision"], "hold_and_collect_more_evidence")
            self.assertIn("report-data", paths["out_html"].read_text())

    def test_audit_surfaces_candidate_manifest_and_data_quality_context(self):
        from scripts import adversarial_assumption_audit

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            canary = root / "analysis.json"
            repair = root / "repair.json"
            gate = root / "gate.json"
            rollup = root / "rollup.json"
            ledger = root / "cost_ledger_eval.jsonl"
            manifest = root / "manifest.json"
            data_audit = root / "data-audit.json"
            write_json(canary, {"status": "complete", "expected_jobs": 10, "completed_jobs": 10, "missing_jobs": 0})
            write_json(repair, {"rows": 5, "exact_prompt_overlaps": []})
            write_json(gate, {"severity": "pass", "rows": 5, "violations": []})
            write_json(rollup, {"decision": "hold_mlx", "audit_count": 3, "latest": {"training_processes": []}, "blockers": []})
            write_text(ledger, "")
            write_json(
                manifest,
                {
                    "input_repair_rows": 5,
                    "accepted_repair_rows": 1,
                    "dropped_prompt_duplicates": 4,
                    "output_rows": 1147,
                },
            )
            write_json(data_audit, {"severity": "pass", "splits": {"train": {"rows": 1147}}, "overlaps": {}})

            report = adversarial_assumption_audit.build_report(
                canary_analysis=canary,
                repair_report=repair,
                semantic_gate=gate,
                contention_rollup=rollup,
                cost_ledger=ledger,
                candidate_manifest=manifest,
                candidate_data_audit=data_audit,
            )

            self.assertEqual(report["metrics"]["manifest_accepted_repair_rows"], 1)
            self.assertEqual(report["metrics"]["manifest_dropped_prompt_duplicates"], 4)
            self.assertEqual(report["metrics"]["candidate_data_audit"], "pass")
            finding_ids = {finding["id"] for finding in report["findings"]}
            self.assertIn("candidate_manifest_limits_incremental_signal", finding_ids)
            self.assertIn("candidate_data_quality_passed", finding_ids)

    def test_candidate_data_quality_failure_blocks_merge_ready_decision(self):
        from scripts import adversarial_assumption_audit

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            canary = root / "analysis.json"
            repair = root / "repair.json"
            gate = root / "gate.json"
            rollup = root / "rollup.json"
            ledger = root / "cost_ledger_eval.jsonl"
            data_audit = root / "data-audit.json"
            write_json(canary, {"status": "complete", "expected_jobs": 10, "completed_jobs": 10, "missing_jobs": 0})
            write_json(repair, {"rows": 1, "exact_prompt_overlaps": []})
            write_json(gate, {"severity": "pass", "rows": 1, "violations": []})
            write_json(rollup, {"decision": "resume_mlx", "audit_count": 3, "latest": {"training_processes": []}, "blockers": []})
            write_text(ledger, "")
            write_json(data_audit, {"severity": "fail", "splits": {"train": {"duplicate_prompts": 2}}, "overlaps": {}})

            report = adversarial_assumption_audit.build_report(
                canary_analysis=canary,
                repair_report=repair,
                semantic_gate=gate,
                contention_rollup=rollup,
                cost_ledger=ledger,
                candidate_data_audit=data_audit,
            )

            self.assertEqual(report["decision"], "repair_data_not_trainable")
            self.assertFalse(report["training_merge_allowed"])
            self.assertIn("candidate_data_quality_blocks_merge", {finding["id"] for finding in report["findings"]})

    def test_candidate_tail_budget_failure_blocks_smoke_even_when_data_quality_passes(self):
        from scripts import adversarial_assumption_audit

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            canary = root / "analysis.json"
            repair = root / "repair.json"
            gate = root / "gate.json"
            rollup = root / "rollup.json"
            ledger = root / "cost_ledger_eval.jsonl"
            data_audit = root / "data-audit.json"
            tail_audit = root / "tail-budget-audit.json"
            write_json(canary, {"status": "complete", "expected_jobs": 10, "completed_jobs": 10, "missing_jobs": 0})
            write_json(repair, {"rows": 1, "exact_prompt_overlaps": []})
            write_json(gate, {"severity": "pass", "rows": 1, "violations": []})
            write_json(rollup, {"decision": "resume_mlx", "audit_count": 3, "latest": {"training_processes": []}, "blockers": []})
            write_text(ledger, "")
            write_json(data_audit, {"severity": "pass", "splits": {"train": {"rows": 1150}}, "overlaps": {}})
            write_json(
                tail_audit,
                {
                    "severity": "fail",
                    "metrics": {
                        "over_max_seq_rows": 3,
                        "answer_tail_risk_rows": 3,
                        "answer_tail_dropped_tokens": 238,
                    },
                },
            )

            report = adversarial_assumption_audit.build_report(
                canary_analysis=canary,
                repair_report=repair,
                semantic_gate=gate,
                contention_rollup=rollup,
                cost_ledger=ledger,
                candidate_data_audit=data_audit,
                candidate_tail_budget_audit=tail_audit,
            )

            self.assertEqual(report["decision"], "repair_data_not_trainable")
            self.assertFalse(report["training_merge_allowed"])
            self.assertEqual(report["metrics"]["candidate_tail_budget_audit"], "fail")
            self.assertEqual(report["metrics"]["candidate_tail_budget_answer_tail_risk_rows"], 3)
            self.assertIn("candidate_tail_budget_blocks_smoke", {finding["id"] for finding in report["findings"]})

    def test_candidate_reasoning_scaffold_warning_surfaces_without_blocking_trainable_data(self):
        from scripts import adversarial_assumption_audit

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            canary = root / "analysis.json"
            repair = root / "repair.json"
            gate = root / "gate.json"
            rollup = root / "rollup.json"
            ledger = root / "cost_ledger_eval.jsonl"
            data_audit = root / "data-audit.json"
            tail_audit = root / "tail-budget-audit.json"
            reasoning_audit = root / "reasoning-audit.json"
            write_json(canary, {"status": "complete", "expected_jobs": 10, "completed_jobs": 10, "missing_jobs": 0})
            write_json(repair, {"rows": 1, "exact_prompt_overlaps": []})
            write_json(gate, {"severity": "pass", "rows": 1, "violations": []})
            write_json(rollup, {"decision": "resume_mlx", "audit_count": 3, "latest": {"training_processes": []}, "blockers": []})
            write_text(ledger, "")
            write_json(data_audit, {"severity": "pass", "splits": {"train": {"rows": 10}}, "overlaps": {}})
            write_json(tail_audit, {"severity": "pass", "metrics": {"over_max_seq_rows": 0, "answer_tail_risk_rows": 0}})
            write_json(
                reasoning_audit,
                {
                    "severity": "warn",
                    "metrics": {
                        "missing_think_rows": 2,
                        "short_reasoning_rows": 1,
                        "short_answer_rows": 0,
                    },
                },
            )

            report = adversarial_assumption_audit.build_report(
                canary_analysis=canary,
                repair_report=repair,
                semantic_gate=gate,
                contention_rollup=rollup,
                cost_ledger=ledger,
                candidate_data_audit=data_audit,
                candidate_tail_budget_audit=tail_audit,
                candidate_reasoning_audit=reasoning_audit,
            )

            self.assertEqual(report["decision"], "merge_candidate_ready")
            self.assertTrue(report["training_merge_allowed"])
            self.assertEqual(report["metrics"]["candidate_reasoning_audit"], "warn")
            self.assertEqual(report["metrics"]["candidate_reasoning_missing_think_rows"], 2)
            self.assertIn("candidate_reasoning_scaffold_warn", {finding["id"] for finding in report["findings"]})

    def test_system_hold_blocks_training_merge_even_when_candidate_data_is_trainable(self):
        from scripts import adversarial_assumption_audit

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            canary = root / "analysis.json"
            repair = root / "repair.json"
            gate = root / "gate.json"
            rollup = root / "rollup.json"
            ledger = root / "cost_ledger_eval.jsonl"
            write_json(canary, {"status": "complete", "expected_jobs": 10, "completed_jobs": 10, "missing_jobs": 0})
            write_json(repair, {"rows": 1, "exact_prompt_overlaps": []})
            write_json(gate, {"severity": "pass", "rows": 1, "violations": []})
            write_json(
                rollup,
                {
                    "decision": "hold_mlx",
                    "audit_count": 3,
                    "latest": {"training_processes": []},
                    "blockers": [{"process_key": "macos-mcp", "max_cpu": 47.2}],
                },
            )
            write_text(ledger, "")

            report = adversarial_assumption_audit.build_report(
                canary_analysis=canary,
                repair_report=repair,
                semantic_gate=gate,
                contention_rollup=rollup,
                cost_ledger=ledger,
            )

            self.assertEqual(report["decision"], "hold_and_collect_more_evidence")
            self.assertFalse(report["training_merge_allowed"])
            self.assertTrue(report["metrics"]["candidate_data_trainable"])

    def test_repeated_contention_requires_clean_window_before_reopening_training_limits(self):
        from scripts import adversarial_assumption_audit

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            canary = root / "analysis.json"
            repair = root / "repair.json"
            gate = root / "gate.json"
            rollup = root / "rollup.json"
            ledger = root / "cost_ledger_eval.jsonl"
            write_json(canary, {"status": "complete", "expected_jobs": 10, "completed_jobs": 10, "missing_jobs": 0})
            write_json(repair, {"rows": 3, "exact_prompt_overlaps": []})
            write_json(gate, {"severity": "pass", "rows": 3, "violations": []})
            write_json(
                rollup,
                {
                    "decision": "hold_mlx",
                    "audit_count": 3,
                    "latest": {"training_processes": []},
                    "blockers": [
                        {
                            "process_key": "macos-mcp",
                            "seen_in_audits": 3,
                            "max_cpu": 48.4,
                            "latest_cpu": 45.9,
                        }
                    ],
                },
            )
            write_text(ledger, "")

            report = adversarial_assumption_audit.build_report(
                canary_analysis=canary,
                repair_report=repair,
                semantic_gate=gate,
                contention_rollup=rollup,
                cost_ledger=ledger,
            )

            finding_ids = {finding["id"] for finding in report["findings"]}
            self.assertIn("repeated_contention_requires_clean_window_for_limit_retest", finding_ids)
            self.assertEqual(report["metrics"]["repeated_contention_blockers"], ["macos-mcp"])
            self.assertFalse(report["training_merge_allowed"])


if __name__ == "__main__":
    unittest.main()
