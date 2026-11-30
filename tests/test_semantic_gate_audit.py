import json
import tempfile
import unittest
from pathlib import Path

from scripts import semantic_gate_audit as gates


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def registry() -> dict:
    return {
        "sources": [
            {
                "source_id": "macrolens/MacroLens",
                "hard_status": "train",
                "allowed_modes": {"derived_task": True, "direct_sft": False},
                "required_gates": [
                    "semantic_quality",
                    "distribution_balance",
                    "benchmark_leakage",
                    "point_in_time",
                    "deterministic_answer_validation",
                ],
            },
            {
                "source_id": "vidore/vidore_v3_finance_en",
                "hard_status": "train",
                "allowed_modes": {"derived_task": True, "direct_sft": False},
                "required_gates": [
                    "semantic_quality",
                    "distribution_balance",
                    "benchmark_leakage",
                    "point_in_time",
                    "evidence_retention_1152",
                    "citation_span",
                    "synthetic_provenance",
                ],
            },
            {
                "source_id": "AgenticFinLab/PortBench-QA",
                "hard_status": "eval_only",
                "allowed_modes": {"adjacent_repair_seed": True, "direct_sft": False},
                "required_gates": ["benchmark_leakage", "point_in_time", "semantic_quality"],
            },
        ]
    }


def valid_macrolens_row() -> dict:
    return {
        "id": "macro-001",
        "source_id": "macrolens/MacroLens",
        "use_mode": "derived_task",
        "messages": [
            {"role": "system", "content": "You are a finance tutor."},
            {"role": "user", "content": "Using the table, compute revenue growth. Evidence: Revenue 2023 was 100 and 2024 was 110."},
            {"role": "assistant", "content": "Revenue grew by 10.0%."},
        ],
        "metadata": {
            "as_of_date": "2025-03-01",
            "release_date": "2025-02-15",
            "available_at": "2025-02-16",
            "source_hash": "sha256:abc123",
            "benchmark_leakage_checked": True,
            "native_benchmark_row": False,
        },
        "validation": {
            "deterministic_checks": [{"name": "growth_formula", "passed": True}],
            "semantic_quality_passed": True,
        },
        "curriculum": {"pillar": "finance_reasoning", "distribution_bucket": "macro_growth"},
    }


class SemanticGateAuditTests(unittest.TestCase):
    def test_valid_derived_task_passes_all_registry_required_gates(self):
        report = gates.audit_rows([valid_macrolens_row()], registry(), default_mode="derived_task")

        self.assertEqual(report["severity"], "pass")
        self.assertEqual(report["rows"], 1)
        self.assertEqual(report["violations"], [])
        self.assertIn("point_in_time", report["row_results"][0]["passed_gates"])
        self.assertIn("deterministic_answer_validation", report["row_results"][0]["passed_gates"])

    def test_missing_point_in_time_and_validation_fail(self):
        row = valid_macrolens_row()
        row["metadata"].pop("available_at")
        row["validation"]["deterministic_checks"][0]["passed"] = False

        report = gates.audit_rows([row], registry(), default_mode="derived_task")
        reasons = " ".join(v["reason"] for v in report["violations"])

        self.assertEqual(report["severity"], "fail")
        self.assertIn("point_in_time", reasons)
        self.assertIn("deterministic_answer_validation", reasons)

    def test_registry_denies_direct_sft_on_eval_only_benchmark(self):
        row = valid_macrolens_row()
        row["source_id"] = "AgenticFinLab/PortBench-QA"
        row["use_mode"] = "direct_sft"

        report = gates.audit_rows([row], registry(), default_mode="direct_sft")

        self.assertEqual(report["severity"], "fail")
        self.assertIn("mode direct_sft is not allowed", report["violations"][0]["reason"])

    def test_evidence_retention_and_citation_span_are_checked(self):
        row = valid_macrolens_row()
        row["source_id"] = "vidore/vidore_v3_finance_en"
        row["messages"][1]["content"] = "Question: Did revenue increase?\nEvidence: Revenue rose from 100 to 110."
        row["messages"][2]["content"] = "Yes, revenue increased."
        row["evidence"] = {
            "supporting_spans": [
                {"span_id": "rev_table", "text": "Revenue rose from 100 to 110.", "required": True}
            ]
        }
        row["metadata"]["synthetic_provenance"] = {"generator": "gretel", "method": "sdg", "allowed_for_training": True}

        report = gates.audit_rows([row], registry(), default_mode="derived_task", max_seq_length=1152)
        reasons = " ".join(v["reason"] for v in report["violations"])

        self.assertEqual(report["severity"], "fail")
        self.assertIn("citation_span", reasons)

        row["messages"][2]["content"] = "Yes, revenue increased. [[span:rev_table]]"
        fixed = gates.audit_rows([row], registry(), default_mode="derived_task", max_seq_length=1152)
        self.assertEqual(fixed["severity"], "pass")

    def test_cli_writes_json_and_html_reports(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            registry_path = root / "registry.json"
            input_path = root / "rows.jsonl"
            json_out = root / "gate.json"
            html_out = root / "gate.html"
            write_json(registry_path, registry())
            write_jsonl(input_path, [valid_macrolens_row()])

            rc = gates.main(
                [
                    "--input",
                    str(input_path),
                    "--registry",
                    str(registry_path),
                    "--mode",
                    "derived_task",
                    "--output-json",
                    str(json_out),
                    "--output-html",
                    str(html_out),
                ]
            )

            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(json_out.read_text())["severity"], "pass")
            self.assertIn("Semantic Gate Audit", html_out.read_text())


if __name__ == "__main__":
    unittest.main()
