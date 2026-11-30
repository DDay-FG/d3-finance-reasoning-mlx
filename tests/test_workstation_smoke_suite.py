import json
import tempfile
import unittest
from pathlib import Path


class WorkstationSmokeSuiteTests(unittest.TestCase):
    def test_suite_matches_pro_guidance_task_mix(self):
        from scripts import workstation_smoke_suite

        tasks = workstation_smoke_suite.build_suite()
        families = workstation_smoke_suite.expected_family_counts(tasks)

        self.assertEqual(len(tasks), 250)
        self.assertEqual(
            families,
            {
                "credit_memo": 25,
                "counterparty_risk": 25,
                "portfolio_risk": 25,
                "macro_rates": 25,
                "sec_xbrl_parsing": 25,
                "spreadsheet_generation": 25,
                "powerpoint_generation": 25,
                "word_pdf_memo": 25,
                "d3_visual_essay": 25,
                "coding_multilanguage": 25,
            },
        )
        for task in tasks:
            self.assertEqual(task["split"], "eval_only")
            self.assertEqual(task["training_allowed"], False)
            self.assertIn("prompt", task)
            self.assertGreaterEqual(len(task["rubric_checks"]), 4)
            self.assertGreaterEqual(len(task["required_validators"]), 1)
            self.assertGreaterEqual(len(task["required_tools"]), 1)

    def test_suite_has_family_specific_validator_coverage(self):
        from scripts import workstation_smoke_suite

        by_family = {}
        for task in workstation_smoke_suite.build_suite():
            by_family.setdefault(task["family"], []).append(task)

        self.assertTrue(
            any("excel_validator" in task["required_validators"] for task in by_family["spreadsheet_generation"])
        )
        self.assertTrue(
            any("pptx_validator" in task["required_validators"] for task in by_family["powerpoint_generation"])
        )
        self.assertTrue(any("d3_renderer" in task["required_validators"] for task in by_family["d3_visual_essay"]))
        self.assertTrue(any("code_sandbox" in task["required_validators"] for task in by_family["coding_multilanguage"]))
        self.assertTrue(
            any("point_in_time_leakage_check" in task["required_validators"] for task in by_family["macro_rates"])
        )
        self.assertTrue(any(task["requires_citations"] for task in by_family["credit_memo"]))
        self.assertTrue(any(task["requires_artifact"] for task in by_family["word_pdf_memo"]))

    def test_audit_rejects_overlap_with_existing_hard_prompts(self):
        from scripts import workstation_smoke_suite

        tasks = workstation_smoke_suite.build_suite()
        hard_prompts = [{"id": tasks[0]["id"], "prompt": "overlap"}]

        report = workstation_smoke_suite.audit_suite(tasks, hard_prompts)

        self.assertEqual(report["severity"], "fail")
        self.assertEqual(report["metrics"]["overlap_with_hard_prompts"], [tasks[0]["id"]])

    def test_cli_writes_jsonl_manifest_report_and_html(self):
        from scripts import workstation_smoke_suite

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            hard_prompts = root / "eval/hard_prompts.jsonl"
            hard_prompts.parent.mkdir(parents=True)
            hard_prompts.write_text('{"id":"fin01","prompt":"finance prompt"}\n')
            out_jsonl = root / "eval/workstation_smoke_suite.jsonl"
            out_manifest = root / "eval/workstation_smoke_suite_manifest.json"
            report_json = root / "reports/workstation-smoke-suite-2026-06-01.json"
            report_html = root / "reports/workstation-smoke-suite-2026-06-01.html"

            rc = workstation_smoke_suite.main(
                [
                    "--hard-prompts",
                    str(hard_prompts),
                    "--output-jsonl",
                    str(out_jsonl),
                    "--output-manifest",
                    str(out_manifest),
                    "--report-json",
                    str(report_json),
                    "--report-html",
                    str(report_html),
                ]
            )

            self.assertEqual(rc, 0)
            self.assertEqual(len(out_jsonl.read_text().strip().splitlines()), 250)
            manifest = json.loads(out_manifest.read_text())
            self.assertEqual(manifest["task_count"], 250)
            self.assertEqual(manifest["split"], "eval_only")
            report = json.loads(report_json.read_text())
            self.assertEqual(report["severity"], "pass")
            self.assertEqual(report["metrics"]["family_count"], 10)
            self.assertEqual(report["metrics"]["tasks_per_family"], 25)
            self.assertIn("report-data", report_html.read_text())


if __name__ == "__main__":
    unittest.main()
