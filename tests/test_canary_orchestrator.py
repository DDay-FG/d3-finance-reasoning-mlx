import json
import tempfile
import unittest
from pathlib import Path

from scripts import canary_orchestrator as orch


class CanaryOrchestratorTests(unittest.TestCase):
    def test_rollup_inputs_append_latest_audit_without_duplicates(self):
        merged = orch.merge_rollup_inputs(
            ["reports/audit-a.json", "reports/audit-b.json"],
            ["reports/audit-b.json", "reports/audit-c.json"],
        )

        self.assertEqual(
            merged,
            ["reports/audit-a.json", "reports/audit-b.json", "reports/audit-c.json"],
        )

    def test_builds_liveguard_dry_run_command_without_execute_by_default(self):
        command = orch.build_canary_command(
            suite=Path("eval/workstation_smoke_canary_10.jsonl"),
            output_generations=Path("reports/generations.jsonl"),
            report_json=Path("reports/plan.json"),
            report_html=Path("reports/plan.html"),
            live_audit_output=Path("reports/live-audit.json"),
            cpu_threshold=35.0,
            execute=False,
        )

        self.assertIn("--live-system-audit", command)
        self.assertIn("--dry-run", command)
        self.assertNotIn("--execute", command)
        self.assertIn("reports/live-audit.json", command)

    def test_final_report_holds_when_resume_gate_holds(self):
        plan = {"safe_to_run": False, "planned_jobs": 27, "completed_before": 3}
        rollup = {"decision": "hold_mlx", "audit_count": 13}
        resume = {"decision": "hold_mlx", "consecutive_safe_plans": 0, "required_consecutive_safe": 2}

        report = orch.build_report(plan=plan, rollup=rollup, resume_gate=resume, execute_requested=True)

        self.assertEqual(report["decision"], "hold")
        self.assertFalse(report["actions"]["canary_execute_allowed"])
        self.assertFalse(report["actions"]["execute_requested"])
        self.assertIn("resume gate decision is hold_mlx", report["blockers"])

    def test_final_report_requires_explicit_execute_even_when_gate_allows(self):
        plan = {"safe_to_run": True, "planned_jobs": 27, "completed_before": 3}
        rollup = {"decision": "resume_mlx", "audit_count": 2}
        resume = {"decision": "execute_canary_allowed", "consecutive_safe_plans": 2, "required_consecutive_safe": 2}

        report = orch.build_report(plan=plan, rollup=rollup, resume_gate=resume, execute_requested=False)

        self.assertEqual(report["decision"], "ready_dry_run")
        self.assertTrue(report["actions"]["canary_execute_allowed"])
        self.assertFalse(report["actions"]["execute_requested"])
        self.assertFalse(report["actions"]["will_execute"])

    def test_cli_writes_decision_report_from_existing_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            plan = root / "plan.json"
            rollup = root / "rollup.json"
            resume = root / "resume.json"
            out_json = root / "report.json"
            out_html = root / "report.html"
            plan.write_text(json.dumps({"safe_to_run": False, "planned_jobs": 27, "completed_before": 3}))
            rollup.write_text(json.dumps({"decision": "hold_mlx", "audit_count": 1}))
            resume.write_text(json.dumps({"decision": "hold_mlx"}))

            rc = orch.main(
                [
                    "--plan",
                    str(plan),
                    "--rollup",
                    str(rollup),
                    "--resume-gate",
                    str(resume),
                    "--output-json",
                    str(out_json),
                    "--output-html",
                    str(out_html),
                ]
            )

            self.assertEqual(rc, 1)
            self.assertEqual(json.loads(out_json.read_text())["decision"], "hold")
            self.assertIn("report-data", out_html.read_text())


if __name__ == "__main__":
    unittest.main()
