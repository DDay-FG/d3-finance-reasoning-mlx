import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class WorkstationSmokeCanaryTests(unittest.TestCase):
    def test_selects_one_task_per_family_in_suite_order(self):
        from scripts import workstation_smoke_canary

        tasks = [
            {"id": "ws_credit_memo_01", "family": "credit_memo", "prompt": "credit 1"},
            {"id": "ws_credit_memo_02", "family": "credit_memo", "prompt": "credit 2"},
            {"id": "ws_macro_rates_01", "family": "macro_rates", "prompt": "macro 1"},
            {"id": "ws_macro_rates_02", "family": "macro_rates", "prompt": "macro 2"},
        ]

        selected = workstation_smoke_canary.select_canary_tasks(tasks, per_family=1)

        self.assertEqual([task["id"] for task in selected], ["ws_credit_memo_01", "ws_macro_rates_01"])

    def test_converts_suite_tasks_to_hard_prompt_compatible_rows(self):
        from scripts import workstation_smoke_canary

        task = {
            "id": "ws_d3_visual_essay_01",
            "family": "d3_visual_essay",
            "label": "D3 Visual Essay",
            "prompt": "Design a chart.",
            "required_tools": ["d3_renderer"],
            "required_validators": ["d3_renderer", "citation_validator"],
            "rubric_checks": ["choose the least misleading chart", "render without console errors"],
        }

        row = workstation_smoke_canary.to_generation_prompt_row(task)

        self.assertEqual(row["id"], "ws_d3_visual_essay_01")
        self.assertEqual(row["pillar"], "workstation:d3_visual_essay")
        self.assertEqual(row["family"], "d3_visual_essay")
        self.assertIn("Required tools: d3_renderer.", row["prompt"])
        self.assertIn("Required validators: d3_renderer, citation_validator.", row["prompt"])
        self.assertIn("Rubric checks:", row["prompt"])

    def test_available_models_follow_inventory_and_requested_model_ids(self):
        from scripts import workstation_smoke_canary

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_json(
                root / "reports/model-stack-inventory-2026-06-01.json",
                {
                    "smoke_eval_plan": {
                        "candidates": {
                            "qwen36_27b_base": {"model_id": "base"},
                            "qwen36_27b_v2_best": {"model_id": "v2_best"},
                        }
                    }
                },
            )

            specs = workstation_smoke_canary.available_model_specs(root, ["v2_best"])

            self.assertEqual([spec["id"] for spec in specs], ["v2_best"])

    def test_dry_run_writes_canary_prompts_report_and_html(self):
        from scripts import workstation_smoke_canary
        from scripts import workstation_smoke_suite

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            suite_path = root / "eval/workstation_smoke_suite.jsonl"
            canary_path = root / "eval/workstation_smoke_canary_10.jsonl"
            report_json = root / "reports/workstation-smoke-canary-plan-2026-06-01.json"
            report_html = root / "reports/workstation-smoke-canary-plan-2026-06-01.html"
            write_jsonl(suite_path, workstation_smoke_suite.build_suite())
            write_json(
                root / "reports/model-stack-inventory-2026-06-01.json",
                {"smoke_eval_plan": {"candidates": {"qwen36_27b_v2_best": {"model_id": "v2_best"}}}},
            )
            write_json(
                root / "reports/system-activity-audit-2026-06-01-pre-canary-runner.json",
                {"severity": "pass", "training_processes": [], "high_cpu_processes": []},
            )

            rc = workstation_smoke_canary.main(
                [
                    "--root",
                    str(root),
                    "--suite",
                    str(suite_path),
                    "--output-prompts",
                    str(canary_path),
                    "--report-json",
                    str(report_json),
                    "--report-html",
                    str(report_html),
                    "--model-id",
                    "v2_best",
                    "--dry-run",
                ]
            )

            self.assertEqual(rc, 0)
            self.assertEqual(len(canary_path.read_text().strip().splitlines()), 10)
            report = json.loads(report_json.read_text())
            self.assertEqual(report["status"], "dry_run")
            self.assertEqual(report["planned_tasks"], 10)
            self.assertEqual(report["planned_jobs"], 10)
            self.assertEqual(report["models"], ["v2_best"])
            self.assertTrue(report["safe_to_run"])
            self.assertIn("report-data", report_html.read_text())

    def test_refuses_same_suite_and_output_prompts_path(self):
        from scripts import workstation_smoke_canary
        from scripts import workstation_smoke_suite

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            suite_path = root / "eval/workstation_smoke_canary_10.jsonl"
            report_json = root / "reports/workstation-smoke-canary-plan-2026-06-01.json"
            write_jsonl(suite_path, workstation_smoke_suite.build_suite())
            write_json(
                root / "reports/model-stack-inventory-2026-06-01.json",
                {"smoke_eval_plan": {"candidates": {"qwen36_27b_v2_best": {"model_id": "v2_best"}}}},
            )

            with self.assertRaisesRegex(ValueError, "suite and output-prompts must be different paths"):
                workstation_smoke_canary.main(
                    [
                        "--root",
                        str(root),
                        "--suite",
                        str(suite_path),
                        "--output-prompts",
                        str(suite_path),
                        "--report-json",
                        str(report_json),
                        "--model-id",
                        "v2_best",
                        "--dry-run",
                    ]
                )

    def test_live_system_audit_overrides_stale_pass_audit(self):
        from scripts import workstation_smoke_canary
        from scripts import workstation_smoke_suite

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            suite_path = root / "eval/workstation_smoke_suite.jsonl"
            canary_path = root / "eval/workstation_smoke_canary_10.jsonl"
            report_json = root / "reports/workstation-smoke-canary-plan-2026-06-01.json"
            live_audit = root / "reports/system-activity-audit-live.json"
            write_jsonl(suite_path, workstation_smoke_suite.build_suite())
            write_json(
                root / "reports/model-stack-inventory-2026-06-01.json",
                {"smoke_eval_plan": {"candidates": {"qwen36_27b_v2_best": {"model_id": "v2_best"}}}},
            )
            write_json(
                root / "reports/system-activity-audit-2026-06-01-pre-canary-runner.json",
                {"severity": "pass", "training_processes": [], "high_cpu_processes": []},
            )
            ps_output = (
                "  PID  PPID USER     STAT  %CPU %MEM    RSS      VSZ ELAPSED COMMAND\n"
                "  404     1 user     S     71.5  0.6 812848 437424912 01:02:03 WindowServer\n"
            )

            with patch("scripts.training_orchestration.current_ps_output", return_value=ps_output):
                rc = workstation_smoke_canary.main(
                    [
                        "--root",
                        str(root),
                        "--suite",
                        str(suite_path),
                        "--output-prompts",
                        str(canary_path),
                        "--report-json",
                        str(report_json),
                        "--model-id",
                        "v2_best",
                        "--live-system-audit",
                        "--live-system-audit-output",
                        str(live_audit),
                        "--cpu-threshold",
                        "35",
                        "--dry-run",
                    ]
                )

            self.assertEqual(rc, 1)
            report = json.loads(report_json.read_text())
            self.assertFalse(report["safe_to_run"])
            self.assertEqual(report["system_audit"]["path"], str(live_audit))
            self.assertEqual(report["system_audit"]["severity"], "warn")
            self.assertEqual(report["system_audit"]["high_cpu_processes"][0]["cpu"], 71.5)
            self.assertIn("high CPU processes present", report["blockers"])

    def test_live_system_audit_blocks_when_any_preflight_sample_has_high_cpu(self):
        from scripts import workstation_smoke_canary
        from scripts import workstation_smoke_suite

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            suite_path = root / "eval/workstation_smoke_suite.jsonl"
            canary_path = root / "eval/workstation_smoke_canary_10.jsonl"
            report_json = root / "reports/workstation-smoke-canary-plan-2026-06-01.json"
            live_audit = root / "reports/system-activity-audit-live.json"
            write_jsonl(suite_path, workstation_smoke_suite.build_suite())
            write_json(
                root / "reports/model-stack-inventory-2026-06-01.json",
                {"smoke_eval_plan": {"candidates": {"qwen36_27b_v2_best": {"model_id": "v2_best"}}}},
            )
            quiet_ps = (
                "  PID  PPID USER     STAT  %CPU %MEM    RSS      VSZ ELAPSED COMMAND\n"
                "  404     1 user     S     21.5  0.6 812848 437424912 01:02:03 WindowServer\n"
            )
            busy_ps = (
                "  PID  PPID USER     STAT  %CPU %MEM    RSS      VSZ ELAPSED COMMAND\n"
                "  404     1 user     S     48.5  0.6 812848 437424912 01:02:04 WindowServer\n"
            )

            with patch(
                "scripts.training_orchestration.current_ps_output",
                side_effect=[quiet_ps, busy_ps, quiet_ps],
            ), patch("scripts.workstation_smoke_canary.time.sleep"):
                rc = workstation_smoke_canary.main(
                    [
                        "--root",
                        str(root),
                        "--suite",
                        str(suite_path),
                        "--output-prompts",
                        str(canary_path),
                        "--report-json",
                        str(report_json),
                        "--model-id",
                        "v2_best",
                        "--live-system-audit",
                        "--live-system-audit-output",
                        str(live_audit),
                        "--cpu-threshold",
                        "35",
                        "--dry-run",
                    ]
                )

            self.assertEqual(rc, 1)
            report = json.loads(report_json.read_text())
            audit = json.loads(live_audit.read_text())
            self.assertFalse(report["safe_to_run"])
            self.assertEqual(report["system_audit"]["sample_count"], 3)
            self.assertEqual(audit["sample_count"], 3)
            self.assertEqual(audit["severity"], "warn")
            self.assertEqual(audit["high_cpu_processes"][0]["cpu"], 48.5)
            self.assertIn("high CPU processes present", report["blockers"])

    def test_execute_runs_planned_jobs_through_hard_prompt_generate(self):
        from scripts import workstation_smoke_canary
        from scripts import workstation_smoke_suite

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            suite_path = root / "eval/workstation_smoke_suite.jsonl"
            output = root / "reports/workstation-smoke-canary-generations-2026-06-01.jsonl"
            report_json = root / "reports/workstation-smoke-canary-plan-2026-06-01.json"
            write_jsonl(suite_path, workstation_smoke_suite.build_suite())
            write_json(
                root / "reports/model-stack-inventory-2026-06-01.json",
                {"smoke_eval_plan": {"candidates": {"qwen36_27b_v2_best": {"model_id": "v2_best"}}}},
            )
            write_json(
                root / "reports/system-activity-audit-2026-06-01-pre-canary-runner.json",
                {"severity": "pass", "training_processes": [], "high_cpu_processes": []},
            )
            completed = SimpleNamespace(returncode=0, stdout="Generated answer.", stderr="")

            with patch("scripts.hard_prompt_generate.subprocess.run", return_value=completed), patch(
                "scripts.hard_prompt_generate.time.time", side_effect=[100.0, 101.0] * 10
            ), patch(
                "scripts.hard_prompt_generate.materialize_adapter", side_effect=lambda spec, _cache: spec
            ):
                rc = workstation_smoke_canary.main(
                    [
                        "--root",
                        str(root),
                        "--suite",
                        str(suite_path),
                        "--output-generations",
                        str(output),
                        "--report-json",
                        str(report_json),
                        "--model-id",
                        "v2_best",
                        "--execute",
                    ]
                )

            self.assertEqual(rc, 0)
            self.assertEqual(len(output.read_text().strip().splitlines()), 10)
            report = json.loads(report_json.read_text())
            self.assertEqual(report["status"], "pass")
            self.assertEqual(report["completed_after"], 10)


if __name__ == "__main__":
    unittest.main()
