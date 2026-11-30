import json
import tempfile
import unittest
from pathlib import Path


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


class SystemContentionRollupTests(unittest.TestCase):
    def test_rollup_holds_mlx_when_recent_audits_have_persistent_high_cpu(self):
        from scripts import system_contention_rollup

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            first = root / "reports/system-activity-audit-a.json"
            second = root / "reports/system-activity-audit-b.json"
            write_json(
                first,
                {
                    "generated_at": "2026-06-01T19:00:00-0600",
                    "severity": "warn",
                    "high_cpu_processes": [
                        {"pid": 404, "cpu": 47.0, "command": "/System/Library/.../WindowServer -daemon"}
                    ],
                    "training_processes": [],
                },
            )
            write_json(
                second,
                {
                    "generated_at": "2026-06-01T19:05:00-0600",
                    "severity": "warn",
                    "high_cpu_processes": [
                        {"pid": 404, "cpu": 65.0, "command": "/System/Library/.../WindowServer -daemon"},
                        {"pid": 19018, "cpu": 16.1, "command": "/opt/homebrew/bin/codex"},
                    ],
                    "training_processes": [],
                },
            )

            report = system_contention_rollup.build_report([first, second], cpu_threshold=35.0)

            self.assertEqual(report["decision"], "hold_mlx")
            self.assertEqual(report["audit_count"], 2)
            self.assertEqual(report["latest"]["path"], str(second))
            blockers = {item["process_key"]: item for item in report["blockers"]}
            self.assertEqual(blockers["WindowServer"]["seen_in_audits"], 2)
            self.assertEqual(blockers["WindowServer"]["max_cpu"], 65.0)
            self.assertIn("latest audit severity is warn", report["reasons"])

    def test_rollup_allows_mlx_when_latest_audit_passes_and_no_training(self):
        from scripts import system_contention_rollup

        with tempfile.TemporaryDirectory() as d:
            audit = Path(d) / "reports/system-activity-audit-pass.json"
            write_json(
                audit,
                {
                    "generated_at": "2026-06-01T19:10:00-0600",
                    "severity": "pass",
                    "high_cpu_processes": [],
                    "training_processes": [],
                },
            )

            report = system_contention_rollup.build_report([audit], cpu_threshold=35.0)

            self.assertEqual(report["decision"], "resume_mlx")
            self.assertFalse(report["blockers"])
            self.assertFalse(report["reasons"])

    def test_rollup_identifies_macos_mcp_and_recommends_non_destructive_quiesce(self):
        from scripts import system_contention_rollup

        with tempfile.TemporaryDirectory() as d:
            audit = Path(d) / "reports/system-activity-audit-macos-mcp.json"
            write_json(
                audit,
                {
                    "generated_at": "2026-06-01T23:18:46-0600",
                    "severity": "warn",
                    "high_cpu_processes": [
                        {
                            "pid": 56413,
                            "cpu": 43.1,
                            "command": (
                                "/Users/example/Library/Application Support/Claude/Claude Extensions/"
                                "ant.dir.gh.cursortouch.macos-mcp/.venv/bin/python3 "
                                "/Users/example/Library/Application Support/Claude/Claude Extensions/"
                                "ant.dir.gh.cursortouch.macos-mcp/.venv/bin/macos-mcp"
                            ),
                        }
                    ],
                    "training_processes": [],
                },
            )

            report = system_contention_rollup.build_report([audit], cpu_threshold=35.0)

            blockers = {item["process_key"]: item for item in report["blockers"]}
            self.assertIn("macos-mcp", blockers)
            self.assertEqual(blockers["macos-mcp"]["latest_cpu"], 43.1)
            plan = {item["process_key"]: item for item in report["quiesce_plan"]}
            self.assertEqual(plan["macos-mcp"]["action_type"], "operator_quiesce")
            self.assertTrue(plan["macos-mcp"]["requires_user_confirmation"])
            self.assertIn("Claude Desktop", plan["macos-mcp"]["recommended_action"])
            self.assertEqual(plan["macos-mcp"]["risk"], "may interrupt Claude Desktop MCP functionality")

    def test_cli_writes_json_and_html_with_report_data(self):
        from scripts import system_contention_rollup

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            audit = root / "reports/system-activity-audit-pass.json"
            out_json = root / "reports/rollup.json"
            out_html = root / "reports/rollup.html"
            write_json(
                audit,
                {
                    "generated_at": "2026-06-01T19:10:00-0600",
                    "severity": "pass",
                    "high_cpu_processes": [],
                    "training_processes": [],
                },
            )

            rc = system_contention_rollup.main(
                [
                    "--input",
                    str(audit),
                    "--output-json",
                    str(out_json),
                    "--output-html",
                    str(out_html),
                ]
            )

            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out_json.read_text())["decision"], "resume_mlx")
            self.assertIn("report-data", out_html.read_text())


if __name__ == "__main__":
    unittest.main()
