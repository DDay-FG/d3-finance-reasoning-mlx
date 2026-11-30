import json
import tempfile
import unittest
from pathlib import Path


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


class CanaryResumeGateTests(unittest.TestCase):
    def test_requires_consecutive_safe_liveguard_plans_before_execute_allowed(self):
        from scripts import canary_resume_gate

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            warn = root / "warn.json"
            passed = root / "pass.json"
            rollup = root / "rollup.json"
            write_json(
                warn,
                {
                    "generated_at": "2026-06-01T19:00:00-0600",
                    "safe_to_run": False,
                    "system_audit": {"severity": "warn", "training_processes": [], "high_cpu_processes": [{}]},
                },
            )
            write_json(
                passed,
                {
                    "generated_at": "2026-06-01T19:05:00-0600",
                    "safe_to_run": True,
                    "system_audit": {"severity": "pass", "training_processes": [], "high_cpu_processes": []},
                },
            )
            write_json(rollup, {"decision": "resume_mlx", "latest": {"severity": "pass"}})

            report = canary_resume_gate.build_report([warn, passed], rollup, required_consecutive_safe=2)

            self.assertEqual(report["decision"], "hold_mlx")
            self.assertEqual(report["consecutive_safe_plans"], 1)
            self.assertIn("need 2 consecutive safe live-guard plans", report["reasons"])

    def test_allows_execute_after_two_consecutive_safe_plans_and_resume_rollup(self):
        from scripts import canary_resume_gate

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            first = root / "pass-a.json"
            second = root / "pass-b.json"
            rollup = root / "rollup.json"
            for idx, path in enumerate([first, second]):
                write_json(
                    path,
                    {
                        "generated_at": f"2026-06-01T19:0{idx}:00-0600",
                        "safe_to_run": True,
                        "system_audit": {"severity": "pass", "training_processes": [], "high_cpu_processes": []},
                    },
                )
            write_json(rollup, {"decision": "resume_mlx", "latest": {"severity": "pass"}})

            report = canary_resume_gate.build_report([first, second], rollup, required_consecutive_safe=2)

            self.assertEqual(report["decision"], "execute_canary_allowed")
            self.assertEqual(report["consecutive_safe_plans"], 2)
            self.assertFalse(report["reasons"])

    def test_holds_when_rollup_still_holds_even_if_liveguard_plans_pass(self):
        from scripts import canary_resume_gate

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            first = root / "pass-a.json"
            second = root / "pass-b.json"
            rollup = root / "rollup.json"
            for path in [first, second]:
                write_json(
                    path,
                    {
                        "generated_at": "2026-06-01T19:00:00-0600",
                        "safe_to_run": True,
                        "system_audit": {"severity": "pass", "training_processes": [], "high_cpu_processes": []},
                    },
                )
            write_json(rollup, {"decision": "hold_mlx", "latest": {"severity": "warn"}})

            report = canary_resume_gate.build_report([first, second], rollup, required_consecutive_safe=2)

            self.assertEqual(report["decision"], "hold_mlx")
            self.assertIn("contention rollup decision is hold_mlx", report["reasons"])

    def test_cli_writes_json_and_html_report_data(self):
        from scripts import canary_resume_gate

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            plan = root / "pass.json"
            rollup = root / "rollup.json"
            out_json = root / "resume-gate.json"
            out_html = root / "resume-gate.html"
            write_json(
                plan,
                {
                    "generated_at": "2026-06-01T19:00:00-0600",
                    "safe_to_run": True,
                    "system_audit": {"severity": "pass", "training_processes": [], "high_cpu_processes": []},
                },
            )
            write_json(rollup, {"decision": "resume_mlx", "latest": {"severity": "pass"}})

            rc = canary_resume_gate.main(
                [
                    "--plan",
                    str(plan),
                    "--rollup",
                    str(rollup),
                    "--required-consecutive-safe",
                    "1",
                    "--output-json",
                    str(out_json),
                    "--output-html",
                    str(out_html),
                ]
            )

            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out_json.read_text())["decision"], "execute_canary_allowed")
            self.assertIn("report-data", out_html.read_text())


if __name__ == "__main__":
    unittest.main()
