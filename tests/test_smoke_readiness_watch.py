import json
import subprocess
import tempfile
import unittest
from pathlib import Path


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload) + "\n")


class SmokeReadinessWatchTests(unittest.TestCase):
    def make_inputs(self, root: Path, *, system_severity: str = "pass") -> dict[str, Path]:
        system = root / "system.json"
        audit = root / "candidate.json"
        config = root / "config.yaml"
        resume = root / "resume.safetensors"
        adapter = root / "adapters"
        log_output = root / "train.log"

        write_json(
            system,
            {
                "severity": system_severity,
                "high_cpu_processes": [] if system_severity == "pass" else [{"cpu": 46.0, "command": "macos-mcp"}],
                "training_processes": [],
            },
        )
        write_json(audit, {"severity": "pass", "splits": {"train": {"rows": 1150}}})
        config.write_text("model: test\n")
        resume.write_text("adapter")
        return {
            "system_audit": system,
            "candidate_data_audit": audit,
            "config_path": config,
            "resume_adapter_file": resume,
            "adapter_dir": adapter,
            "log_output": log_output,
        }

    def test_hold_decision_keeps_watcher_non_executing_when_system_warns(self):
        from scripts import smoke_readiness_watch

        with tempfile.TemporaryDirectory() as d:
            paths = self.make_inputs(Path(d), system_severity="warn")

            report = smoke_readiness_watch.build_report(**paths)

            self.assertEqual(report["decision"], "hold_for_clean_system")
            self.assertFalse(report["actions"]["attached_smoke_allowed"])
            self.assertFalse(report["actions"]["will_execute"])
            self.assertFalse(report["actions"]["api_judging_allowed"])
            self.assertIn("system audit severity is warn", report["blockers"])
            self.assertEqual(report["readiness"]["decision"], "hold_for_clean_system")

    def test_ready_decision_surfaces_launch_command_but_never_executes(self):
        from scripts import smoke_readiness_watch

        with tempfile.TemporaryDirectory() as d:
            paths = self.make_inputs(Path(d), system_severity="pass")

            report = smoke_readiness_watch.build_report(**paths)

            self.assertEqual(report["decision"], "attached_smoke_ready_no_execute")
            self.assertTrue(report["actions"]["attached_smoke_allowed"])
            self.assertFalse(report["actions"]["will_execute"])
            self.assertIn("train_lora_fixedpad.py", report["launch_command"])
            self.assertIn(str(paths["config_path"]), report["launch_command"])

    def test_cli_writes_audit_readiness_and_watch_reports_from_input_audit(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            paths = self.make_inputs(root, system_severity="pass")
            system_output = root / "system-output.json"
            readiness_json = root / "readiness.json"
            readiness_html = root / "readiness.html"
            output_json = root / "watch.json"
            output_html = root / "watch.html"

            proc = subprocess.run(
                [
                    "python3",
                    "scripts/smoke_readiness_watch.py",
                    "--system-audit-input",
                    str(paths["system_audit"]),
                    "--system-audit-output",
                    str(system_output),
                    "--candidate-data-audit",
                    str(paths["candidate_data_audit"]),
                    "--config-path",
                    str(paths["config_path"]),
                    "--resume-adapter-file",
                    str(paths["resume_adapter_file"]),
                    "--adapter-dir",
                    str(paths["adapter_dir"]),
                    "--log-output",
                    str(paths["log_output"]),
                    "--readiness-output-json",
                    str(readiness_json),
                    "--readiness-output-html",
                    str(readiness_html),
                    "--output-json",
                    str(output_json),
                    "--output-html",
                    str(output_html),
                ],
                cwd=Path(__file__).resolve().parents[1],
                text=True,
                capture_output=True,
            )

            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(system_output.read_text())["severity"], "pass")
            self.assertEqual(json.loads(readiness_json.read_text())["decision"], "attached_smoke_ready")
            payload = json.loads(output_json.read_text())
            self.assertEqual(payload["decision"], "attached_smoke_ready_no_execute")
            self.assertFalse(payload["actions"]["will_execute"])
            self.assertIn('id="report-data"', output_html.read_text())
            self.assertIn('id="report-data"', readiness_html.read_text())


if __name__ == "__main__":
    unittest.main()
