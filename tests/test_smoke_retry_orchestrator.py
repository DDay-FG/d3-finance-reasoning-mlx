import json
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from scripts import smoke_retry_orchestrator as orch


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload) + "\n")


class SmokeRetryOrchestratorTests(unittest.TestCase):
    def make_inputs(self, root: Path, *, system_severity: str = "pass") -> dict[str, Path]:
        audit = root / "system.json"
        candidate = root / "candidate.json"
        failed_log = root / "failed.log"
        prior_log = root / "prior.log"
        adapter_dir = root / "adapter"
        adapter_dir.mkdir()
        (adapter_dir / "adapter_config.json").write_text("{}")

        write_json(
            audit,
            {
                "severity": system_severity,
                "high_cpu_processes": [] if system_severity == "pass" else [{"command": "WindowServer", "cpu": 45.0}],
                "training_processes": [],
            },
        )
        write_json(candidate, {"severity": "pass", "splits": {"train": {"rows": 1142}}, "overlaps": {}})
        failed_log.write_text("Starting training..., iters: 40\nRuntimeError: [metal::malloc] Resource limit (499000) exceeded.\n")
        prior_log.write_text("Iter 40: Train loss 0.907, Learning Rate 3.0e-06, It/sec 0.042, Tokens/sec 29.484, Trained Tokens 30461, Peak mem 83.911 GB\n")
        return {
            "system_audit_input": audit,
            "candidate_data_audit": candidate,
            "failed_32_log": failed_log,
            "prior_success_32_log": prior_log,
            "adapter_dir": adapter_dir,
        }

    def test_dry_run_surfaces_launch_command_when_gate_allows_32_retry(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            paths = self.make_inputs(root, system_severity="pass")

            report = orch.build_report(
                **paths,
                config_path=Path("config/lora_v2_2_workstation_smoke_from_0200.yaml"),
                log_output=Path("/tmp/train_v2_2_retry.log"),
                execute_requested=False,
                clean_resource_limit_failures=0,
            )

            self.assertEqual(report["decision"], "dry_run_retry_32_available")
            self.assertEqual(report["gate"]["decision"], "retry_32_in_clean_window")
            self.assertFalse(report["actions"]["will_execute"])
            self.assertIn("train_lora_fixedpad.py", report["launch_command"])
            self.assertIn("/tmp/train_v2_2_retry.log", report["launch_command"])

    def test_holds_when_gate_holds_and_never_executes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            paths = self.make_inputs(root, system_severity="warn")

            report = orch.build_report(
                **paths,
                config_path=Path("config/lora_v2_2_workstation_smoke_from_0200.yaml"),
                log_output=Path("/tmp/train_v2_2_retry.log"),
                execute_requested=True,
                clean_resource_limit_failures=0,
            )

            self.assertEqual(report["decision"], "hold_for_clean_system")
            self.assertFalse(report["actions"]["will_execute"])
            self.assertIn("system audit severity is warn", report["gate"]["blockers"])

    def test_script_runs_directly_with_system_audit_input(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            paths = self.make_inputs(root, system_severity="pass")
            output_json = root / "orchestrator.json"
            output_html = root / "orchestrator.html"

            proc = subprocess.run(
                [
                    "python3",
                    "scripts/smoke_retry_orchestrator.py",
                    "--system-audit-input",
                    str(paths["system_audit_input"]),
                    "--candidate-data-audit",
                    str(paths["candidate_data_audit"]),
                    "--failed-32-log",
                    str(paths["failed_32_log"]),
                    "--prior-success-32-log",
                    str(paths["prior_success_32_log"]),
                    "--adapter-dir",
                    str(paths["adapter_dir"]),
                    "--config-path",
                    "config/lora_v2_2_workstation_smoke_from_0200.yaml",
                    "--log-output",
                    "/tmp/train_v2_2_retry.log",
                    "--output-json",
                    str(output_json),
                    "--output-html",
                    str(output_html),
                ],
                cwd=Path(__file__).resolve().parents[1],
                text=True,
                capture_output=True,
            )

            self.assertEqual(proc.returncode, 0)
            self.assertIn('"decision": "dry_run_retry_32_available"', output_json.read_text())
            self.assertIn('id="report-data"', output_html.read_text())

    def test_sampled_system_audit_warns_when_any_sample_has_high_cpu(self):
        quiet = {
            "severity": "pass",
            "high_cpu_processes": [],
            "training_processes": [],
            "top_processes": [{"cpu": 12.0, "command": "WindowServer"}],
        }
        noisy = {
            "severity": "warn",
            "high_cpu_processes": [{"cpu": 72.0, "command": "corespotlightd"}],
            "training_processes": [],
            "top_processes": [{"cpu": 72.0, "command": "corespotlightd"}],
        }

        report = orch.combine_system_audit_samples([quiet, noisy, quiet], cpu_threshold=35.0)

        self.assertEqual(report["severity"], "warn")
        self.assertEqual(report["sample_count"], 3)
        self.assertEqual(report["high_cpu_processes"][0]["sample_index"], 2)
        self.assertEqual(report["sample_summaries"][1]["top_command"], "corespotlightd")

    def test_detached_launcher_writes_pid_log_and_exit_status(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            log_output = root / "launch.log"
            pid_output = root / "launch.pid.json"
            exit_status_output = root / "launch.status.json"

            launch = orch.launch_detached(
                "printf 'hello from launcher\\n'; exit 7",
                cwd=root,
                log_output=log_output,
                pid_output=pid_output,
                exit_status_output=exit_status_output,
            )

            deadline = time.time() + 5
            status = {}
            while time.time() < deadline:
                if exit_status_output.exists():
                    status = json.loads(exit_status_output.read_text())
                    if "exit_code" in status:
                        break
                time.sleep(0.05)

            self.assertGreater(launch["pid"], 0)
            self.assertEqual(json.loads(pid_output.read_text())["pid"], launch["pid"])
            self.assertIn("hello from launcher", log_output.read_text())
            self.assertEqual(status["exit_code"], 7)

    def test_detached_launcher_writes_running_status_immediately(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            log_output = root / "launch.log"
            pid_output = root / "launch.pid.json"
            exit_status_output = root / "launch.status.json"

            orch.launch_detached(
                "sleep 0.3",
                cwd=root,
                log_output=log_output,
                pid_output=pid_output,
                exit_status_output=exit_status_output,
            )

            status = json.loads(exit_status_output.read_text())

            self.assertEqual(status["state"], "running")
            self.assertIn("started_at", status)
            self.assertIn("pid", status)

    def test_classifies_running_status_with_dead_pid_as_lost_tracking(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pid_output = root / "launch.pid.json"
            exit_status_output = root / "launch.status.json"
            write_json(pid_output, {"pid": 424242, "started_at": "2026-06-01T20:00:00-0600"})
            write_json(exit_status_output, {"state": "running", "pid": 424242})

            status = orch.classify_launch_tracking(
                pid_output=pid_output,
                exit_status_output=exit_status_output,
                active_pids=set(),
            )

            self.assertEqual(status["state"], "lost_without_exit_status")
            self.assertEqual(status["pid"], 424242)


if __name__ == "__main__":
    unittest.main()
