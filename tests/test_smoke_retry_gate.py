import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts import smoke_retry_gate as gate


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload) + "\n")


class SmokeRetryGateTests(unittest.TestCase):
    def test_holds_32_layer_retry_when_live_system_audit_warns(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            audit = root / "system.json"
            candidate = root / "candidate.json"
            failed_log = root / "failed.log"
            prior_log = root / "prior.log"
            adapter_dir = root / "adapter"
            adapter_dir.mkdir()
            (adapter_dir / "adapter_config.json").write_text("{}")

            write_json(audit, {"severity": "warn", "high_cpu_processes": [{"command": "WindowServer", "cpu": 45.0}], "training_processes": []})
            write_json(candidate, {"severity": "pass", "splits": {"train": {"rows": 1142}}, "overlaps": {}})
            failed_log.write_text("Starting training..., iters: 40\nRuntimeError: [metal::malloc] Resource limit (499000) exceeded.\n")
            prior_log.write_text("Iter 40: Train loss 0.907, Learning Rate 3.0e-06, It/sec 0.042, Tokens/sec 29.484, Trained Tokens 30461, Peak mem 83.911 GB\n")

            report = gate.build_report(
                system_audit=audit,
                candidate_data_audit=candidate,
                failed_32_log=failed_log,
                prior_success_32_log=prior_log,
                adapter_dir=adapter_dir,
                config_path=Path("config/lora_v2_2_workstation_smoke_from_0200.yaml"),
                clean_resource_limit_failures=0,
            )

            self.assertEqual(report["decision"], "hold_for_clean_system")
            self.assertFalse(report["actions"]["retry_32_allowed"])
            self.assertFalse(report["actions"]["fallback_24_allowed"])
            self.assertIn("system audit severity is warn", report["blockers"])

    def test_allows_single_32_layer_retry_after_noisy_resource_limit_when_system_is_clean(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            audit = root / "system.json"
            candidate = root / "candidate.json"
            failed_log = root / "failed.log"
            prior_log = root / "prior.log"
            adapter_dir = root / "adapter"
            adapter_dir.mkdir()
            (adapter_dir / "adapter_config.json").write_text("{}")

            write_json(audit, {"severity": "pass", "high_cpu_processes": [], "training_processes": []})
            write_json(candidate, {"severity": "pass", "splits": {"train": {"rows": 1142}}, "overlaps": {}})
            failed_log.write_text("Starting training..., iters: 40\nRuntimeError: [metal::malloc] Resource limit (499000) exceeded.\n")
            prior_log.write_text("Iter 40: Train loss 0.907, Learning Rate 3.0e-06, It/sec 0.042, Tokens/sec 29.484, Trained Tokens 30461, Peak mem 83.911 GB\n")

            report = gate.build_report(
                system_audit=audit,
                candidate_data_audit=candidate,
                failed_32_log=failed_log,
                prior_success_32_log=prior_log,
                adapter_dir=adapter_dir,
                config_path=Path("config/lora_v2_2_workstation_smoke_from_0200.yaml"),
                clean_resource_limit_failures=0,
            )

            self.assertEqual(report["decision"], "retry_32_in_clean_window")
            self.assertTrue(report["actions"]["retry_32_allowed"])
            self.assertFalse(report["actions"]["fallback_24_allowed"])
            self.assertIn("train_lora_fixedpad.py", report["next_command"])

    def test_recommends_24_layer_isolation_after_repeated_clean_32_layer_resource_limits(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            audit = root / "system.json"
            candidate = root / "candidate.json"
            failed_log = root / "failed.log"
            prior_log = root / "prior.log"
            adapter_dir = root / "adapter"
            adapter_dir.mkdir()
            (adapter_dir / "adapter_config.json").write_text("{}")

            write_json(audit, {"severity": "pass", "high_cpu_processes": [], "training_processes": []})
            write_json(candidate, {"severity": "pass", "splits": {"train": {"rows": 1142}}, "overlaps": {}})
            failed_log.write_text("Starting training..., iters: 40\nRuntimeError: [metal::malloc] Resource limit (499000) exceeded.\n")
            prior_log.write_text("Iter 40: Train loss 0.907, Learning Rate 3.0e-06, It/sec 0.042, Tokens/sec 29.484, Trained Tokens 30461, Peak mem 83.911 GB\n")

            report = gate.build_report(
                system_audit=audit,
                candidate_data_audit=candidate,
                failed_32_log=failed_log,
                prior_success_32_log=prior_log,
                adapter_dir=adapter_dir,
                config_path=Path("config/lora_v2_2_workstation_smoke_from_0200.yaml"),
                clean_resource_limit_failures=2,
            )

            self.assertEqual(report["decision"], "run_24_layer_isolation")
            self.assertFalse(report["actions"]["retry_32_allowed"])
            self.assertTrue(report["actions"]["fallback_24_allowed"])

    def test_script_runs_directly_and_writes_report_data(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            audit = root / "system.json"
            candidate = root / "candidate.json"
            failed_log = root / "failed.log"
            prior_log = root / "prior.log"
            adapter_dir = root / "adapter"
            output_json = root / "gate.json"
            output_html = root / "gate.html"
            adapter_dir.mkdir()
            (adapter_dir / "adapter_config.json").write_text("{}")

            write_json(audit, {"severity": "warn", "high_cpu_processes": [{"command": "WindowServer", "cpu": 45.0}], "training_processes": []})
            write_json(candidate, {"severity": "pass", "splits": {"train": {"rows": 1142}}, "overlaps": {}})
            failed_log.write_text("Starting training..., iters: 40\nRuntimeError: [metal::malloc] Resource limit (499000) exceeded.\n")
            prior_log.write_text("Iter 40: Train loss 0.907, Learning Rate 3.0e-06, It/sec 0.042, Tokens/sec 29.484, Trained Tokens 30461, Peak mem 83.911 GB\n")

            proc = subprocess.run(
                [
                    "python3",
                    "scripts/smoke_retry_gate.py",
                    "--system-audit",
                    str(audit),
                    "--candidate-data-audit",
                    str(candidate),
                    "--failed-32-log",
                    str(failed_log),
                    "--prior-success-32-log",
                    str(prior_log),
                    "--adapter-dir",
                    str(adapter_dir),
                    "--config-path",
                    "config/lora_v2_2_workstation_smoke_from_0200.yaml",
                    "--output-json",
                    str(output_json),
                    "--output-html",
                    str(output_html),
                ],
                cwd=Path(__file__).resolve().parents[1],
                text=True,
                capture_output=True,
            )

            self.assertEqual(proc.returncode, 1)
            self.assertTrue(output_json.exists())
            self.assertIn('"decision": "hold_for_clean_system"', output_json.read_text())
            self.assertIn('id="report-data"', output_html.read_text())


if __name__ == "__main__":
    unittest.main()
