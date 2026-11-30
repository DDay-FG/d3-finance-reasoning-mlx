import json
import tempfile
import unittest
from pathlib import Path


class SmokeConfigReadinessTests(unittest.TestCase):
    def test_allows_attached_smoke_when_inputs_are_clean_and_system_passes(self):
        from scripts import smoke_config_readiness

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            system = root / "system.json"
            audit = root / "audit.json"
            config = root / "config.yaml"
            resume = root / "resume.safetensors"
            adapter = root / "adapters"
            system.write_text(json.dumps({"severity": "pass", "training_processes": [], "high_cpu_processes": []}))
            audit.write_text(json.dumps({"severity": "pass", "splits": {"train": {"rows": 1143}}}))
            config.write_text("model: test\n")
            resume.write_text("adapter")

            report = smoke_config_readiness.build_report(
                system_audit=system,
                candidate_data_audit=audit,
                config_path=config,
                resume_adapter_file=resume,
                adapter_dir=adapter,
                log_output=root / "train.log",
            )

            self.assertEqual(report["decision"], "attached_smoke_ready")
            self.assertTrue(report["actions"]["attached_smoke_allowed"])
            self.assertIn("train_lora_fixedpad.py", report["launch_command"])
            self.assertIn(str(config), report["launch_command"])
            self.assertEqual(report["candidate"]["train_rows"], 1143)

    def test_holds_when_system_audit_warns_even_if_config_is_ready(self):
        from scripts import smoke_config_readiness

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            system = root / "system.json"
            audit = root / "audit.json"
            config = root / "config.yaml"
            resume = root / "resume.safetensors"
            adapter = root / "adapters"
            system.write_text(json.dumps({"severity": "warn", "training_processes": [], "high_cpu_processes": [{"cpu": 44, "command": "macos-mcp"}]}))
            audit.write_text(json.dumps({"severity": "pass", "splits": {"train": {"rows": 1143}}}))
            config.write_text("model: test\n")
            resume.write_text("adapter")

            report = smoke_config_readiness.build_report(
                system_audit=system,
                candidate_data_audit=audit,
                config_path=config,
                resume_adapter_file=resume,
                adapter_dir=adapter,
                log_output=root / "train.log",
            )

            self.assertEqual(report["decision"], "hold_for_clean_system")
            self.assertFalse(report["actions"]["attached_smoke_allowed"])
            self.assertIn("system audit severity is warn", report["blockers"])

    def test_blocks_when_adapter_dir_already_has_checkpoints(self):
        from scripts import smoke_config_readiness

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            system = root / "system.json"
            audit = root / "audit.json"
            config = root / "config.yaml"
            resume = root / "resume.safetensors"
            adapter = root / "adapters"
            adapter.mkdir()
            (adapter / "0000020_adapters.safetensors").write_text("checkpoint")
            system.write_text(json.dumps({"severity": "pass", "training_processes": [], "high_cpu_processes": []}))
            audit.write_text(json.dumps({"severity": "pass", "splits": {"train": {"rows": 1143}}}))
            config.write_text("model: test\n")
            resume.write_text("adapter")

            report = smoke_config_readiness.build_report(
                system_audit=system,
                candidate_data_audit=audit,
                config_path=config,
                resume_adapter_file=resume,
                adapter_dir=adapter,
                log_output=root / "train.log",
            )

            self.assertEqual(report["decision"], "hold_for_artifact_safety")
            self.assertIn("adapter directory already contains checkpoint files", report["blockers"])

    def test_cli_writes_json_and_html_report_data(self):
        from scripts import smoke_config_readiness

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            system = root / "system.json"
            audit = root / "audit.json"
            config = root / "config.yaml"
            resume = root / "resume.safetensors"
            output_json = root / "readiness.json"
            output_html = root / "readiness.html"
            system.write_text(json.dumps({"severity": "pass", "training_processes": [], "high_cpu_processes": []}))
            audit.write_text(json.dumps({"severity": "pass", "splits": {"train": {"rows": 1143}}}))
            config.write_text("model: test\n")
            resume.write_text("adapter")

            rc = smoke_config_readiness.main(
                [
                    "--system-audit",
                    str(system),
                    "--candidate-data-audit",
                    str(audit),
                    "--config-path",
                    str(config),
                    "--resume-adapter-file",
                    str(resume),
                    "--adapter-dir",
                    str(root / "adapters"),
                    "--log-output",
                    str(root / "train.log"),
                    "--output-json",
                    str(output_json),
                    "--output-html",
                    str(output_html),
                ]
            )

            self.assertEqual(rc, 0)
            payload = json.loads(output_json.read_text())
            self.assertEqual(payload["decision"], "attached_smoke_ready")
            self.assertIn("report-data", output_html.read_text())
