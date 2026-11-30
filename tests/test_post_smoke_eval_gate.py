import json
import tempfile
import textwrap
import unittest
from pathlib import Path

from scripts import post_smoke_eval_gate as gate


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class PostSmokeEvalGateTests(unittest.TestCase):
    def test_holds_until_smoke_artifacts_exist(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            adapter_dir = root / "adapters_v2_8"

            report = gate.build_report(
                adapter_dir=adapter_dir,
                config_path=root / "lora.yaml",
                validation_output=root / "validation.jsonl",
                eval_data=Path("data/mlx_v2_clean_valid_as_test"),
                model="mlx-community/Qwen3.6-27B-8bit",
                required_checkpoints=["0000020_adapters.safetensors", "0000040_adapters.safetensors"],
                model_spec_output=root / "model-spec.json",
                ps_output="PID PPID USER STAT %CPU %MEM RSS VSZ ELAPSED COMMAND\n",
            )

            self.assertEqual(report["decision"], "hold_for_smoke_completion")
            self.assertFalse(report["actions"]["local_validation_allowed"])
            self.assertFalse(report["actions"]["local_generation_allowed"])
            self.assertFalse(report["actions"]["api_judging_allowed"])
            self.assertIn("adapter dir missing", report["blockers"])
            self.assertIn("0000020_adapters.safetensors missing", report["blockers"])

    def test_plans_local_validation_when_required_checkpoints_exist(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            adapter_dir = root / "adapters_v2_8"
            adapter_dir.mkdir()
            (adapter_dir / "adapter_config.json").write_text("{}\n")
            (adapter_dir / "0000020_adapters.safetensors").write_text("fake20")
            (adapter_dir / "0000040_adapters.safetensors").write_text("fake40")
            validation_output = root / "validation.jsonl"

            report = gate.build_report(
                adapter_dir=adapter_dir,
                config_path=root / "lora.yaml",
                validation_output=validation_output,
                eval_data=Path("data/mlx_v2_clean_valid_as_test"),
                model="mlx-community/Qwen3.6-27B-8bit",
                required_checkpoints=["0000020_adapters.safetensors", "0000040_adapters.safetensors"],
                model_spec_output=root / "model-spec.json",
                ps_output="PID PPID USER STAT %CPU %MEM RSS VSZ ELAPSED COMMAND\n",
            )

            self.assertEqual(report["decision"], "run_local_validation")
            self.assertTrue(report["actions"]["local_validation_allowed"])
            self.assertFalse(report["actions"]["local_generation_allowed"])
            self.assertFalse(report["actions"]["api_judging_allowed"])
            self.assertIn("scripts/eval_v2_checkpoints.py", " ".join(report["next_validation_command"]))
            self.assertIn("--adapter-dir", report["next_validation_command"])
            self.assertIn(str(adapter_dir), report["next_validation_command"])
            self.assertIn(str(validation_output), report["next_validation_command"])

    def test_selects_lowest_clean_validation_checkpoint_for_local_hard_prompts(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            adapter_dir = root / "adapters_v2_8"
            adapter_dir.mkdir()
            (adapter_dir / "adapter_config.json").write_text("{}\n")
            (adapter_dir / "0000020_adapters.safetensors").write_text("fake20")
            (adapter_dir / "0000040_adapters.safetensors").write_text("fake40")
            validation_output = root / "validation.jsonl"
            model_spec_output = root / "model-spec.json"
            write_jsonl(
                validation_output,
                [
                    {"checkpoint": "0000020_adapters.safetensors", "label": "0000020", "returncode": 0, "test_loss": 1.42},
                    {"checkpoint": "0000040_adapters.safetensors", "label": "0000040", "returncode": 0, "test_loss": 1.31},
                ],
            )

            report = gate.build_report(
                adapter_dir=adapter_dir,
                config_path=root / "lora.yaml",
                validation_output=validation_output,
                eval_data=Path("data/mlx_v2_clean_valid_as_test"),
                model="mlx-community/Qwen3.6-27B-8bit",
                required_checkpoints=["0000020_adapters.safetensors", "0000040_adapters.safetensors"],
                model_spec_output=model_spec_output,
                ps_output="PID PPID USER STAT %CPU %MEM RSS VSZ ELAPSED COMMAND\n",
            )

            self.assertEqual(report["decision"], "run_local_hard_prompts")
            self.assertFalse(report["actions"]["api_judging_allowed"])
            self.assertFalse(report["actions"]["fusion_allowed"])
            self.assertTrue(report["actions"]["local_generation_allowed"])
            self.assertEqual(report["selected_checkpoint"], str(adapter_dir / "0000040_adapters.safetensors"))
            self.assertEqual(report["selected_loss"], 1.31)
            self.assertEqual(report["model_spec"]["id"], "v2_8_best")
            self.assertEqual(report["model_spec"]["adapter_checkpoint"], str(adapter_dir / "0000040_adapters.safetensors"))
            self.assertEqual(report["model_spec_output"], str(model_spec_output))

    def test_holds_when_training_process_targets_same_adapter(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            adapter_dir = root / "adapters_v2_8"
            adapter_dir.mkdir()
            (adapter_dir / "adapter_config.json").write_text("{}\n")
            (adapter_dir / "0000020_adapters.safetensors").write_text("fake20")
            (adapter_dir / "0000040_adapters.safetensors").write_text("fake40")
            ps_output = textwrap.dedent(
                f"""
                  PID  PPID USER STAT %CPU %MEM RSS VSZ ELAPSED COMMAND
                 98383 98382 runner RNs+ 69.4 29.3 39305840 547809952 13:29 /opt/homebrew/bin/python scripts/train_lora_fixedpad.py --train --adapter-path {adapter_dir}
                """
            )

            report = gate.build_report(
                adapter_dir=adapter_dir,
                config_path=root / "lora.yaml",
                validation_output=root / "validation.jsonl",
                eval_data=Path("data/mlx_v2_clean_valid_as_test"),
                model="mlx-community/Qwen3.6-27B-8bit",
                required_checkpoints=["0000020_adapters.safetensors", "0000040_adapters.safetensors"],
                model_spec_output=root / "model-spec.json",
                ps_output=ps_output,
            )

            self.assertEqual(report["decision"], "hold_for_training_process")
            self.assertFalse(report["actions"]["local_validation_allowed"])
            self.assertFalse(report["actions"]["local_generation_allowed"])
            self.assertIn("active training process detected", report["blockers"][0])

    def test_main_writes_selected_model_spec_only_after_validation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            adapter_dir = root / "adapters_v2_8"
            adapter_dir.mkdir()
            (adapter_dir / "adapter_config.json").write_text("{}\n")
            (adapter_dir / "0000020_adapters.safetensors").write_text("fake20")
            (adapter_dir / "0000040_adapters.safetensors").write_text("fake40")
            validation_output = root / "validation.jsonl"
            output_json = root / "report.json"
            model_spec_output = root / "model-spec.json"
            write_jsonl(
                validation_output,
                [
                    {"checkpoint": "0000020_adapters.safetensors", "returncode": 0, "test_loss": 1.40},
                    {"checkpoint": "0000040_adapters.safetensors", "returncode": 0, "test_loss": 1.35},
                ],
            )

            rc = gate.main(
                [
                    "--adapter-dir",
                    str(adapter_dir),
                    "--config-path",
                    str(root / "lora.yaml"),
                    "--validation-output",
                    str(validation_output),
                    "--model-spec-output",
                    str(model_spec_output),
                    "--output-json",
                    str(output_json),
                ]
            )

            self.assertEqual(rc, 0)
            report = json.loads(output_json.read_text())
            model_spec = json.loads(model_spec_output.read_text())
            self.assertEqual(report["decision"], "run_local_hard_prompts")
            self.assertEqual(model_spec["id"], "v2_8_best")
            self.assertEqual(model_spec["adapter_checkpoint"], str(adapter_dir / "0000040_adapters.safetensors"))


if __name__ == "__main__":
    unittest.main()
