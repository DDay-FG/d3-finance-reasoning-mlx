import textwrap
import tempfile
import os
import subprocess
import unittest
from pathlib import Path

from scripts import training_orchestration as orch


class TrainingLogTests(unittest.TestCase):
    def test_parse_train_log_captures_reports_and_resource_limit(self):
        log = textwrap.dedent(
            """
            Starting training..., iters: 3000
            Iter 20: Train loss 1.336, Learning Rate 2.440e-06, It/sec 0.024, Tokens/sec 18.497, Trained Tokens 15557, Peak mem 83.678 GB
            RuntimeError: [metal::malloc] Resource limit (499000) exceeded.
            """
        )

        state = orch.parse_train_log(log)

        self.assertEqual(state.last_iter, 20)
        self.assertEqual(state.status, "resource_limit")
        self.assertAlmostEqual(state.peak_mem_gb, 83.678)
        self.assertIn("Resource limit", state.last_error)

    def test_select_checkpoint_uses_loss_then_earlier_tie(self):
        rows = [
            {"label": "0000100", "test_loss": 1.20, "checkpoint": "0000100_adapters.safetensors"},
            {"label": "0000200", "test_loss": 1.191, "checkpoint": "0000200_adapters.safetensors"},
            {"label": "0000300", "test_loss": 1.189, "checkpoint": "0000300_adapters.safetensors"},
        ]

        selected = orch.select_checkpoint(rows, tie_epsilon=0.01)

        self.assertEqual(selected["label"], "0000200")


class PaddingPolicyTests(unittest.TestCase):
    def test_mlx_dynamic_padding_formula(self):
        self.assertEqual(orch.dynamic_padded_length(734, max_seq_length=1152), 737)
        self.assertEqual(orch.dynamic_padded_length(1151, max_seq_length=1152), 1152)
        self.assertEqual(orch.dynamic_padded_length(1152, max_seq_length=1152), 1152)

    def test_fixed_padding_policy_uses_single_shape(self):
        lengths = [734, 1152, 1070, 657]

        padded = [orch.padded_length(x, max_seq_length=1152, fixed=True) for x in lengths]

        self.assertEqual(padded, [1152, 1152, 1152, 1152])


class SystemAuditTests(unittest.TestCase):
    def test_parse_ps_high_cpu_python_processes(self):
        ps_output = textwrap.dedent(
            """
              PID  PPID USER STAT %CPU %MEM RSS VSZ ELAPSED COMMAND
             1318  1303 runner S 77.5 1.1 1497488 464635440 08:03:59 /path/.venv/bin/python3 /path/macos-mcp
             9080     1 runner S  2.0 0.2 226720 435989680 01:30:06 /usr/bin/codex
            """
        )

        hogs = orch.parse_ps_cpu_hogs(ps_output, cpu_threshold=50.0)

        self.assertEqual(len(hogs), 1)
        self.assertEqual(hogs[0]["pid"], 1318)
        self.assertIn("macos-mcp", hogs[0]["command"])

    def test_build_system_audit_flags_high_cpu_contention(self):
        ps_output = textwrap.dedent(
            """
              PID  PPID USER STAT %CPU %MEM RSS VSZ ELAPSED COMMAND
             1623  1619 runner S 76.0 3.2 4351104 464635440 59:40 /path/.venv/bin/python3 /path/macos-mcp
             57101 57100 runner R 43.5 30.5 40957472 525262352 43:40 python scripts/train_lora_fixedpad.py --adapter-path adapters_v2_clean
             9080     1 runner S  2.0 0.2 226720 435989680 01:30:06 /usr/bin/codex
            """
        )

        report = orch.build_system_audit(ps_output, cpu_threshold=50.0)

        self.assertEqual(report["severity"], "warn")
        self.assertEqual(report["high_cpu_processes"][0]["pid"], 1623)
        self.assertEqual(report["training_processes"][0]["pid"], 57101)

    def test_system_audit_ignores_shell_inspection_commands_containing_training_terms(self):
        ps_output = textwrap.dedent(
            """
              PID  PPID USER STAT %CPU %MEM RSS VSZ ELAPSED COMMAND
              490  3805 runner Ss 0.0 0.0 2640 435308896 00:00 /bin/zsh -lc ps -axo pid,command | awk 'NR==1 || /mlx_lm|train_lora|hard_prompt_generate/'
              558   490 runner R  0.0 0.0 1536 435307888 00:00 awk NR==1 || /mlx_lm|train_lora|hard_prompt_generate/
             57101 57100 runner R 43.5 30.5 40957472 525262352 43:40 python scripts/train_lora_fixedpad.py --adapter-path adapters_v2_clean
            """
        )

        report = orch.build_system_audit(ps_output, cpu_threshold=50.0)

        self.assertEqual([record["pid"] for record in report["training_processes"]], [57101])


class SnapshotTests(unittest.TestCase):
    def test_status_command_handles_missing_default_log(self):
        with tempfile.TemporaryDirectory() as d:
            missing_log = Path(d) / "lost_tmp_train.log"

            return_code = orch.main(["status", "--log", str(missing_log)])

            self.assertEqual(return_code, 0)

    def test_snapshot_reports_progress_checkpoints_and_eval_guard(self):
        log = textwrap.dedent(
            """
            Starting training..., iters: 2200
            Iter 80: Train loss 1.178, Learning Rate 7.840e-06, It/sec 0.042, Tokens/sec 31.259, Trained Tokens 62613, Peak mem 83.678 GB
            Iter 100: Train loss 0.975, Learning Rate 9.640e-06, It/sec 0.043, Tokens/sec 35.508, Trained Tokens 79302, Peak mem 83.678 GB
            Iter 100: Saved adapter weights to adapters_v2_clean/adapters.safetensors and adapters_v2_clean/0000100_adapters.safetensors.
            """
        )
        ps_output = textwrap.dedent(
            """
              PID  PPID USER STAT %CPU %MEM RSS VSZ ELAPSED COMMAND
             57101 57100 runner RNs+ 43.5 30.5 40957472 525262352 43:40 /opt/homebrew/bin/python scripts/train_lora_fixedpad.py --train --config config/lora_v2_clean.yaml --adapter-path adapters_v2_clean
            """
        )
        with tempfile.TemporaryDirectory() as d:
            adapter_dir = Path(d) / "adapters_v2_clean"
            adapter_dir.mkdir()
            (adapter_dir / "adapter_config.json").write_text("{}")
            (adapter_dir / "adapters.safetensors").write_text("latest")
            (adapter_dir / "0000100_adapters.safetensors").write_text("checkpoint")

            snapshot = orch.snapshot_training_run(
                log_text=log,
                adapter_dir=adapter_dir,
                target_iters=2200,
                ps_output=ps_output,
            )

        self.assertEqual(snapshot["last_iter"], 100)
        self.assertEqual(snapshot["status"], "running_or_complete")
        self.assertAlmostEqual(snapshot["progress_pct"], 4.55, places=2)
        self.assertEqual(snapshot["checkpoint_count"], 1)
        self.assertEqual(snapshot["latest_checkpoint"], "0000100_adapters.safetensors")
        self.assertFalse(snapshot["eval_allowed"])
        self.assertEqual(snapshot["active_training_pids"], [57101])

    def test_snapshot_command_handles_missing_reboot_lost_log(self):
        with tempfile.TemporaryDirectory() as d:
            adapter_dir = Path(d) / "adapters_v2_clean_continue_from_0200"
            adapter_dir.mkdir()
            (adapter_dir / "adapter_config.json").write_text("{}")
            output = Path(d) / "snapshot.json"
            missing_log = Path(d) / "lost_tmp_train.log"

            return_code = orch.main(
                [
                    "snapshot",
                    "--log",
                    str(missing_log),
                    "--adapter-dir",
                    str(adapter_dir),
                    "--target-iters",
                    "1900",
                    "--output",
                    str(output),
                ]
            )

            self.assertEqual(return_code, 0)
            self.assertTrue(output.exists())
            self.assertIn('"status": "missing_log"', output.read_text())
            self.assertIn('"log_missing": true', output.read_text())

    def test_snapshot_script_runs_directly_without_pythonpath(self):
        with tempfile.TemporaryDirectory() as d:
            adapter_dir = Path(d) / "adapters_v2_clean_continue_from_0200"
            adapter_dir.mkdir()
            (adapter_dir / "adapter_config.json").write_text("{}")
            output = Path(d) / "snapshot.json"

            proc = subprocess.run(
                [
                    "python3",
                    "scripts/training_orchestration.py",
                    "snapshot",
                    "--log",
                    str(Path(d) / "lost_tmp_train.log"),
                    "--adapter-dir",
                    str(adapter_dir),
                    "--target-iters",
                    "1900",
                    "--output",
                    str(output),
                ],
                cwd=Path(__file__).resolve().parents[1],
                env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
                text=True,
                capture_output=True,
            )

            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(output.exists())


if __name__ == "__main__":
    unittest.main()
