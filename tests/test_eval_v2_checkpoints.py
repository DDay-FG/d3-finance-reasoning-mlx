import textwrap
import tempfile
import unittest
from pathlib import Path

from scripts import eval_v2_checkpoints as eval_ckpt


class EvalCheckpointSafetyTests(unittest.TestCase):
    def test_loss_regex_ignores_sentence_trailing_period(self):
        output = "Test loss 1.447, Test ppl 4.250."

        match = eval_ckpt.LOSS_RE.search(output)

        self.assertIsNotNone(match)
        self.assertEqual(match.group(1), "1.447")
        self.assertEqual(match.group(2), "4.250")

    def test_detects_active_training_process_for_same_adapter_dir(self):
        ps_output = textwrap.dedent(
            """
              PID  PPID USER STAT %CPU %MEM RSS VSZ ELAPSED COMMAND
             57101 57100 runner SNs+ 56.2 30.4 40762192 549005456 21:24 /opt/homebrew/bin/python scripts/train_lora_fixedpad.py --train --config config/lora_v2_clean.yaml --adapter-path adapters_v2_clean
             57107 57101 runner S+ 0.0 0.0 1840 435301824 21:24 caffeinate -dimsu nice -n 5 env PYTHONUNBUFFERED=1
            """
        )

        active = eval_ckpt.active_training_processes(ps_output, Path("adapters_v2_clean"))

        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["pid"], 57101)
        self.assertIn("train_lora_fixedpad.py", active[0]["command"])

    def test_detects_active_training_process_when_adapter_path_is_in_config(self):
        with tempfile.TemporaryDirectory() as d:
            config = Path(d) / "lora_v2_clean_continue_from_0100.yaml"
            config.write_text('adapter_path: "adapters_v2_clean_continue_from_0100"\n')
            ps_output = textwrap.dedent(
                f"""
                  PID  PPID USER STAT %CPU %MEM RSS VSZ ELAPSED COMMAND
                 98383 98382 runner RNs+ 69.4 29.3 39305840 547809952 13:29 /opt/homebrew/bin/python scripts/train_lora_fixedpad.py --train --config {config}
                """
            )

            active = eval_ckpt.active_training_processes(
                ps_output,
                Path("adapters_v2_clean_continue_from_0100"),
            )

        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["pid"], 98383)

    def test_ignores_training_process_for_other_adapter_dir(self):
        ps_output = textwrap.dedent(
            """
              PID  PPID USER STAT %CPU %MEM RSS VSZ ELAPSED COMMAND
             57101 57100 runner SNs+ 56.2 30.4 40762192 549005456 21:24 /opt/homebrew/bin/python scripts/train_lora_fixedpad.py --train --config config/lora_v2_clean.yaml --adapter-path adapters_other
            """
        )

        active = eval_ckpt.active_training_processes(ps_output, Path("adapters_v2_clean"))

        self.assertEqual(active, [])


if __name__ == "__main__":
    unittest.main()
