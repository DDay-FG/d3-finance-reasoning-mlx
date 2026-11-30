import json
import tempfile
import unittest
from pathlib import Path


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


class ModelStackInventoryTests(unittest.TestCase):
    def test_inventory_finds_27b_artifacts_and_plans_safe_smoke_eval(self):
        from scripts import model_stack_inventory

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_json(root / "qwen3.6-opus48-d3-mlx-8bit/config.json", {"model_type": "qwen3_5"})
            (root / "qwen3.6-opus48-d3-mlx-8bit/model-00001-of-00006.safetensors").write_text("weights")
            write_json(root / "qwen3.6-opus48-d3-mlx-8bit/tokenizer_config.json", {})
            (root / "adapters/0000600_adapters.safetensors").parent.mkdir(parents=True)
            (root / "adapters/0000600_adapters.safetensors").write_text("v1")
            (root / "adapters_v2_clean_continue_from_0100/0000200_adapters.safetensors").parent.mkdir(parents=True)
            (root / "adapters_v2_clean_continue_from_0100/0000200_adapters.safetensors").write_text("v2")
            (root / "adapters_v2_2_workstation_smoke_from_0200/0000040_adapters.safetensors").parent.mkdir(parents=True)
            (root / "adapters_v2_2_workstation_smoke_from_0200/0000040_adapters.safetensors").write_text("v2.2")
            write_json(
                root / "reports/system-activity-audit-2026-06-01-post-workstation-alignment.json",
                {"severity": "pass", "training_processes": [], "high_cpu_processes": []},
            )
            (root / "eval").mkdir()
            (root / "eval/hard_prompts.jsonl").write_text('{"id":"fin01","pillar":"finance"}\n')

            report = model_stack_inventory.build_inventory(root)
            targets = {target["id"]: target for target in report["targets"]}

            self.assertEqual(report["severity"], "warn")
            self.assertEqual(targets["Qwen3.6-27B"]["status"], "present")
            self.assertEqual(targets["Qwen3.6-35B-A3B"]["status"], "missing")
            self.assertIn("Qwen3-Coder-Next", report["missing_targets"])
            self.assertTrue(report["smoke_eval_plan"]["safe_to_run"])
            self.assertIn("qwen36_27b_v2_best", report["smoke_eval_plan"]["candidates"])
            self.assertEqual(
                report["smoke_eval_plan"]["candidates"]["qwen36_27b_v2_2_iter40"]["model_id"],
                "v2_2_iter40",
            )
            self.assertIn("qwen36_27b_v1_fused", report["smoke_eval_plan"]["candidates"])

    def test_cli_writes_inventory_json_and_html(self):
        from scripts import model_stack_inventory

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out_json = root / "inventory.json"
            out_html = root / "inventory.html"
            rc = model_stack_inventory.main(
                [
                    "--root",
                    str(root),
                    "--output-json",
                    str(out_json),
                    "--output-html",
                    str(out_html),
                ]
            )

            self.assertEqual(rc, 0)
            payload = json.loads(out_json.read_text())
            self.assertIn("targets", payload)
            self.assertIn("smoke_eval_plan", payload)
            html = out_html.read_text()
            self.assertIn("Model Stack Inventory", html)
            self.assertIn("report-data", html)


if __name__ == "__main__":
    unittest.main()
