import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import hard_prompt_generate as gen


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class HardPromptGenerateTests(unittest.TestCase):
    def test_loads_prompt_rows_and_builds_default_model_plan(self):
        with tempfile.TemporaryDirectory() as d:
            prompt_path = Path(d) / "hard.jsonl"
            write_jsonl(
                prompt_path,
                [
                    {"id": "fin01", "pillar": "finance", "prompt": "Explain IRR."},
                    {"id": "viz01", "pillar": "viz", "prompt": "Design a chart."},
                ],
            )

            prompts = gen.load_prompts(prompt_path)
            specs = gen.default_model_specs()
            jobs = gen.plan_jobs(prompts, specs, completed=set(), limit=None)

            self.assertEqual([p["id"] for p in prompts], ["fin01", "viz01"])
            self.assertEqual([spec["id"] for spec in specs], ["base", "v1", "v2_best", "v2_2_iter40"])
            v2_2 = next(spec for spec in specs if spec["id"] == "v2_2_iter40")
            self.assertEqual(v2_2["adapter_path"], "adapters_v2_2_workstation_smoke_from_0200")
            self.assertEqual(
                v2_2["adapter_checkpoint"],
                "adapters_v2_2_workstation_smoke_from_0200/0000040_adapters.safetensors",
            )
            self.assertEqual(len(jobs), 8)
            self.assertEqual(jobs[0]["prompt"]["id"], "fin01")
            self.assertEqual(jobs[0]["model"]["id"], "base")

    def test_resume_skips_completed_model_prompt_pairs(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "generations.jsonl"
            prompts = [
                {"id": "fin01", "pillar": "finance", "prompt": "Explain IRR."},
                {"id": "fin02", "pillar": "finance", "prompt": "Explain YTM."},
            ]
            specs = [{"id": "base", "model": "base-model", "adapter_path": None}]
            write_jsonl(out, [{"model_id": "base", "prompt_id": "fin01", "returncode": 0}])

            completed = gen.completed_pairs(out)
            jobs = gen.plan_jobs(prompts, specs, completed=completed, limit=None)

            self.assertEqual(completed, {("base", "fin01")})
            self.assertEqual(len(jobs), 1)
            self.assertEqual(jobs[0]["prompt"]["id"], "fin02")

    def test_filter_prompts_selects_requested_prompt_ids_in_source_order(self):
        prompts = [
            {"id": "fin01", "pillar": "finance", "prompt": "Explain IRR."},
            {"id": "viz01", "pillar": "viz", "prompt": "Design a chart."},
            {"id": "mix01", "pillar": "mixed", "prompt": "Blend finance and viz."},
        ]

        selected = gen.filter_prompts(prompts, ["mix01", "fin01"])

        self.assertEqual([prompt["id"] for prompt in selected], ["fin01", "mix01"])

    def test_filter_prompts_rejects_unknown_prompt_ids(self):
        prompts = [{"id": "fin01", "pillar": "finance", "prompt": "Explain IRR."}]

        with self.assertRaisesRegex(ValueError, "unknown prompt id"):
            gen.filter_prompts(prompts, ["missing"])

    def test_build_generate_command_uses_sampling_and_adapter_path(self):
        spec = {"id": "v2_best", "model": "mlx-community/Qwen3.6-27B-8bit", "adapter_path": "adapters_eval_tmp"}
        cmd = gen.build_generate_command(spec, "Prompt text", max_tokens=900, temp=0.2, seed=7)

        self.assertEqual(cmd[:3], ["/opt/homebrew/bin/mlx_lm.generate", "--model", "mlx-community/Qwen3.6-27B-8bit"])
        self.assertIn("--adapter-path", cmd)
        self.assertIn("adapters_eval_tmp", cmd)
        self.assertIn("--temp", cmd)
        self.assertIn("0.2", cmd)
        self.assertIn("--verbose", cmd)
        self.assertIn("False", cmd)
        self.assertIn("Prompt text", cmd)
        self.assertIn("--chat-template-config", cmd)
        self.assertIn(json.dumps({"enable_thinking": False}), cmd)

    def test_build_generate_command_can_override_chat_template_config(self):
        spec = {"id": "base", "model": "base-model", "adapter_path": None}

        cmd = gen.build_generate_command(
            spec,
            "Prompt text",
            max_tokens=128,
            temp=0.0,
            seed=1,
            chat_template_config={"enable_thinking": True},
        )

        self.assertIn("--chat-template-config", cmd)
        self.assertIn(json.dumps({"enable_thinking": True}), cmd)

    def test_apply_context_packs_adds_generation_prompt_without_losing_original_prompt(self):
        with tempfile.TemporaryDirectory() as d:
            context_path = Path(d) / "contexts.jsonl"
            write_jsonl(
                context_path,
                [
                    {
                        "prompt_id": "viz07",
                        "context_count": 1,
                        "retrieval_context": "[[viz:rate_hike_coverage_scrolly]] coverage bridge context",
                        "augmented_prompt": "Use the retrieved context.\n\nUser prompt: Build the chart.",
                        "contexts": [{"context_id": "viz:rate_hike_coverage_scrolly", "citation": "[[viz:rate_hike_coverage_scrolly]]"}],
                    },
                    {
                        "prompt_id": "fin06",
                        "context_count": 0,
                        "retrieval_context": "",
                        "augmented_prompt": "Explain caps and swaptions.",
                        "contexts": [],
                    },
                ],
            )
            prompts = [
                {"id": "viz07", "pillar": "finance-dataviz", "prompt": "Build the chart."},
                {"id": "fin06", "pillar": "finance-reasoning", "prompt": "Explain caps and swaptions."},
            ]

            packs = gen.load_context_packs(context_path)
            augmented = gen.apply_context_packs(prompts, packs)

            self.assertEqual(augmented[0]["prompt"], "Build the chart.")
            self.assertEqual(augmented[0]["generation_prompt"], "Use the retrieved context.\n\nUser prompt: Build the chart.")
            self.assertEqual(augmented[0]["retrieval_context_count"], 1)
            self.assertEqual(augmented[0]["retrieval_context_ids"], ["viz:rate_hike_coverage_scrolly"])
            self.assertEqual(augmented[1]["generation_prompt"], "Explain caps and swaptions.")
            self.assertEqual(augmented[1]["retrieval_context_count"], 0)

    def test_dry_run_writes_plan_without_generation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prompt_path = root / "hard.jsonl"
            output = root / "generations.jsonl"
            report = root / "report.json"
            write_jsonl(prompt_path, [{"id": "fin01", "pillar": "finance", "prompt": "Explain IRR."}])

            rc = gen.main(
                [
                    "--prompts",
                    str(prompt_path),
                    "--output",
                    str(output),
                    "--report-json",
                    str(report),
                    "--model-id",
                    "base",
                    "--limit",
                    "1",
                    "--dry-run",
                ]
            )

            self.assertEqual(rc, 0)
            self.assertFalse(output.exists())
            payload = json.loads(report.read_text())
            self.assertEqual(payload["status"], "dry_run")
            self.assertEqual(payload["planned_jobs"], 1)
            self.assertEqual(payload["models"], ["base"])

    def test_dry_run_accepts_custom_model_spec_json(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prompt_path = root / "hard.jsonl"
            spec_path = root / "spec.json"
            report = root / "report.json"
            write_jsonl(prompt_path, [{"id": "fin01", "pillar": "finance", "prompt": "Explain IRR."}])
            spec_path.write_text(
                json.dumps(
                    {
                        "id": "v2_8_best",
                        "label": "v2.8 best local checkpoint",
                        "model": "mlx-community/Qwen3.6-27B-8bit",
                        "adapter_path": str(root / "adapters_v2_8_best"),
                        "adapter_checkpoint": str(root / "ckpt.safetensors"),
                    }
                )
                + "\n"
            )
            (root / "adapters_v2_8_best").mkdir()
            (root / "adapters_v2_8_best" / "adapter_config.json").write_text("{}\n")
            (root / "ckpt.safetensors").write_text("fake")

            rc = gen.main(
                [
                    "--prompts",
                    str(prompt_path),
                    "--model-spec-json",
                    str(spec_path),
                    "--model-id",
                    "v2_8_best",
                    "--report-json",
                    str(report),
                    "--dry-run",
                ]
            )

            self.assertEqual(rc, 0)
            payload = json.loads(report.read_text())
            self.assertEqual(payload["models"], ["v2_8_best"])
            self.assertEqual(payload["planned_jobs"], 1)

    def test_dry_run_reports_retrieval_context_pack_usage(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prompt_path = root / "hard.jsonl"
            context_path = root / "contexts.jsonl"
            report = root / "report.json"
            write_jsonl(prompt_path, [{"id": "viz07", "pillar": "finance-dataviz", "prompt": "Build a rate hike scrolly."}])
            write_jsonl(
                context_path,
                [
                    {
                        "prompt_id": "viz07",
                        "context_count": 1,
                        "retrieval_context": "[[viz:rate_hike_coverage_scrolly]] context",
                        "augmented_prompt": "Use context.\n\nUser prompt: Build a rate hike scrolly.",
                        "contexts": [{"context_id": "viz:rate_hike_coverage_scrolly", "citation": "[[viz:rate_hike_coverage_scrolly]]"}],
                    }
                ],
            )

            rc = gen.main(
                [
                    "--prompts",
                    str(prompt_path),
                    "--context-jsonl",
                    str(context_path),
                    "--report-json",
                    str(report),
                    "--model-id",
                    "base",
                    "--limit",
                    "1",
                    "--dry-run",
                ]
            )

            self.assertEqual(rc, 0)
            payload = json.loads(report.read_text())
            self.assertEqual(payload["context_jsonl"], str(context_path))
            self.assertEqual(payload["context_pack_count"], 1)
            self.assertEqual(payload["planned_context_jobs"], 1)

    def test_run_job_records_duration_and_response_word_count(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "generations.jsonl"
            job = {
                "model": {"id": "base", "label": "base model", "model": "base-model", "adapter_path": None},
                "prompt": {"id": "fin01", "pillar": "finance", "prompt": "Explain IRR."},
            }
            completed = SimpleNamespace(returncode=0, stdout="A concise generated answer.", stderr="")

            with patch.object(gen.subprocess, "run", return_value=completed), patch.object(gen.time, "time", side_effect=[100.0, 104.25]):
                record = gen.run_job(job, out, max_tokens=64, temp=0.2, seed=7, system_prompt="system")

            written = json.loads(out.read_text())
            self.assertEqual(record["duration_sec"], 4.25)
            self.assertEqual(record["response_word_count"], 4)
            self.assertEqual(record["chat_template_config"], {"enable_thinking": False})
            self.assertEqual(written["duration_sec"], 4.25)
            self.assertEqual(written["response_word_count"], 4)
            self.assertEqual(written["chat_template_config"], {"enable_thinking": False})

    def test_run_job_sends_generation_prompt_and_records_retrieval_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "generations.jsonl"
            job = {
                "model": {"id": "v2_best", "label": "v2", "model": "base-model", "adapter_path": "adapter"},
                "prompt": {
                    "id": "viz07",
                    "pillar": "finance-dataviz",
                    "prompt": "Build a rate hike scrolly.",
                    "generation_prompt": "Use context.\n\nUser prompt: Build a rate hike scrolly.",
                    "retrieval_context": "[[viz:rate_hike_coverage_scrolly]] context",
                    "retrieval_context_count": 1,
                    "retrieval_context_ids": ["viz:rate_hike_coverage_scrolly"],
                },
            }
            completed = SimpleNamespace(returncode=0, stdout="Generated with context.", stderr="")

            with patch.object(gen.subprocess, "run", return_value=completed) as run_mock, patch.object(
                gen.time, "time", side_effect=[100.0, 101.0]
            ):
                record = gen.run_job(job, out, max_tokens=64, temp=0.2, seed=7, system_prompt="system")

            cmd = run_mock.call_args.args[0]
            prompt_idx = cmd.index("--prompt") + 1
            self.assertEqual(cmd[prompt_idx], "Use context.\n\nUser prompt: Build a rate hike scrolly.")
            self.assertEqual(record["prompt"], "Build a rate hike scrolly.")
            self.assertEqual(record["generation_prompt"], "Use context.\n\nUser prompt: Build a rate hike scrolly.")
            self.assertEqual(record["retrieval_context_count"], 1)
            self.assertEqual(record["retrieval_context_ids"], ["viz:rate_hike_coverage_scrolly"])


if __name__ == "__main__":
    unittest.main()
