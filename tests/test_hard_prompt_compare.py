import json
import tempfile
import unittest
from pathlib import Path


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def long_answer(prefix: str, *, terminal: str = ".") -> str:
    body = " ".join(f"{prefix}{idx}" for idx in range(55))
    return f"{body}{terminal}"


class HardPromptCompareTests(unittest.TestCase):
    def test_compares_flag_deltas_and_prioritizes_candidate_regressions(self):
        from scripts import hard_prompt_compare

        prompts = [
            {"id": "p1", "pillar": "finance-reasoning", "prompt": "Explain MOIC vs IRR."},
            {"id": "p2", "pillar": "finance-dataviz", "prompt": "Design a coverage-ratio scrolly."},
            {"id": "p3", "pillar": "chart-selection", "prompt": "Choose a chart for migration flows."},
        ]
        rows = [
            {
                "model_id": "v2_best",
                "prompt_id": "p1",
                "pillar": "finance-reasoning",
                "prompt": prompts[0]["prompt"],
                "response": long_answer("base"),
                "returncode": 0,
            },
            {
                "model_id": "v2_2_iter40",
                "prompt_id": "p1",
                "pillar": "finance-reasoning",
                "prompt": prompts[0]["prompt"],
                "response": long_answer("candidate"),
                "returncode": 0,
            },
            {
                "model_id": "v2_best",
                "prompt_id": "p2",
                "pillar": "finance-dataviz",
                "prompt": prompts[1]["prompt"],
                "response": long_answer("baseline", terminal=""),
                "returncode": 0,
            },
            {
                "model_id": "v2_2_iter40",
                "prompt_id": "p2",
                "pillar": "finance-dataviz",
                "prompt": prompts[1]["prompt"],
                "response": long_answer("candidate"),
                "returncode": 0,
            },
            {
                "model_id": "v2_best",
                "prompt_id": "p3",
                "pillar": "chart-selection",
                "prompt": prompts[2]["prompt"],
                "response": long_answer("baseline"),
                "returncode": 0,
            },
            {
                "model_id": "v2_2_iter40",
                "prompt_id": "p3",
                "pillar": "chart-selection",
                "prompt": prompts[2]["prompt"],
                "response": long_answer("candidate", terminal=""),
                "returncode": 0,
            },
        ]

        report = hard_prompt_compare.compare_models(
            prompts=prompts,
            rows=rows,
            baseline_model="v2_best",
            candidate_model="v2_2_iter40",
        )

        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["summary"]["compared_prompts"], 3)
        self.assertEqual(report["summary"]["candidate_flagged_prompts"], 1)
        self.assertEqual(report["summary"]["baseline_flagged_prompts"], 1)
        self.assertEqual(report["summary"]["candidate_new_flag_prompts"], 1)
        self.assertEqual(report["summary"]["candidate_resolved_flag_prompts"], 1)
        self.assertEqual(report["review_queue"][0]["prompt_id"], "p3")
        self.assertIn("candidate_new_flags", report["review_queue"][0]["review_reasons"])
        comparison_by_id = {row["prompt_id"]: row for row in report["comparisons"]}
        self.assertEqual(comparison_by_id["p2"]["verdict"], "candidate_resolved_baseline_flags")
        self.assertEqual(comparison_by_id["p3"]["verdict"], "candidate_new_flags")

    def test_cli_writes_json_html_and_embedded_report_data(self):
        from scripts import hard_prompt_compare

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prompts_path = root / "prompts.jsonl"
            generations_path = root / "generations.jsonl"
            output_json = root / "compare.json"
            output_html = root / "compare.html"
            prompts = [{"id": "p1", "pillar": "finance", "prompt": "Prompt"}]
            rows = [
                {
                    "model_id": "v2_best",
                    "prompt_id": "p1",
                    "pillar": "finance",
                    "prompt": "Prompt",
                    "response": long_answer("baseline"),
                    "returncode": 0,
                },
                {
                    "model_id": "v2_2_iter40",
                    "prompt_id": "p1",
                    "pillar": "finance",
                    "prompt": "Prompt",
                    "response": long_answer("candidate"),
                    "returncode": 0,
                },
            ]
            write_jsonl(prompts_path, prompts)
            write_jsonl(generations_path, rows)

            rc = hard_prompt_compare.main(
                [
                    "--prompts",
                    str(prompts_path),
                    "--generations",
                    str(generations_path),
                    "--baseline-model",
                    "v2_best",
                    "--candidate-model",
                    "v2_2_iter40",
                    "--output-json",
                    str(output_json),
                    "--output-html",
                    str(output_html),
                ]
            )

            self.assertEqual(rc, 0)
            payload = json.loads(output_json.read_text())
            self.assertEqual(payload["status"], "complete")
            self.assertEqual(payload["summary"]["compared_prompts"], 1)
            html = output_html.read_text()
            self.assertIn("Hard Prompt Model Comparison", html)
            self.assertIn("report-data", html)
