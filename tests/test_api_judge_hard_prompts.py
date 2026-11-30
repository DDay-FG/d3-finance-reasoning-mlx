import json
import os
import tempfile
import unittest
from unittest import mock
from pathlib import Path


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class ApiJudgeHardPromptTests(unittest.TestCase):
    def test_builds_blind_pairwise_jobs_with_budget_estimate_without_spend(self):
        from scripts import api_judge_hard_prompts

        rows = [
            {
                "model_id": "base",
                "prompt_id": "fin01",
                "pillar": "finance-reasoning",
                "prompt": "Explain MOIC versus IRR.",
                "response": "Base answer with a plausible but incomplete explanation.",
                "returncode": 0,
            },
            {
                "model_id": "v2_best",
                "prompt_id": "fin01",
                "pillar": "finance-reasoning",
                "prompt": "Explain MOIC versus IRR.",
                "response": "V2 answer that explains the timing math and flags the five-year inconsistency.",
                "returncode": 0,
            },
        ]

        plan = api_judge_hard_prompts.build_dry_run_plan(
            generation_rows=rows,
            candidate_model="v2_best",
            baseline_models=["base"],
            judge_model="claude-opus-4-8",
            budget_cap_usd=1.0,
            max_output_tokens=700,
        )

        self.assertEqual(plan["severity"], "pass")
        self.assertEqual(plan["status"], "dry_run")
        self.assertEqual(plan["planned_jobs"], 1)
        job = plan["jobs"][0]
        self.assertEqual(job["candidate_model"], "v2_best")
        self.assertEqual(job["baseline_model"], "base")
        self.assertNotIn("v2_best", job["judge_prompt"])
        self.assertNotIn("base", job["judge_prompt"])
        self.assertIn(job["response_a_model"], {"base", "v2_best"})
        self.assertIn(job["response_b_model"], {"base", "v2_best"})
        self.assertGreater(job["estimated_cost_usd"], 0)
        self.assertLess(plan["estimated_total_cost_usd"], 1.0)

    def test_budget_guard_blocks_over_cap_plan(self):
        from scripts import api_judge_hard_prompts

        long_response = "finance reasoning " * 5000
        rows = [
            {"model_id": "base", "prompt_id": "fin01", "pillar": "finance", "prompt": "Prompt", "response": long_response, "returncode": 0},
            {"model_id": "v2_best", "prompt_id": "fin01", "pillar": "finance", "prompt": "Prompt", "response": long_response, "returncode": 0},
        ]

        plan = api_judge_hard_prompts.build_dry_run_plan(
            generation_rows=rows,
            candidate_model="v2_best",
            baseline_models=["base"],
            judge_model="claude-opus-4-8",
            budget_cap_usd=0.0001,
            max_output_tokens=700,
        )

        self.assertEqual(plan["severity"], "fail")
        self.assertTrue(plan["blocked_by_budget"])
        self.assertGreater(plan["estimated_total_cost_usd"], plan["budget_cap_usd"])

    def test_cli_writes_plan_report_html_and_empty_eval_ledger(self):
        from scripts import api_judge_hard_prompts

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            generations = root / "generations.jsonl"
            tasks = root / "judge_tasks.jsonl"
            report_json = root / "judge_report.json"
            report_html = root / "judge_report.html"
            ledger = root / "cost_ledger_eval.jsonl"
            write_jsonl(
                generations,
                [
                    {"model_id": "base", "prompt_id": "fin01", "pillar": "finance", "prompt": "Prompt", "response": "Base response.", "returncode": 0},
                    {
                        "model_id": "v2_best",
                        "prompt_id": "fin01",
                        "pillar": "finance",
                        "prompt": "Prompt",
                        "response": "Candidate response.",
                        "returncode": 0,
                    },
                ],
            )

            rc = api_judge_hard_prompts.main(
                [
                    "--generations",
                    str(generations),
                    "--output-jsonl",
                    str(tasks),
                    "--report-json",
                    str(report_json),
                    "--report-html",
                    str(report_html),
                    "--eval-ledger",
                    str(ledger),
                    "--candidate-model",
                    "v2_best",
                    "--baseline-model",
                    "base",
                    "--budget-cap-usd",
                    "1",
                ]
            )

            self.assertEqual(rc, 0)
            payload = json.loads(report_json.read_text())
            self.assertEqual(payload["status"], "dry_run")
            self.assertEqual(payload["planned_jobs"], 1)
            self.assertEqual(len(tasks.read_text().strip().splitlines()), 1)
            self.assertEqual(ledger.read_text(), "")
            self.assertIn("report-data", report_html.read_text())

    def test_execute_refuses_without_api_key(self):
        from scripts import api_judge_hard_prompts

        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                api_judge_hard_prompts.resolve_api_key("ANTHROPIC_API_KEY")

    def test_cli_execute_without_key_returns_clean_error_without_outputs(self):
        from scripts import api_judge_hard_prompts

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            generations = root / "generations.jsonl"
            tasks = root / "tasks.jsonl"
            report_json = root / "report.json"
            report_html = root / "report.html"
            ledger = root / "ledger.jsonl"
            write_jsonl(
                generations,
                [
                    {"model_id": "base", "prompt_id": "fin01", "pillar": "finance", "prompt": "Prompt", "response": "Base response.", "returncode": 0},
                    {"model_id": "v2_best", "prompt_id": "fin01", "pillar": "finance", "prompt": "Prompt", "response": "Candidate response.", "returncode": 0},
                ],
            )
            with mock.patch.dict(os.environ, {}, clear=True):
                rc = api_judge_hard_prompts.main(
                    [
                        "--generations",
                        str(generations),
                        "--output-jsonl",
                        str(tasks),
                        "--report-json",
                        str(report_json),
                        "--report-html",
                        str(report_html),
                        "--eval-ledger",
                        str(ledger),
                        "--candidate-model",
                        "v2_best",
                        "--baseline-model",
                        "base",
                        "--budget-cap-usd",
                        "1",
                        "--execute",
                    ]
                )

            self.assertEqual(rc, 3)
            self.assertFalse(tasks.exists())
            self.assertFalse(report_json.exists())
            self.assertFalse(report_html.exists())
            self.assertFalse(ledger.exists())

    def test_execute_jobs_appends_judged_rows_and_eval_ledger_usage(self):
        from scripts import api_judge_hard_prompts

        class FakeClient:
            def create_message(self, *, model, prompt, max_tokens):
                return {
                    "id": "msg_fake",
                    "model": model,
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(
                                {
                                    "winner": "A",
                                    "confidence": 0.82,
                                    "scores": {"A": 8, "B": 6},
                                    "failure_modes": ["minor omission"],
                                    "rationale": "A is more numerically precise.",
                                }
                            ),
                        }
                    ],
                    "usage": {"input_tokens": 120, "output_tokens": 80},
                }

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            tasks = root / "tasks.jsonl"
            ledger = root / "cost_ledger_eval.jsonl"
            job = {
                "status": "planned",
                "judge_model": "claude-opus-4-8",
                "prompt_id": "fin01",
                "pillar": "finance",
                "candidate_model": "v2_best",
                "baseline_model": "base",
                "candidate_slot": "A",
                "baseline_slot": "B",
                "judge_prompt": "Judge response A and response B.",
                "estimated_cost_usd": 0.02,
            }
            write_jsonl(tasks, [job])

            result = api_judge_hard_prompts.execute_judge_tasks(
                jobs=[job],
                client=FakeClient(),
                output_jsonl=tasks,
                eval_ledger=ledger,
                pricing={"input": 5.0, "output": 25.0, "cache_write": 6.25, "cache_read": 0.5},
                budget_cap_usd=1.0,
                max_output_tokens=700,
            )

            self.assertEqual(result["executed_jobs"], 1)
            rows = [json.loads(line) for line in tasks.read_text().splitlines() if line.strip()]
            self.assertEqual(rows[-1]["status"], "judged")
            self.assertEqual(rows[-1]["judge_result"]["winner"], "A")
            self.assertEqual(rows[-1]["candidate_won"], True)
            ledger_rows = [json.loads(line) for line in ledger.read_text().splitlines() if line.strip()]
            self.assertEqual(len(ledger_rows), 1)
            self.assertEqual(ledger_rows[0]["input_tokens"], 120)
            self.assertEqual(ledger_rows[0]["output_tokens"], 80)
            self.assertGreater(ledger_rows[0]["cost_usd"], 0)

    def test_execute_jobs_blocks_when_existing_ledger_plus_estimate_exceeds_cap(self):
        from scripts import api_judge_hard_prompts

        class UnusedClient:
            def create_message(self, *, model, prompt, max_tokens):
                raise AssertionError("client should not be called when budget is already exceeded")

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ledger = root / "cost_ledger_eval.jsonl"
            output = root / "tasks.jsonl"
            write_jsonl(ledger, [{"cost_usd": 0.99}])
            job = {"status": "planned", "judge_model": "claude-opus-4-8", "prompt_id": "fin01", "judge_prompt": "Prompt", "estimated_cost_usd": 0.02}

            with self.assertRaises(RuntimeError):
                api_judge_hard_prompts.execute_judge_tasks(
                    jobs=[job],
                    client=UnusedClient(),
                    output_jsonl=output,
                    eval_ledger=ledger,
                    pricing={"input": 5.0, "output": 25.0, "cache_write": 6.25, "cache_read": 0.5},
                    budget_cap_usd=1.0,
                    max_output_tokens=700,
                )


if __name__ == "__main__":
    unittest.main()
