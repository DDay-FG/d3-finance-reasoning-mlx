import json
import tempfile
import unittest
from pathlib import Path


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def chat_row(row_id: str, prompt: str) -> dict:
    return {
        "id": row_id,
        "source": "test",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": "<think>reason carefully</think> final answer"},
        ],
    }


class EvalPromptLeakageAuditTests(unittest.TestCase):
    def test_exact_eval_prompt_overlap_fails(self):
        from scripts import eval_prompt_leakage_audit as audit

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            train = root / "train.jsonl"
            eval_prompts = root / "eval.jsonl"
            prompt = "Build an LBO model and calculate MOIC and IRR from the supplied assumptions."
            write_jsonl(train, [chat_row("train-1", prompt)])
            write_jsonl(eval_prompts, [{"id": "fin01", "prompt": prompt}])

            report = audit.build_report(train_path=train, eval_paths=[eval_prompts])

            self.assertEqual(report["severity"], "fail")
            self.assertEqual(report["metrics"]["exact_overlaps"], 1)
            self.assertEqual(report["exact_overlaps"][0]["train_id"], "train-1")
            self.assertEqual(report["exact_overlaps"][0]["eval_id"], "fin01")

    def test_near_duplicate_eval_prompt_warns_without_exact_overlap(self):
        from scripts import eval_prompt_leakage_audit as audit

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            train = root / "train.jsonl"
            eval_prompts = root / "eval.jsonl"
            write_jsonl(
                train,
                [
                    chat_row(
                        "train-1",
                        "Build a three statement LBO bridge and explain why MOIC and IRR diverge when interim distributions arrive early.",
                    )
                ],
            )
            write_jsonl(
                eval_prompts,
                [
                    {
                        "id": "fin01",
                        "prompt": "Build a three-statement LBO bridge, then explain why MOIC and IRR diverge when interim distributions arrive early.",
                    }
                ],
            )

            report = audit.build_report(train_path=train, eval_paths=[eval_prompts], near_threshold=0.8)

            self.assertEqual(report["severity"], "warn")
            self.assertEqual(report["metrics"]["exact_overlaps"], 0)
            self.assertEqual(report["metrics"]["near_overlaps"], 1)
            self.assertGreaterEqual(report["near_overlaps"][0]["score"], 0.8)

    def test_cli_writes_json_and_html_report_data(self):
        from scripts import eval_prompt_leakage_audit as audit

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            train = root / "train.jsonl"
            hard = root / "hard.jsonl"
            out_json = root / "report.json"
            out_html = root / "report.html"
            write_jsonl(train, [chat_row("train-1", "Explain when a slope chart is better than a grouped bar chart.")])
            write_jsonl(hard, [{"id": "viz01", "prompt": "Select a chart for comparing financial metrics over time."}])

            rc = audit.main(
                [
                    "--train-path",
                    str(train),
                    "--eval-path",
                    str(hard),
                    "--output-json",
                    str(out_json),
                    "--output-html",
                    str(out_html),
                ]
            )

            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out_json.read_text())["severity"], "pass")
            self.assertIn('id="report-data"', out_html.read_text())


if __name__ == "__main__":
    unittest.main()
