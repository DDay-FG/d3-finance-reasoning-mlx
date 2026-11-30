import json
import tempfile
import unittest
from pathlib import Path


class FakeTokenizer:
    def apply_chat_template(self, messages, tools=None, return_dict=False):
        tokens = []
        for message in messages:
            tokens.extend(str(message.get("role", "")).split())
            tokens.extend(str(message.get("content", "")).split())
        return list(range(len(tokens)))

    def encode(self, text, add_special_tokens=False):
        return list(range(len(str(text).split())))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def chat_row(row_id: str, reasoning_words: int, answer: str) -> dict:
    reasoning = " ".join(f"r{i}" for i in range(reasoning_words))
    return {
        "id": row_id,
        "source": "test",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": f"<think> {reasoning} </think> {answer}"},
        ],
    }


class TailBudgetAuditTests(unittest.TestCase):
    def test_reports_answer_tail_drop_risk_when_prefix_truncation_hits_answer(self):
        from scripts import tail_budget_audit

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "train.jsonl"
            write_jsonl(
                path,
                [
                    chat_row("short", 2, "final answer ok"),
                    chat_row("long", 12, "critical final answer tail"),
                ],
            )

            report = tail_budget_audit.build_report(
                path=path,
                tokenizer=FakeTokenizer(),
                max_seq_length=12,
                sample_limit=5,
            )

            self.assertEqual(report["severity"], "fail")
            self.assertEqual(report["metrics"]["rows"], 2)
            self.assertEqual(report["metrics"]["over_max_seq_rows"], 1)
            self.assertEqual(report["metrics"]["answer_tail_risk_rows"], 1)
            self.assertEqual(report["risk_rows"][0]["id"], "long")
            self.assertGreater(report["risk_rows"][0]["answer_tail_dropped_tokens"], 0)

    def test_passes_when_rows_fit_sequence_budget(self):
        from scripts import tail_budget_audit

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "train.jsonl"
            write_jsonl(path, [chat_row("short", 2, "final answer ok")])

            report = tail_budget_audit.build_report(
                path=path,
                tokenizer=FakeTokenizer(),
                max_seq_length=40,
                sample_limit=5,
            )

            self.assertEqual(report["severity"], "pass")
            self.assertEqual(report["metrics"]["over_max_seq_rows"], 0)
            self.assertEqual(report["risk_rows"], [])

    def test_html_embeds_report_data(self):
        from scripts import tail_budget_audit

        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / "report.html"
            report = {
                "severity": "pass",
                "generated_at": "2026-06-02T00:00:00-0600",
                "path": "train.jsonl",
                "max_seq_length": 1152,
                "metrics": {"rows": 1, "over_max_seq_rows": 0, "answer_tail_risk_rows": 0},
                "risk_rows": [],
                "boundary": "audit only",
            }

            tail_budget_audit.write_html(output, report)

            text = output.read_text()
            self.assertIn('id="report-data"', text)
            self.assertIn("Tail Budget Audit", text)


if __name__ == "__main__":
    unittest.main()
