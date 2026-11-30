import json
import tempfile
import unittest
from pathlib import Path


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def chat_row(row_id: str, assistant: str, source: str = "test") -> dict:
    return {
        "id": row_id,
        "source": source,
        "messages": [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": assistant},
        ],
    }


class ReasoningScaffoldAuditTests(unittest.TestCase):
    def test_warns_on_missing_think_scaffolds_by_source(self):
        from scripts import reasoning_scaffold_audit as audit

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "train.jsonl"
            write_jsonl(
                path,
                [
                    chat_row("ok", "<think>compute carefully with supplied facts</think> final answer has enough words"),
                    chat_row("missing", "final answer has enough words but no scaffold", source="repair"),
                ],
            )

            report = audit.build_report(path=path)

            self.assertEqual(report["severity"], "warn")
            self.assertEqual(report["metrics"]["missing_think_rows"], 1)
            self.assertEqual(report["metrics"]["missing_think_sources"], {"repair": 1})
            self.assertEqual(report["missing_think_rows"][0]["id"], "missing")

    def test_warns_on_short_reasoning_or_answer_targets(self):
        from scripts import reasoning_scaffold_audit as audit

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "train.jsonl"
            write_jsonl(
                path,
                [
                    chat_row("short-reason", "<think>thin</think> final answer has enough words"),
                    chat_row("short-answer", "<think>reasoning has enough words for this audit</think> tiny"),
                ],
            )

            report = audit.build_report(path=path, min_reasoning_words=3, min_answer_words=3)

            self.assertEqual(report["severity"], "warn")
            self.assertEqual(report["metrics"]["short_reasoning_rows"], 1)
            self.assertEqual(report["metrics"]["short_answer_rows"], 1)

    def test_passes_when_rows_have_reasoning_and_substantive_answers(self):
        from scripts import reasoning_scaffold_audit as audit

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "train.jsonl"
            write_jsonl(
                path,
                [chat_row("ok", "<think>compare supplied facts before answering</think> final answer has enough words")],
            )

            report = audit.build_report(path=path, min_reasoning_words=3, min_answer_words=3)

            self.assertEqual(report["severity"], "pass")
            self.assertEqual(report["metrics"]["missing_think_rows"], 0)
            self.assertEqual(report["missing_think_rows"], [])

    def test_approved_missing_think_source_is_tracked_without_warning(self):
        from scripts import reasoning_scaffold_audit as audit

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "train.jsonl"
            write_jsonl(
                path,
                [
                    chat_row(
                        "direct-answer",
                        "direct final answer with supplied values and no hidden scaffold",
                        source="local_workstation_canary_adjacent_repairs",
                    )
                ],
            )

            report = audit.build_report(
                path=path,
                min_answer_words=3,
                approved_missing_think_sources={"local_workstation_canary_adjacent_repairs"},
            )

            self.assertEqual(report["severity"], "pass")
            self.assertEqual(report["metrics"]["missing_think_rows"], 0)
            self.assertEqual(report["metrics"]["approved_missing_think_rows"], 1)
            self.assertEqual(report["approved_missing_think_rows"][0]["id"], "direct-answer")

    def test_html_embeds_report_data(self):
        from scripts import reasoning_scaffold_audit as audit

        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / "report.html"
            report = {
                "generated_at": "2026-06-02T00:00:00-0600",
                "severity": "pass",
                "path": "train.jsonl",
                "metrics": {"rows": 1, "missing_think_rows": 0},
                "missing_think_rows": [],
                "short_reasoning_rows": [],
                "short_answer_rows": [],
                "boundary": "audit only",
            }

            audit.write_html(output, report)

            text = output.read_text()
            self.assertIn('id="report-data"', text)
            self.assertIn("Reasoning Scaffold Audit", text)


if __name__ == "__main__":
    unittest.main()
