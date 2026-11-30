import json
import tempfile
import unittest
from pathlib import Path


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")


class RepairCitationsTests(unittest.TestCase):
    def test_adds_missing_span_citation_without_touching_already_cited_or_spanless_rows(self):
        from scripts import repair_citations

        rows = [
            {
                "id": "uncited",
                "messages": [
                    {"role": "user", "content": "Question: Compute debt.\n\nEvidence span span_a:\nDebt: 100\nEquity: 400"},
                    {"role": "assistant", "content": "<think>calc</think>\nDebt to equity is 0.25x."},
                ],
            },
            {
                "id": "already",
                "messages": [
                    {"role": "user", "content": "Question: Compute spread.\n\nEvidence span span_b:\n2y 3.4\n10y 4.1"},
                    {"role": "assistant", "content": "<think>calc</think>\nSpread is 70 bps. [[span:span_b]]"},
                ],
            },
            {
                "id": "spanless",
                "messages": [
                    {"role": "user", "content": "Question without evidence."},
                    {"role": "assistant", "content": "<think>ok</think>\nAnswer."},
                ],
            },
        ]

        repaired, report = repair_citations.repair_rows(rows)

        self.assertEqual(report["changed_rows"], 1)
        self.assertEqual(report["already_cited_rows"], 1)
        self.assertEqual(report["skipped_no_span_rows"], 1)
        self.assertIn("[[span:span_a]]", repaired[0]["messages"][-1]["content"])
        self.assertEqual(repaired[1]["messages"][-1]["content"].count("[[span:span_b]]"), 1)
        self.assertNotIn("[[span:", repaired[2]["messages"][-1]["content"])
        self.assertEqual(repaired[0]["metadata"]["citation_repair"]["method"], "append_missing_gold_span_citation")

    def test_cli_writes_repaired_jsonl_and_report(self):
        from scripts import repair_citations

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = root / "rows.jsonl"
            out = root / "rows_cited.jsonl"
            report = root / "report.json"
            write_jsonl(
                src,
                [
                    {
                        "id": "row1",
                        "messages": [
                            {"role": "user", "content": "Question: Compute debt.\n\nEvidence span span_a:\nDebt: 100"},
                            {"role": "assistant", "content": "<think>calc</think>\nDebt is 100."},
                        ],
                    }
                ],
            )

            rc = repair_citations.main(["--input", str(src), "--output", str(out), "--report-json", str(report)])

            self.assertEqual(rc, 0)
            self.assertIn("[[span:span_a]]", out.read_text())
            self.assertEqual(json.loads(report.read_text())["changed_rows"], 1)


if __name__ == "__main__":
    unittest.main()
