import json
import tempfile
import unittest
from pathlib import Path


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")


class RetrievalBm25GateTests(unittest.TestCase):
    def test_builds_bm25_index_with_document_statistics(self):
        from scripts import retrieval_bm25_gate

        manifest = {
            "documents": [
                {"doc_id": "doc_a", "text": "Corporate Treasury manages Banking Book interest rate risk."},
                {"doc_id": "doc_b", "text": "Treasury yield curve has 2 year and 10 year par yields."},
            ]
        }

        index = retrieval_bm25_gate.build_bm25_index(manifest)

        self.assertEqual(index["doc_count"], 2)
        self.assertGreater(index["avg_doc_len"], 0)
        self.assertEqual(index["doc_lengths"]["doc_a"], 8)
        self.assertIn("treasury", index["postings"])
        self.assertIn("doc_b", index["postings"]["yield"])

    def test_bm25_gate_ranks_gold_documents_and_reports_mrr(self):
        from scripts import retrieval_bm25_gate

        manifest = {
            "documents": [
                {"doc_id": "citi_ir", "text": "Corporate Treasury manages Banking Book interest rate risk."},
                {"doc_id": "treasury_2s10s", "text": "2 Yr Treasury par yield 3.47 and 10 Yr par yield 4.19."},
            ],
            "queries": [
                {"query_id": "q1", "query_text": "Who manages Banking Book interest rate risk?", "gold_doc_ids": ["citi_ir"]},
                {"query_id": "q2", "query_text": "10 year minus 2 year Treasury par yield", "gold_doc_ids": ["treasury_2s10s"]},
            ],
        }
        index = retrieval_bm25_gate.build_bm25_index(manifest)

        report = retrieval_bm25_gate.evaluate_bm25(manifest, index, recall10_threshold=1.0)

        self.assertEqual(report["severity"], "pass")
        self.assertEqual(report["metrics"]["recall_at_1"], 1.0)
        self.assertEqual(report["metrics"]["recall_at_10"], 1.0)
        self.assertEqual(report["metrics"]["mrr"], 1.0)

    def test_citation_gate_warns_on_low_gold_citation_coverage_but_tracks_precision(self):
        from scripts import retrieval_bm25_gate

        manifest = {
            "queries": [
                {"query_id": "row_with_cite", "row_id": "row_with_cite", "gold_doc_ids": ["span_a"]},
                {"query_id": "row_without_cite", "row_id": "row_without_cite", "gold_doc_ids": ["span_b"]},
            ]
        }
        rows = [
            {
                "id": "row_with_cite",
                "messages": [{"role": "assistant", "content": "Answer. [[span:span_a]]"}],
            },
            {
                "id": "row_without_cite",
                "messages": [{"role": "assistant", "content": "Answer without a citation."}],
            },
        ]

        report = retrieval_bm25_gate.evaluate_citation_precision(manifest, rows, precision_threshold=1.0, coverage_threshold=0.9)

        self.assertEqual(report["severity"], "warn")
        self.assertEqual(report["metrics"]["citation_precision"], 1.0)
        self.assertEqual(report["metrics"]["gold_citation_coverage"], 0.5)
        self.assertEqual(report["metrics"]["invalid_citation_count"], 0)

    def test_cli_writes_index_report_and_html(self):
        from scripts import retrieval_bm25_gate

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest_path = root / "manifest.json"
            source_rows = root / "rows.jsonl"
            index_path = root / "index.json"
            report_path = root / "report.json"
            html_path = root / "report.html"
            write_json(
                manifest_path,
                {
                    "documents": [{"doc_id": "span_a", "text": "Corporate Treasury manages Banking Book risk."}],
                    "queries": [{"query_id": "row1", "row_id": "row1", "query_text": "Who manages Banking Book risk?", "gold_doc_ids": ["span_a"]}],
                },
            )
            write_jsonl(source_rows, [{"id": "row1", "messages": [{"role": "assistant", "content": "Answer. [[span:span_a]]"}]}])

            rc = retrieval_bm25_gate.main(
                [
                    "--manifest",
                    str(manifest_path),
                    "--source-rows",
                    str(source_rows),
                    "--index-json",
                    str(index_path),
                    "--report-json",
                    str(report_path),
                    "--report-html",
                    str(html_path),
                ]
            )

            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(index_path.read_text())["doc_count"], 1)
            self.assertEqual(json.loads(report_path.read_text())["severity"], "pass")
            html = html_path.read_text()
            self.assertIn("BM25 Citation Gate", html)
            self.assertIn("report-data", html)

    def test_cli_accepts_multiple_source_row_files_for_citation_gate(self):
        from scripts import retrieval_bm25_gate

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest_path = root / "manifest.json"
            first_rows = root / "first.jsonl"
            second_rows = root / "second.jsonl"
            index_path = root / "index.json"
            report_path = root / "report.json"
            html_path = root / "report.html"
            write_json(
                manifest_path,
                {
                    "documents": [
                        {"doc_id": "cap_span", "text": "A cap protects floating-rate debt above the cap strike."},
                        {"doc_id": "swaption_span", "text": "A payer swaption gives the right to enter a pay-fixed swap later."},
                    ],
                    "queries": [
                        {"query_id": "cap", "row_id": "cap", "query_text": "cap floating-rate debt", "gold_doc_ids": ["cap_span"]},
                        {"query_id": "swaption", "row_id": "swaption", "query_text": "payer swaption pay fixed later", "gold_doc_ids": ["swaption_span"]},
                    ],
                },
            )
            write_jsonl(first_rows, [{"id": "cap", "messages": [{"role": "assistant", "content": "Use the cap. [[span:cap_span]]"}]}])
            write_jsonl(second_rows, [{"id": "swaption", "messages": [{"role": "assistant", "content": "Use the payer swaption. [[span:swaption_span]]"}]}])

            rc = retrieval_bm25_gate.main(
                [
                    "--manifest",
                    str(manifest_path),
                    "--source-rows",
                    str(first_rows),
                    "--source-rows",
                    str(second_rows),
                    "--index-json",
                    str(index_path),
                    "--report-json",
                    str(report_path),
                    "--report-html",
                    str(html_path),
                    "--recall10-threshold",
                    "1.0",
                    "--citation-precision-threshold",
                    "1.0",
                    "--citation-coverage-threshold",
                    "1.0",
                ]
            )

            self.assertEqual(rc, 0)
            report = json.loads(report_path.read_text())
            self.assertEqual(report["severity"], "pass")
            self.assertEqual(report["citation_precision"]["metrics"]["gold_citation_coverage"], 1.0)


if __name__ == "__main__":
    unittest.main()
