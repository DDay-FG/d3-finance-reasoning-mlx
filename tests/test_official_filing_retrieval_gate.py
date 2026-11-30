import json
import tempfile
import unittest
from pathlib import Path


def write_cache(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "features": [],
                "rows": [{"row_idx": idx, "row": row, "truncated_cells": []} for idx, row in enumerate(rows)],
                "num_rows_total": len(rows),
                "num_rows_per_page": len(rows),
                "partial": False,
            },
            indent=2,
        )
        + "\n"
    )


class OfficialFilingRetrievalGateTests(unittest.TestCase):
    def test_builds_official_filing_page_index_from_cached_corpus_rows(self):
        from scripts import official_filing_retrieval_gate

        with tempfile.TemporaryDirectory() as d:
            cache_root = Path(d)
            write_cache(
                cache_root / "vidore__vidore_v3_finance_en__corpus__test__sample.json",
                [
                    {
                        "corpus_id": 10,
                        "doc_id": "jpmorgan_chase_2024",
                        "page_number_in_doc": 107,
                        "markdown": "JPMorgan Chase stock repurchase program completed 18.841 billion of 30 billion.",
                    }
                ],
            )

            pages = official_filing_retrieval_gate.load_cached_corpus_pages(cache_root)
            index = official_filing_retrieval_gate.build_exact_index(pages)

            self.assertEqual(index["page_count"], 1)
            self.assertEqual(index["filing_doc_count"], 1)
            self.assertEqual(index["pages"][0]["corpus_id"], "10")
            self.assertIn("repurchase", index["postings"])

    def test_gate_evaluates_only_queries_with_cached_gold_pages_and_tracks_visual_qrels(self):
        from scripts import official_filing_retrieval_gate

        pages = [
            {
                "corpus_id": "10",
                "doc_id": "jpmorgan_chase_2024",
                "page_number_in_doc": 107,
                "markdown": "Stock repurchase program completed 18.841 billion against a 30 billion authorization.",
            },
            {
                "corpus_id": "20",
                "doc_id": "citigroup_2024",
                "page_number_in_doc": 103,
                "markdown": "Corporate Treasury manages Citigroup banking book interest rate risk.",
            },
        ]
        queries = {
            "0": {"query_id": 0, "query": "Did JPMorgan complete more than half of its stock repurchase program?"},
            "1": {"query_id": 1, "query": "Missing page question should be skipped."},
        }
        qrels = [
            {
                "query_id": 0,
                "corpus_id": 10,
                "score": 2,
                "content_type": ["Table", "Text"],
                "bounding_boxes": [{"x1": 1, "y1": 2, "x2": 3, "y2": 4}],
            },
            {"query_id": 1, "corpus_id": 999, "score": 1, "content_type": ["Text"], "bounding_boxes": []},
        ]
        index = official_filing_retrieval_gate.build_exact_index(pages)

        report = official_filing_retrieval_gate.evaluate_gate(
            pages,
            queries,
            qrels,
            index,
            recall10_threshold=1.0,
            min_eligible_queries=1,
            min_visual_qrels=1,
        )

        self.assertEqual(report["severity"], "pass")
        self.assertEqual(report["metrics"]["eligible_query_count"], 1)
        self.assertEqual(report["metrics"]["skipped_missing_cached_gold"], 1)
        self.assertEqual(report["metrics"]["recall_at_1"], 1.0)
        self.assertEqual(report["metrics"]["visual_qrel_count"], 1)
        self.assertEqual(report["metrics"]["content_type_counts"]["Table"], 1)

    def test_cli_writes_index_json_report_and_html(self):
        from scripts import official_filing_retrieval_gate

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cache_root = root / "cache"
            write_cache(
                cache_root / "vidore__vidore_v3_finance_en__corpus__test__sample.json",
                [
                    {
                        "corpus_id": 10,
                        "doc_id": "jpmorgan_chase_2024",
                        "page_number_in_doc": 107,
                        "markdown": "Stock repurchase program completed 18.841 billion against a 30 billion authorization.",
                    }
                ],
            )
            write_cache(
                cache_root / "vidore__vidore_v3_finance_en__queries__test__sample.json",
                [{"query_id": 0, "query": "Did JPMorgan complete more than half of its stock repurchase program?"}],
            )
            write_cache(
                cache_root / "vidore__vidore_v3_finance_en__qrels__test__sample.json",
                [
                    {
                        "query_id": 0,
                        "corpus_id": 10,
                        "score": 2,
                        "content_type": ["Table", "Text"],
                        "bounding_boxes": [{"x1": 1, "y1": 2, "x2": 3, "y2": 4}],
                    }
                ],
            )
            index_json = root / "index.json"
            report_json = root / "report.json"
            report_html = root / "report.html"

            rc = official_filing_retrieval_gate.main(
                [
                    "--cache-root",
                    str(cache_root),
                    "--index-json",
                    str(index_json),
                    "--report-json",
                    str(report_json),
                    "--report-html",
                    str(report_html),
                    "--min-eligible-queries",
                    "1",
                    "--min-visual-qrels",
                    "1",
                ]
            )

            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(index_json.read_text())["page_count"], 1)
            self.assertEqual(json.loads(report_json.read_text())["severity"], "pass")
            html = report_html.read_text()
            self.assertIn("Official Filing Retrieval Gate", html)
            self.assertIn("report-data", html)


if __name__ == "__main__":
    unittest.main()
