import json
import tempfile
import unittest
from pathlib import Path


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")


class RetrievalManifestTests(unittest.TestCase):
    def test_builds_manifest_from_evidence_rows_and_excludes_non_evidence_repairs(self):
        from scripts import retrieval_manifest

        rows = [
            {
                "id": "citi_ir_risk",
                "source_id": "vidore/vidore_v3_finance_en",
                "pillar": "finance_document_dataviz",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Question: Who manages Citi's Banking Book interest rate risk day to day?\n\n"
                            "Evidence span citi_ir_span:\n"
                            "Corporate Treasury is responsible for the day-to-day management of Citi's Banking "
                            "Book interest rate risk and reviews it with ALCO. Changes in rates affect net income, "
                            "AOCI and CET1."
                        ),
                    }
                ],
                "metadata": {"as_of_date": "2024-12-31", "source_hash": "sha256:citi"},
            },
            {
                "id": "treasury_2s10s",
                "source_id": "official/treasury_yield_curve",
                "pillar": "finance_reasoning",
                "messages": [{"role": "user", "content": "Question: Compute the 2s10s spread."}],
                "metadata": {"as_of_date": "2026-01-02", "source_hash": "sha256:rates"},
                "evidence": {
                    "supporting_spans": [
                        {
                            "span_id": "treasury_span",
                            "text": "2 Yr Treasury par yield: 3.47%\n10 Yr Treasury par yield: 4.19%",
                            "required": True,
                        }
                    ]
                },
            },
            {
                "id": "hardrepair_no_evidence",
                "source_id": "distill_tutor/internal_hard_prompt_repairs",
                "messages": [{"role": "user", "content": "Compare a cap and payer swaption."}],
            },
        ]

        manifest = retrieval_manifest.build_manifest(rows, source_path=Path("repairs.jsonl"))

        self.assertEqual(manifest["document_count"], 2)
        self.assertEqual(manifest["query_count"], 2)
        self.assertEqual(manifest["skipped_rows"], [{"row_id": "hardrepair_no_evidence", "reason": "no evidence span"}])
        self.assertEqual({doc["doc_id"] for doc in manifest["documents"]}, {"citi_ir_span", "treasury_span"})
        query = next(q for q in manifest["queries"] if q["row_id"] == "citi_ir_risk")
        self.assertEqual(query["gold_doc_ids"], ["citi_ir_span"])
        self.assertIn("Banking Book", query["query_text"])

    def test_recall_gate_passes_when_gold_documents_are_retrieved(self):
        from scripts import retrieval_manifest

        manifest = {
            "documents": [
                {
                    "doc_id": "citi_ir_span",
                    "text": "Corporate Treasury manages Banking Book interest rate risk and ALCO reviews it.",
                    "source_id": "vidore/vidore_v3_finance_en",
                },
                {
                    "doc_id": "treasury_span",
                    "text": "2 Yr Treasury par yield 3.47 and 10 Yr Treasury par yield 4.19.",
                    "source_id": "official/treasury_yield_curve",
                },
            ],
            "queries": [
                {
                    "query_id": "q1",
                    "query_text": "Who manages Citi Banking Book interest rate risk?",
                    "gold_doc_ids": ["citi_ir_span"],
                },
                {
                    "query_id": "q2",
                    "query_text": "Compute 10 year minus 2 year Treasury spread from par yields.",
                    "gold_doc_ids": ["treasury_span"],
                },
            ],
        }

        report = retrieval_manifest.evaluate_recall(manifest, recall10_threshold=1.0)

        self.assertEqual(report["severity"], "pass")
        self.assertEqual(report["query_count"], 2)
        self.assertEqual(report["metrics"]["recall_at_1"], 1.0)
        self.assertEqual(report["metrics"]["recall_at_10"], 1.0)
        self.assertEqual([result["gold_best_rank"] for result in report["results"]], [1, 1])

    def test_cli_writes_manifest_json_report_and_html(self):
        from scripts import retrieval_manifest

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            input_path = root / "repairs.jsonl"
            manifest_path = root / "manifest.json"
            report_path = root / "report.json"
            html_path = root / "report.html"
            write_jsonl(
                input_path,
                [
                    {
                        "id": "row1",
                        "source_id": "macrolens/MacroLens",
                        "messages": [
                            {
                                "role": "user",
                                "content": (
                                    "Question: Compute debt to equity.\n\n"
                                    "Evidence span debt_equity_span:\n"
                                    "stmt_total_debt: 100\nstmt_total_equity: 400"
                                ),
                            }
                        ],
                    }
                ],
            )

            rc = retrieval_manifest.main(
                [
                    "--input",
                    str(input_path),
                    "--manifest-json",
                    str(manifest_path),
                    "--report-json",
                    str(report_path),
                    "--report-html",
                    str(html_path),
                ]
            )

            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(manifest_path.read_text())["document_count"], 1)
            self.assertEqual(json.loads(report_path.read_text())["severity"], "pass")
            html = html_path.read_text()
            self.assertIn("Retrieval Recall Gate", html)
            self.assertIn("report-data", html)

    def test_cli_accepts_multiple_input_files_for_combined_manifest(self):
        from scripts import retrieval_manifest

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            first = root / "first.jsonl"
            second = root / "second.jsonl"
            manifest_path = root / "manifest.json"
            report_path = root / "report.json"
            html_path = root / "report.html"
            write_jsonl(
                first,
                [
                    {
                        "id": "cap",
                        "source_id": "public/cftc_occ_rates_derivatives_reference",
                        "messages": [
                            {
                                "role": "user",
                                "content": (
                                    "Question: What does a cap protect?\n\n"
                                    "Evidence span cap_span:\n"
                                    "An interest-rate cap protects floating-rate debt when rates rise above the cap strike."
                                ),
                            }
                        ],
                    }
                ],
            )
            write_jsonl(
                second,
                [
                    {
                        "id": "swaption",
                        "source_id": "public/cftc_occ_rates_derivatives_reference",
                        "messages": [
                            {
                                "role": "user",
                                "content": (
                                    "Question: What does a payer swaption protect?\n\n"
                                    "Evidence span swaption_span:\n"
                                    "A payer swaption gives the right to enter a pay-fixed swap later."
                                ),
                            }
                        ],
                    }
                ],
            )

            rc = retrieval_manifest.main(
                [
                    "--input",
                    str(first),
                    "--input",
                    str(second),
                    "--manifest-json",
                    str(manifest_path),
                    "--report-json",
                    str(report_path),
                    "--report-html",
                    str(html_path),
                    "--recall10-threshold",
                    "1.0",
                ]
            )

            self.assertEqual(rc, 0)
            manifest = json.loads(manifest_path.read_text())
            self.assertEqual(manifest["row_count"], 2)
            self.assertEqual(manifest["document_count"], 2)
            self.assertIn(str(first), manifest["source_path"])
            self.assertIn(str(second), manifest["source_path"])


if __name__ == "__main__":
    unittest.main()
