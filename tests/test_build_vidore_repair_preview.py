import json
import tempfile
import unittest
from pathlib import Path

from scripts import build_vidore_repair_preview as builder
from scripts import semantic_gate_audit


def cache_payload(rows: list[dict]) -> dict:
    return {"features": [], "rows": [{"row_idx": i, "row": row, "truncated_cells": []} for i, row in enumerate(rows)]}


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")


def registry() -> dict:
    return {
        "sources": [
            {
                "source_id": "vidore/vidore_v3_finance_en",
                "hard_status": "train",
                "allowed_modes": {"derived_task": True, "direct_sft": False},
                "required_gates": [
                    "semantic_quality",
                    "distribution_balance",
                    "benchmark_leakage",
                    "point_in_time",
                    "evidence_retention_1152",
                    "citation_span",
                    "synthetic_provenance",
                ],
            }
        ]
    }


class BuildVidoreRepairPreviewTests(unittest.TestCase):
    def test_builds_governed_row_that_passes_semantic_gate(self):
        query = {
            "query_id": 0,
            "query": "Did JPMorganChase execute more than half of its planned $30 billion stock repurchase program by year-end?",
            "answer": "Yes, with $18.841 billion in repurchases completed.",
            "query_generator": "sdg",
            "query_generation_pipeline": "gretel",
        }
        qrel = {"query_id": 0, "corpus_id": 10, "score": 2}
        corpus = {
            "corpus_id": 10,
            "doc_id": "jpmorgan_chase_2024",
            "page_number_in_doc": 107,
            "markdown": (
                "On June 28, 2024, the Firm announced that its Board of Directors had authorized a new "
                "$30 billion common share repurchase program, effective July 1, 2024.\n"
                "| Aggregate purchase price of common stock repurchases | 18,841 | $ 9,898 | $ 3,122 |"
            ),
        }

        rows = builder.build_preview_rows([query], [qrel], [corpus], limit=1)
        self.assertEqual(len(rows), 1)
        row = rows[0]

        self.assertEqual(row["source_id"], "vidore/vidore_v3_finance_en")
        self.assertIn("[[span:vidore_jpmorgan_chase_2024_p107_repurchases]]", row["messages"][2]["content"])
        self.assertTrue(row["validation"]["deterministic_checks"][0]["passed"])

        report = semantic_gate_audit.audit_rows(rows, registry(), default_mode="derived_task")
        self.assertEqual(report["severity"], "pass")

    def test_repurchase_evidence_selection_preserves_answer_table_after_long_prefix(self):
        query = {
            "query_id": 0,
            "query": "Did JPMorganChase execute more than half of its planned $30 billion stock repurchase program by year-end?",
            "answer": "Yes, with $18.841 billion in repurchases completed.",
            "query_generator": "sdg",
            "query_generation_pipeline": "gretel",
        }
        corpus = {
            "corpus_id": 10,
            "doc_id": "jpmorgan_chase_2024",
            "page_number_in_doc": 107,
            "markdown": (
                ("Generic capital-management disclosure. " * 180)
                + "On June 28, 2024, the Firm announced a new $30 billion common share repurchase program.\n"
                + "| Aggregate purchase price of common stock repurchases | 18,841 | $ 9,898 | $ 3,122 |"
            ),
        }

        row = builder.build_repair_row(query, corpus, max_context_chars=700)

        self.assertIn("18,841", row["messages"][1]["content"])
        self.assertTrue(row["validation"]["deterministic_checks"][0]["passed"])

    def test_builds_distinct_citigroup_derived_tasks_from_evidence(self):
        queries = [
            {
                "query_id": 2,
                "query": "How does Citigroup manage its interest rate and foreign exchange risks in its banking book and what are the potential impacts on its financial metrics?",
                "answer": "unused",
                "query_generator": "sdg",
                "query_generation_pipeline": "gretel",
            },
            {
                "query_id": 3,
                "query": "citigroup 2024 performance comparison banking wealth",
                "answer": "unused",
                "query_generator": "sdg",
                "query_generation_pipeline": "gretel",
            },
        ]
        qrels = [
            {"query_id": 2, "corpus_id": 1057, "score": 2},
            {"query_id": 3, "corpus_id": 1119, "score": 2},
        ]
        corpus = [
            {
                "corpus_id": 1057,
                "doc_id": "citigroup_2024",
                "page_number_in_doc": 103,
                "markdown": (
                    "Corporate Treasury is responsible for the day-to-day management of Citi's Banking Book "
                    "interest rate risk and periodically reviews it with the ALCO. Changes in interest rates "
                    "impact Citi's net income, AOCI and CET1. These changes primarily affect Citi's Banking "
                    "Book through net interest income."
                ),
            },
            {
                "corpus_id": 1119,
                "doc_id": "citigroup_2024",
                "page_number_in_doc": 66,
                "markdown": (
                    "| SEGMENT REVENUES AND INCOME (LOSS) | 2024 | 2023 | % Change 2024 vs. 2023 |\n"
                    "| Banking | 6,201 | 4,715 | 32 |\n"
                    "| Wealth | 7,512 | 7,021 | 7 |"
                ),
            },
        ]

        rows = builder.build_preview_rows(queries, qrels, corpus, limit=5)

        self.assertEqual([row["id"] for row in rows], ["vidore_preview_2_1057", "vidore_preview_3_1119"])
        self.assertTrue(all(row["validation"]["deterministic_checks"][0]["passed"] for row in rows))
        self.assertIn("Corporate Treasury", rows[0]["messages"][2]["content"])
        self.assertIn("31.5%", rows[1]["messages"][2]["content"])
        report = semantic_gate_audit.audit_rows(rows, registry(), default_mode="derived_task")
        self.assertEqual(report["severity"], "pass")

    def test_builds_multiple_citigroup_table_tasks_from_same_query_pages(self):
        query = {
            "query_id": 3,
            "query": "citigroup 2024 performance comparison banking wealth",
            "answer": "unused",
            "query_generator": "sdg",
            "query_generation_pipeline": "gretel",
        }
        qrels = [
            {"query_id": 3, "corpus_id": 1062, "score": 2},
            {"query_id": 3, "corpus_id": 1097, "score": 2},
            {"query_id": 3, "corpus_id": 1119, "score": 2},
            {"query_id": 3, "corpus_id": 1136, "score": 2},
            {"query_id": 3, "corpus_id": 1192, "score": 2},
        ]
        corpus = [
            {
                "corpus_id": 1062,
                "doc_id": "citigroup_2024",
                "page_number_in_doc": 108,
                "markdown": (
                    "| Non-Markets Net Interest Income | 2024 | 2023 | 2022 | "
                    "| Net interest income- taxable equivalent basis per above | 54,189 | 55,001 | 48,833 | "
                    "| Markets net interest income-taxable equivalent basis | 7,099 | 7,334 | 5,933 | "
                    "| Non-Markets net interest income-taxable equivalent basis | $ | 47,090 $ | 47,667 $ | 42,900 |"
                ),
            },
            {
                "corpus_id": 1097,
                "doc_id": "citigroup_2024",
                "page_number_in_doc": 14,
                "markdown": (
                    "SUMMARY OF SELECTED FINANCIAL DATA "
                    "| Revenues, net of interest expense | $ 81,139 | 78,462 $ | 75,338 | "
                    "| Citigroup's net income | $ 12,682 | 9,228 $ | 14,845 |"
                ),
            },
            {
                "corpus_id": 1119,
                "doc_id": "citigroup_2024",
                "page_number_in_doc": 16,
                "markdown": (
                    "| SEGMENT REVENUES AND INCOME (LOSS) | 2024 | 2023 | 2022 | "
                    "| Banking | 6,201 | 4,715 | 5,527 | "
                    "| Wealth | 7,512 | 7,021 | 7,355 |"
                ),
            },
            {
                "corpus_id": 1136,
                "doc_id": "citigroup_2024",
                "page_number_in_doc": 175,
                "markdown": (
                    "The following table presents Commissions and fees revenue: "
                    "| Investment banking | $ 3,576 $ | 2,676 | 3,084 | "
                    "| Total | $ 10,653 $ | 8,905 | 9,175 |"
                ),
            },
            {
                "corpus_id": 1192,
                "doc_id": "citigroup_2024",
                "page_number_in_doc": 225,
                "markdown": (
                    "Consumer Loans and Ratios Outside of North America "
                    "In millions of dollars at December 31, 2024 "
                    "| Total | $ 71,378 | $ 17,553 | $ 53,825 | 0.61 % | 0.58 % | 1.39 % | "
                    "In millions of dollars at December 31, 2023 "
                    "| Total | 5 76,039 | i$ 17,007 | 5 59,032 | 0.62 % | 0.57 % | 1.58 % |"
                ),
            },
        ]

        rows = builder.build_preview_rows([query], qrels, corpus, limit=10)

        self.assertEqual(
            [row["id"] for row in rows],
            [
                "vidore_preview_3_1062",
                "vidore_preview_3_1097",
                "vidore_preview_3_1119",
                "vidore_preview_3_1136",
                "vidore_preview_3_1192",
            ],
        )
        self.assertEqual(
            [row["curriculum"]["distribution_bucket"] for row in rows],
            [
                "citi_nonmarkets_nii_change",
                "citi_selected_financial_growth",
                "bank_segment_revenue_growth",
                "citi_commissions_fee_growth",
                "citi_outside_na_consumer_loans",
            ],
        )
        assistant_text = "\n".join(row["messages"][2]["content"] for row in rows)
        self.assertIn("1.2%", assistant_text)
        self.assertIn("3.4%", assistant_text)
        self.assertIn("31.5%", assistant_text)
        self.assertIn("19.6%", assistant_text)
        self.assertIn("6.1%", assistant_text)
        self.assertTrue(all(row["validation"]["deterministic_checks"][0]["passed"] for row in rows))
        report = semantic_gate_audit.audit_rows(rows, registry(), default_mode="derived_task")
        self.assertEqual(report["severity"], "pass")

    def test_cli_writes_preview_jsonl_and_report(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            queries = root / "queries.json"
            qrels = root / "qrels.json"
            corpus = root / "corpus.json"
            out = root / "preview.jsonl"
            report = root / "preview_report.json"
            write_json(
                queries,
                cache_payload(
                    [
                        {
                            "query_id": 0,
                            "query": "Did JPMorganChase execute more than half of its planned $30 billion stock repurchase program by year-end?",
                            "answer": "Yes.",
                            "query_generator": "sdg",
                            "query_generation_pipeline": "gretel",
                        }
                    ]
                ),
            )
            write_json(queries, json.loads(queries.read_text()))
            write_json(qrels, cache_payload([{"query_id": 0, "corpus_id": 10, "score": 2}]))
            write_json(
                corpus,
                cache_payload(
                    [
                        {
                            "corpus_id": 10,
                            "doc_id": "jpmorgan_chase_2024",
                            "page_number_in_doc": 107,
                            "markdown": (
                                "On June 28, 2024, the Firm announced that its Board of Directors had authorized "
                                "a new $30 billion common share repurchase program.\n"
                                "| Aggregate purchase price of common stock repurchases | 18,841 |"
                            ),
                        }
                    ]
                ),
            )

            rc = builder.main(
                [
                    "--queries",
                    str(queries),
                    "--qrels",
                    str(qrels),
                    "--corpus",
                    str(corpus),
                    "--output",
                    str(out),
                    "--report-json",
                    str(report),
                ]
            )

            self.assertEqual(rc, 0)
            self.assertEqual(len(out.read_text().splitlines()), 1)
            self.assertEqual(json.loads(report.read_text())["rows"], 1)

    def test_cli_accepts_multiple_corpus_caches(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            queries = root / "queries.json"
            qrels = root / "qrels.json"
            corpus_a = root / "corpus_a.json"
            corpus_b = root / "corpus_b.json"
            out = root / "preview.jsonl"
            report = root / "preview_report.json"
            write_json(
                queries,
                cache_payload(
                    [
                        {
                            "query_id": 0,
                            "query": "Did JPMorganChase execute more than half of its planned $30 billion stock repurchase program by year-end?",
                            "answer": "Yes.",
                            "query_generator": "sdg",
                            "query_generation_pipeline": "gretel",
                        },
                        {
                            "query_id": 2,
                            "query": "How does Citigroup manage its interest rate risks in its banking book and what are the potential impacts on its financial metrics?",
                            "answer": "unused",
                            "query_generator": "sdg",
                            "query_generation_pipeline": "gretel",
                        }
                    ]
                ),
            )
            write_json(
                qrels,
                cache_payload(
                    [
                        {"query_id": 0, "corpus_id": 10, "score": 2},
                        {"query_id": 2, "corpus_id": 1057, "score": 2},
                    ]
                ),
            )
            write_json(
                corpus_a,
                cache_payload(
                    [
                        {
                            "corpus_id": 10,
                            "doc_id": "jpmorgan_chase_2024",
                            "page_number_in_doc": 107,
                            "markdown": (
                                "On June 28, 2024, the Firm announced a new $30 billion common share repurchase program.\n"
                                "| Aggregate purchase price of common stock repurchases | 18,841 |"
                            ),
                        }
                    ]
                ),
            )
            write_json(
                corpus_b,
                cache_payload(
                    [
                        {
                            "corpus_id": 1057,
                            "doc_id": "citigroup_2024",
                            "page_number_in_doc": 103,
                            "markdown": (
                                "Corporate Treasury is responsible for the day-to-day management of Citi's Banking Book "
                                "interest rate risk and periodically reviews it with the ALCO. Changes in interest rates "
                                "impact Citi's net income, AOCI and CET1. These changes primarily affect Citi's Banking "
                                "Book through net interest income."
                            ),
                        }
                    ]
                ),
            )

            rc = builder.main(
                [
                    "--queries",
                    str(queries),
                    "--qrels",
                    str(qrels),
                    "--corpus",
                    str(corpus_a),
                    "--corpus",
                    str(corpus_b),
                    "--limit",
                    "2",
                    "--output",
                    str(out),
                    "--report-json",
                    str(report),
                ]
            )

            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(report.read_text())["rows"], 2)


if __name__ == "__main__":
    unittest.main()
