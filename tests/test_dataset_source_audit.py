import unittest

from scripts import audit_dataset_sources as audit
from scripts import build_vidore_repair_preview as vidore_preview
from scripts import deep_audit_dataset_candidates as deep
from scripts import hf_repo_manifest_audit as repo_audit


class DatasetSourceAuditTests(unittest.TestCase):
    def test_extracts_huggingface_dataset_links_from_bookmarks(self):
        html = """
        <DL><p>
          <DT><A HREF="https://huggingface.co/datasets/org/name?clone=true">org/name</A>
          <DT><A HREF="https://example.com/not-a-dataset">skip</A>
        </DL><p>
        """

        links = audit.extract_dataset_links(html)

        self.assertEqual(len(links), 1)
        self.assertEqual(links[0]["repo_id"], "org/name")
        self.assertEqual(links[0]["url"], "https://huggingface.co/datasets/org/name")

    def test_scores_finance_sft_above_generic_code(self):
        finance = audit.score_candidate(
            {
                "repo_id": "FinWorkBench/Finch",
                "description": "financial analysis question answering benchmark",
                "tags": ["finance", "question-answering"],
                "license": "apache-2.0",
                "sample_fields": ["question", "answer", "context"],
                "row_estimate": 10000,
                "is_gated": False,
            }
        )
        code = audit.score_candidate(
            {
                "repo_id": "Convence/Rust-Coder",
                "description": "Rust programming instructions",
                "tags": ["code"],
                "license": "apache-2.0",
                "sample_fields": ["instruction", "output"],
                "row_estimate": 10000,
                "is_gated": False,
            }
        )

        self.assertGreater(finance["impact"], code["impact"])
        self.assertEqual(code["recommendation"], "reject")

    def test_gated_or_missing_license_caps_feasibility(self):
        scored = audit.score_candidate(
            {
                "repo_id": "example/gated",
                "description": "finance QA",
                "tags": ["finance"],
                "license": None,
                "sample_fields": ["question", "answer"],
                "row_estimate": 1000,
                "is_gated": True,
            }
        )

        self.assertLessEqual(scored["feasibility"], 2)
        self.assertIn("license", " ".join(scored["risks"]).lower())

    def test_deep_sample_metrics_detects_qa_and_visual_fields(self):
        rows = [
            {
                "row": {
                    "question": "What chart best shows revenue by segment?",
                    "answer": "A stacked bar chart.",
                    "markdown": "| Segment | Revenue |\n| A | 10 |",
                    "image": {"src": "image.png"},
                }
            }
        ]

        metrics = deep.analyze_rows(rows)

        self.assertEqual(metrics["rows"], 1)
        self.assertEqual(metrics["question_like_rows"], 1)
        self.assertEqual(metrics["answer_like_rows"], 1)
        self.assertEqual(metrics["markdown_rows"], 1)
        self.assertEqual(metrics["visual_field_rows"], 1)

    def test_deep_decision_prefers_direct_qa_repair_over_raw_timeseries(self):
        qa = deep.decide_candidate(
            "AgenticFinLab/PortBench-QA",
            [
                {
                    "config": "default",
                    "split": "train",
                    "metrics": {"rows": 10, "question_like_rows": 10, "answer_like_rows": 10, "markdown_rows": 0, "numeric_field_rows": 2},
                }
            ],
        )
        raw = deep.decide_candidate(
            "tradecatlabs/binance-futures-ohlcv-2018-2026",
            [
                {
                    "config": "default",
                    "split": "train",
                    "metrics": {"rows": 10, "question_like_rows": 0, "answer_like_rows": 0, "markdown_rows": 0, "numeric_field_rows": 10},
                }
            ],
        )

        self.assertEqual(qa["decision"], "eval_and_adjacent_repair_seed")
        self.assertEqual(raw["decision"], "derive_checked_tasks_only")

    def test_vidore_preview_row_preserves_question_evidence_and_answer(self):
        query = {
            "query_id": 7,
            "query": "Did revenue increase?",
            "answer": "Yes, revenue increased to $10 million.",
            "raw_answers": ["Yes, revenue increased to $10 million."],
        }
        corpus = {
            "corpus_id": 42,
            "doc_id": "issuer_2024",
            "markdown": "Revenue table\n| Year | Revenue |\n| 2023 | $8m |\n| 2024 | $10m |",
            "page_number_in_doc": 3,
        }

        row = vidore_preview.build_repair_row(query, corpus, max_context_chars=500)

        self.assertEqual(row["source"], "vidore_v3_finance_en_preview")
        self.assertIn("Did revenue increase?", row["messages"][1]["content"])
        self.assertIn("Revenue table", row["messages"][1]["content"])
        self.assertIn("Yes, revenue increased", row["messages"][2]["content"])
        self.assertIn("</think>", row["messages"][2]["content"])

    def test_repo_manifest_classifies_lfs_pointers_and_regular_files(self):
        files = [
            {"path": "data/train.parquet", "size_bytes": 132, "is_lfs_pointer": True, "lfs_size_bytes": 1000},
            {"path": "README.md", "size_bytes": 20, "is_lfs_pointer": False, "lfs_size_bytes": None},
            {"path": "test.jsonl", "size_bytes": 500, "is_lfs_pointer": False, "lfs_size_bytes": None},
        ]

        summary = repo_audit.summarize_files(files)

        self.assertEqual(summary["file_count"], 3)
        self.assertEqual(summary["lfs_file_count"], 1)
        self.assertEqual(summary["lfs_total_bytes"], 1000)
        self.assertEqual(summary["extensions"][".parquet"], 1)
        self.assertEqual(summary["extensions"][".jsonl"], 1)


if __name__ == "__main__":
    unittest.main()
