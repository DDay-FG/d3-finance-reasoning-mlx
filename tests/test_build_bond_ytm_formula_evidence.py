import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


class BuildBondYtmFormulaEvidenceTests(unittest.TestCase):
    def test_rows_pass_semantic_gate_and_include_discount_bond_ytm_spans(self):
        self.assertIsNotNone(
            importlib.util.find_spec("scripts.build_bond_ytm_formula_evidence"),
            "scripts.build_bond_ytm_formula_evidence should exist",
        )
        from scripts import build_bond_ytm_formula_evidence
        from scripts import semantic_gate_audit
        from scripts import source_registry

        rows = build_bond_ytm_formula_evidence.build_rows()
        registry = source_registry.build_registry({"records": []})
        report = semantic_gate_audit.audit_rows(rows, registry, default_mode="retrieval_training")

        self.assertEqual(report["severity"], "pass")
        self.assertGreaterEqual(len(rows), 3)
        assistant_text = "\n".join(message["content"] for row in rows for message in row["messages"] if message["role"] == "assistant")
        self.assertIn("[[span:bond_discount_price_ytm_above_coupon]]", assistant_text)
        self.assertIn("[[span:bond_ytm_approximation_formula]]", assistant_text)
        self.assertIn("[[span:bond_96_price_6pct_4yr_ytm_estimate]]", assistant_text)
        self.assertIn("7.1%", assistant_text)
        span_ids = [
            span["span_id"]
            for row in rows
            for span in row["evidence"]["supporting_spans"]
        ]
        self.assertEqual(len(span_ids), len(set(span_ids)))

    def test_cli_writes_rows_report_and_manifest_that_routes_fin02(self):
        from scripts import build_bond_ytm_formula_evidence
        from scripts import retrieval_manifest
        from scripts import retrieval_router

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows_path = root / "bond.jsonl"
            report_path = root / "bond_report.json"
            manifest_path = root / "manifest.json"
            recall_path = root / "recall.json"
            recall_html = root / "recall.html"

            rc = build_bond_ytm_formula_evidence.main(
                [
                    "--output",
                    str(rows_path),
                    "--report-json",
                    str(report_path),
                ]
            )
            self.assertEqual(rc, 0)
            rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
            self.assertGreaterEqual(len(rows), 3)
            self.assertEqual(json.loads(report_path.read_text())["severity"], "pass")

            manifest_rc = retrieval_manifest.main(
                [
                    "--input",
                    str(rows_path),
                    "--manifest-json",
                    str(manifest_path),
                    "--report-json",
                    str(recall_path),
                    "--report-html",
                    str(recall_html),
                    "--recall10-threshold",
                    "1.0",
                ]
            )
            self.assertEqual(manifest_rc, 0)
            manifest = json.loads(manifest_path.read_text())
            contexts = retrieval_router.route_query(
                "A bond has 6% annual coupon, 4-year maturity, priced at 96. Explain why its yield-to-maturity exceeds 6% and estimate YTM without a calculator.",
                manifest,
                [],
                pillar="finance-reasoning",
                top_k=4,
            )

            self.assertTrue(contexts)
            joined = " ".join(context["snippet"] for context in contexts).lower()
            self.assertIn("discount", joined)
            self.assertIn("ytm", joined)
            self.assertTrue(
                any(context["citation"] == "[[span:bond_96_price_6pct_4yr_ytm_estimate]]" for context in contexts)
            )


if __name__ == "__main__":
    unittest.main()
