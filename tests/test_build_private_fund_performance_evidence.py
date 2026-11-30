import json
import tempfile
import unittest
from pathlib import Path


class BuildPrivateFundPerformanceEvidenceTests(unittest.TestCase):
    def test_rows_pass_semantic_gate_and_include_dpi_rvpi_tvpi_spans(self):
        from scripts import build_private_fund_performance_evidence
        from scripts import semantic_gate_audit
        from scripts import source_registry

        rows = build_private_fund_performance_evidence.build_rows()
        registry = source_registry.build_registry({"records": []})
        report = semantic_gate_audit.audit_rows(rows, registry, default_mode="retrieval_training")

        self.assertEqual(report["severity"], "pass")
        self.assertGreaterEqual(len(rows), 2)
        assistant_text = "\n".join(message["content"] for row in rows for message in row["messages"] if message["role"] == "assistant")
        self.assertIn("[[span:private_fund_dpi_rvpi_tvpi_identity]]", assistant_text)
        self.assertIn("[[span:private_fund_irr_dpi_jcurve_interpretation]]", assistant_text)
        span_ids = [
            span["span_id"]
            for row in rows
            for span in row["evidence"]["supporting_spans"]
        ]
        self.assertEqual(len(span_ids), len(set(span_ids)))

    def test_cli_writes_rows_report_and_manifest_that_routes_fin12(self):
        from scripts import build_private_fund_performance_evidence
        from scripts import retrieval_manifest
        from scripts import retrieval_router

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows_path = root / "fund.jsonl"
            report_path = root / "fund_report.json"
            manifest_path = root / "manifest.json"
            recall_path = root / "recall.json"
            recall_html = root / "recall.html"

            rc = build_private_fund_performance_evidence.main(
                [
                    "--output",
                    str(rows_path),
                    "--report-json",
                    str(report_path),
                ]
            )
            self.assertEqual(rc, 0)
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
                "A fund reports 18% IRR but 1.4x DPI after 6 years. Reconcile these and discuss unrealized value and J-curve timing.",
                manifest,
                [],
                pillar="finance-reasoning",
                top_k=4,
            )

            self.assertTrue(contexts)
            joined = " ".join(context["snippet"] for context in contexts).lower()
            self.assertIn("dpi", joined)
            self.assertIn("rvpi", joined)
            self.assertIn("tvpi", joined)
            self.assertTrue(
                any(context["citation"] == "[[span:private_fund_dpi_rvpi_tvpi_identity]]" for context in contexts)
            )


if __name__ == "__main__":
    unittest.main()
