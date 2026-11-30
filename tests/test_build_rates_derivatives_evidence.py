import json
import tempfile
import unittest
from pathlib import Path


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


class BuildRatesDerivativesEvidenceTests(unittest.TestCase):
    def test_rows_pass_semantic_gate_and_include_cap_swaption_spans(self):
        from scripts import build_rates_derivatives_evidence
        from scripts import semantic_gate_audit
        from scripts import source_registry

        rows = build_rates_derivatives_evidence.build_rows()
        registry = source_registry.build_registry({"records": []})
        report = semantic_gate_audit.audit_rows(rows, registry, default_mode="retrieval_training")

        self.assertEqual(report["severity"], "pass")
        self.assertGreaterEqual(len(rows), 2)
        user_text = "\n".join(message["content"] for row in rows for message in row["messages"] if message["role"] == "user")
        assistant_text = "\n".join(message["content"] for row in rows for message in row["messages"] if message["role"] == "assistant")
        self.assertIn("payer swaption", user_text.lower())
        self.assertIn("interest-rate cap", user_text.lower())
        self.assertIn("[[span:occ_interest_rate_cap_payoff]]", assistant_text)
        self.assertIn("[[span:cftc_swaption_right_to_enter_swap]]", assistant_text)
        span_ids = [
            span["span_id"]
            for row in rows
            for span in row["evidence"]["supporting_spans"]
        ]
        self.assertEqual(len(span_ids), len(set(span_ids)))

    def test_cli_writes_rows_report_and_manifest_that_routes_fin06(self):
        from scripts import build_rates_derivatives_evidence
        from scripts import retrieval_manifest
        from scripts import retrieval_router

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows_path = root / "rates.jsonl"
            report_path = root / "rates_report.json"
            manifest_path = root / "manifest.json"
            recall_path = root / "recall.json"
            recall_html = root / "recall.html"

            rc = build_rates_derivatives_evidence.main(
                [
                    "--output",
                    str(rows_path),
                    "--report-json",
                    str(report_path),
                ]
            )
            self.assertEqual(rc, 0)
            rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
            self.assertGreaterEqual(len(rows), 2)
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
                "When would a treasurer prefer a cap over a payer swaption for floating-rate debt?",
                manifest,
                [],
                pillar="finance-reasoning",
                top_k=4,
            )

            self.assertTrue(contexts)
            joined = " ".join(context["snippet"] for context in contexts).lower()
            self.assertIn("cap", joined)
            self.assertIn("payer swaption", joined)
            self.assertTrue(any(context["citation"] == "[[span:occ_interest_rate_cap_payoff]]" for context in contexts))


if __name__ == "__main__":
    unittest.main()
