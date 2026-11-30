import json
import tempfile
import unittest
from pathlib import Path


class BuildVizCanonTests(unittest.TestCase):
    def test_canon_covers_finance_visualization_hard_prompt_domains(self):
        from scripts import build_viz_canon

        canon = build_viz_canon.build_canon()
        ids = {entry["id"] for entry in canon}

        required = {
            "lbo_value_creation_bridge",
            "lp_risk_adjusted_performance",
            "yield_curve_key_rate_duration",
            "credit_rating_migration_flows",
            "fund_risk_return_scatter",
            "dcf_waterfall_sensitivity",
            "rate_hike_coverage_scrolly",
            "portfolio_concentration_risk",
            "deal_irr_distribution",
            "correlation_regime_breakdown",
            "log_scale_financial_series",
            "aum_level_and_growth",
        }
        self.assertTrue(required.issubset(ids))
        for entry in canon:
            self.assertGreaterEqual(len(entry["recommended_charts"]), 1)
            self.assertGreaterEqual(len(entry["avoid_charts"]), 1)
            self.assertGreaterEqual(len(entry["d3_observable_hooks"]), 2)
            self.assertGreaterEqual(len(entry["rubric"]), 4)
            self.assertIn("finance_domain", entry)

    def test_audit_report_requires_bad_good_examples_templates_and_accessibility(self):
        from scripts import build_viz_canon

        report = build_viz_canon.audit_canon(build_viz_canon.build_canon())

        self.assertEqual(report["severity"], "pass")
        self.assertGreaterEqual(report["metrics"]["entry_count"], 12)
        self.assertEqual(report["metrics"]["missing_required_domains"], [])
        self.assertEqual(report["metrics"]["entries_missing_good_bad_examples"], [])
        self.assertEqual(report["metrics"]["entries_missing_d3_hooks"], [])
        self.assertEqual(report["metrics"]["entries_missing_accessibility"], [])

    def test_cli_writes_canon_jsonl_json_and_html_report(self):
        from scripts import build_viz_canon

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out_dir = root / "data/viz_canon"
            report_json = root / "reports/viz-canon-2026-06-01.json"
            report_html = root / "reports/viz-canon-2026-06-01.html"

            rc = build_viz_canon.main(
                [
                    "--output-dir",
                    str(out_dir),
                    "--report-json",
                    str(report_json),
                    "--report-html",
                    str(report_html),
                ]
            )

            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "canon.json").exists())
            self.assertTrue((out_dir / "canon.jsonl").exists())
            self.assertTrue((out_dir / "training_tasks.jsonl").exists())
            report = json.loads(report_json.read_text())
            self.assertEqual(report["severity"], "pass")
            self.assertIn("report-data", report_html.read_text())
            self.assertGreaterEqual(len((out_dir / "training_tasks.jsonl").read_text().strip().splitlines()), 12)


if __name__ == "__main__":
    unittest.main()
