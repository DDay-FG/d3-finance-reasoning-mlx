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


def write_cache(path: Path, rows: list[dict]) -> None:
    write_json(
        path,
        {
            "features": [],
            "rows": [{"row_idx": idx, "row": row, "truncated_cells": []} for idx, row in enumerate(rows)],
            "num_rows_total": len(rows),
            "num_rows_per_page": len(rows),
            "partial": False,
        },
    )


class RetrievalRouterTests(unittest.TestCase):
    def test_route_query_returns_cited_evidence_and_official_filing_contexts(self):
        from scripts import retrieval_router

        manifest = {
            "documents": [
                {
                    "doc_id": "swaption_cap_span",
                    "source_id": "distill_tutor/internal",
                    "as_of_date": "2026-06-01",
                    "text": "A cap hedges floating-rate debt by limiting the reference rate. A payer swaption creates the right to enter a pay-fixed swap.",
                }
            ],
            "queries": [],
        }
        official_pages = [
            {
                "corpus_id": "10",
                "doc_id": "jpmorgan_chase_2024",
                "page_number_in_doc": 107,
                "markdown": "JPMorgan Chase common share repurchase program completed 18.841 billion against a 30 billion authorization.",
            }
        ]

        contexts = retrieval_router.route_query(
            "When would a treasurer prefer a cap over a payer swaption for floating-rate debt?",
            manifest,
            official_pages,
            top_k=3,
        )

        self.assertGreaterEqual(len(contexts), 1)
        self.assertEqual(contexts[0]["source_type"], "evidence_span")
        self.assertEqual(contexts[0]["citation"], "[[span:swaption_cap_span]]")
        self.assertIn("floating-rate debt", contexts[0]["snippet"])
        self.assertFalse(any(context["source_type"] == "official_filing_page" for context in contexts))

        filing_contexts = retrieval_router.route_query(
            "Did JPMorgan complete more than half of its common share repurchase authorization?",
            manifest,
            official_pages,
            top_k=3,
        )
        self.assertTrue(any(context["source_type"] == "official_filing_page" for context in filing_contexts))
        self.assertTrue(any(context["citation"] == "[[filing:jpmorgan_chase_2024:p107]]" for context in filing_contexts))

    def test_route_query_returns_viz_canon_context_for_chart_prompts(self):
        from scripts import retrieval_router

        contexts = retrieval_router.route_query(
            "Design an interactive D3 LBO value creation bridge with a waterfall and sensitivity slider.",
            {"documents": [], "queries": []},
            [],
            viz_canon=[
                {
                    "id": "lbo_value_creation_bridge",
                    "finance_domain": "private_equity_lbo",
                    "decision_question": "Which operating, leverage, multiple, and timing components drove sponsor MOIC and IRR?",
                    "recommended_charts": ["waterfall bridge", "IRR sensitivity strip"],
                    "avoid_charts": ["pie chart", "3D waterfall"],
                    "interactions": ["scenario slider"],
                    "d3_observable_hooks": ["d3.scaleLinear"],
                    "good_example": "Signed bars walk entry equity to exit equity value.",
                    "bad_example": "A decorative waterfall hides value-driver math.",
                }
            ],
            top_k=2,
        )

        self.assertEqual(contexts[0]["source_type"], "viz_canon")
        self.assertEqual(contexts[0]["citation"], "[[viz:lbo_value_creation_bridge]]")
        self.assertIn("waterfall bridge", contexts[0]["snippet"])

    def test_finance_only_prompt_does_not_receive_viz_canon_context_without_visual_intent(self):
        from scripts import retrieval_router

        contexts = retrieval_router.route_query(
            "When would a corporate treasurer prefer a payer swaption or a cap, and when would one be better than the other?",
            {
                "documents": [
                    {
                        "doc_id": "generic_rate_span",
                        "source_id": "vidore/vidore_v3_finance_en",
                        "text": "A corporate treasurer manages floating-rate debt exposure and interest rate risk through funding policy and other tools.",
                    }
                ],
                "queries": [],
            },
            [],
            viz_canon=[
                {
                    "id": "yield_curve_key_rate_duration",
                    "finance_domain": "fixed_income_risk",
                    "decision_question": "Where is a bond portfolio exposed along the curve?",
                    "recommended_charts": ["key-rate duration bar ladder"],
                    "interactions": ["curve shift slider"],
                }
            ],
            pillar="finance-reasoning",
            top_k=2,
        )

        self.assertEqual(contexts, [])

    def test_rates_derivatives_reference_requires_derivative_specific_query_terms(self):
        from scripts import retrieval_router

        manifest = {
            "documents": [
                {
                    "doc_id": "cftc_fixed_float_payer_swap",
                    "source_id": "public/cftc_occ_rates_derivatives_reference",
                    "text": "A fixed-floating swap has one side pay a fixed rate and receive a floating rate; a payer swaption is the right to become the fixed-rate payer.",
                },
                {
                    "doc_id": "occ_interest_rate_cap_payoff",
                    "source_id": "public/cftc_occ_rates_derivatives_reference",
                    "text": "An interest-rate cap pays when the reference rate exceeds the cap strike.",
                },
            ],
            "queries": [],
        }

        convexity_contexts = retrieval_router.route_query(
            "Explain convexity in fixed income: why does a bond price rise more from a rate drop than it falls from a rate rise?",
            manifest,
            [],
            pillar="finance-reasoning",
            top_k=4,
        )
        fin06_contexts = retrieval_router.route_query(
            "Explain the difference between a payer swaption and a cap for floating-rate debt.",
            manifest,
            [],
            pillar="finance-reasoning",
            top_k=4,
        )

        self.assertEqual(convexity_contexts, [])
        self.assertTrue(fin06_contexts)
        self.assertTrue(any(context["citation"] == "[[span:occ_interest_rate_cap_payoff]]" for context in fin06_contexts))

    def test_lbo_formula_reference_requires_moic_irr_timing_terms(self):
        from scripts import retrieval_router

        manifest = {
            "documents": [
                {
                    "doc_id": "lbo_moic_irr_single_cash_flow_identity",
                    "source_id": "public/lbo_moic_irr_formula_reference",
                    "text": "For one initial investment and one terminal exit, MOIC equals exit value divided by invested capital, and annual IRR equals MOIC raised to one divided by hold years minus one.",
                },
                {
                    "doc_id": "lbo_3x_15pct_hold_period_identity",
                    "source_id": "public/lbo_moic_irr_formula_reference",
                    "text": "A 3.0x MOIC over five years implies about 24.6% annual IRR; a 3.0x MOIC at 15% IRR requires about 7.86 years.",
                },
            ],
            "queries": [],
        }

        decomposition_contexts = retrieval_router.route_query(
            "Decompose the equity return of an LBO into deleveraging, EBITDA growth, and multiple expansion.",
            manifest,
            [],
            pillar="finance-reasoning",
            top_k=4,
        )
        fin01_contexts = retrieval_router.route_query(
            "In an LBO, walk through why a deal can post a 3.0x MOIC yet only a 15% IRR. Quantify with a concrete 5-year hold example.",
            manifest,
            [],
            pillar="finance-reasoning",
            top_k=4,
        )

        self.assertEqual(decomposition_contexts, [])
        self.assertTrue(fin01_contexts)
        self.assertTrue(
            any(context["citation"] == "[[span:lbo_3x_15pct_hold_period_identity]]" for context in fin01_contexts)
        )

    def test_private_fund_reference_requires_fund_metric_terms(self):
        from scripts import retrieval_router

        manifest = {
            "documents": [
                {
                    "doc_id": "private_fund_dpi_rvpi_tvpi_identity",
                    "source_id": "public/private_fund_performance_formula_reference",
                    "text": "DPI equals cumulative cash distributions divided by paid-in capital. RVPI equals remaining net asset value divided by paid-in capital. TVPI equals DPI plus RVPI.",
                },
                {
                    "doc_id": "private_fund_irr_dpi_jcurve_interpretation",
                    "source_id": "public/private_fund_performance_formula_reference",
                    "text": "A high fund IRR with moderate DPI can reflect early distributions, unrealized NAV appreciation, or both; the J-curve describes early negative returns followed by later recovery.",
                },
            ],
            "queries": [],
        }

        lbo_contexts = retrieval_router.route_query(
            "In an LBO, walk through why a deal can post a 3.0x MOIC yet only a 15% IRR.",
            manifest,
            [],
            pillar="finance-reasoning",
            top_k=4,
        )
        fin12_contexts = retrieval_router.route_query(
            "A fund reports 18% IRR but 1.4x DPI after 6 years. Reconcile these and discuss unrealized value and J-curve timing.",
            manifest,
            [],
            pillar="finance-reasoning",
            top_k=4,
        )

        self.assertEqual(lbo_contexts, [])
        self.assertTrue(fin12_contexts)
        self.assertTrue(
            any(context["citation"] == "[[span:private_fund_dpi_rvpi_tvpi_identity]]" for context in fin12_contexts)
        )

    def test_bond_ytm_reference_requires_bond_pricing_and_yield_terms(self):
        from scripts import retrieval_router

        self.assertTrue(
            hasattr(retrieval_router, "BOND_YTM_SOURCE_ID"),
            "retrieval router should define source-specific bond YTM gating",
        )
        manifest = {
            "documents": [
                {
                    "doc_id": "bond_discount_price_ytm_above_coupon",
                    "source_id": "public/bond_ytm_formula_reference",
                    "text": "A fixed-coupon bond priced below par has yield to maturity above the coupon rate because the investor earns coupon income plus pull-to-par price accretion.",
                },
                {
                    "doc_id": "bond_96_price_6pct_4yr_ytm_estimate",
                    "source_id": "public/bond_ytm_formula_reference",
                    "text": "For a 6% annual coupon, four-year maturity, and price of 96, the quick YTM approximation is about 7.1%.",
                },
            ],
            "queries": [],
        }

        duration_contexts = retrieval_router.route_query(
            "Explain key-rate duration for a bond portfolio and why long-duration assets move more when rates fall.",
            manifest,
            [],
            pillar="finance-reasoning",
            top_k=4,
        )
        fin02_contexts = retrieval_router.route_query(
            "A bond has 6% annual coupon, 4-year maturity, priced at 96. Explain why its yield-to-maturity exceeds 6% and estimate YTM without a calculator.",
            manifest,
            [],
            pillar="finance-reasoning",
            top_k=4,
        )

        self.assertEqual(duration_contexts, [])
        self.assertTrue(fin02_contexts)
        self.assertTrue(
            any(context["citation"] == "[[span:bond_96_price_6pct_4yr_ytm_estimate]]" for context in fin02_contexts)
        )

    def test_context_pack_formats_evidence_for_prompt_augmentation(self):
        from scripts import retrieval_router

        prompt = {"id": "fin06", "pillar": "finance-reasoning", "prompt": "Explain a cap versus a payer swaption."}
        contexts = [
            {
                "context_id": "evidence:swaption_cap_span",
                "source_type": "evidence_span",
                "citation": "[[span:swaption_cap_span]]",
                "snippet": "A cap limits floating-rate exposure; a payer swaption gives the right to pay fixed.",
                "score": 1.0,
            }
        ]

        pack = retrieval_router.build_context_pack(prompt, contexts)

        self.assertEqual(pack["prompt_id"], "fin06")
        self.assertIn("[[span:swaption_cap_span]]", pack["retrieval_context"])
        self.assertIn("Use the retrieved context", pack["augmented_prompt"])
        self.assertIn("Do not cite bracketed item numbers", pack["augmented_prompt"])

    def test_cli_writes_context_jsonl_report_html_and_index_manifest(self):
        from scripts import retrieval_router

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prompts = root / "prompts.jsonl"
            manifest = root / "manifest.json"
            cache_root = root / "cache"
            viz_canon = root / "viz_canon.json"
            output = root / "contexts.jsonl"
            report_json = root / "report.json"
            report_html = root / "report.html"
            index_manifest = root / "index_manifest.json"
            write_jsonl(
                prompts,
                [
                    {
                        "id": "fin06",
                        "pillar": "finance-reasoning",
                        "prompt": "Explain a cap versus a payer swaption for floating-rate debt.",
                    }
                ],
            )
            write_json(
                manifest,
                {
                    "documents": [
                        {
                            "doc_id": "swaption_cap_span",
                            "source_id": "distill_tutor/internal",
                            "text": "A cap limits floating-rate debt exposure; a payer swaption gives the right to enter a pay-fixed swap.",
                        }
                    ],
                    "queries": [],
                },
            )
            write_cache(
                cache_root / "corpus.json",
                [
                    {
                        "corpus_id": 10,
                        "doc_id": "jpmorgan_chase_2024",
                        "page_number_in_doc": 107,
                        "markdown": "JPMorgan Chase repurchase program details.",
                    }
                ],
            )
            write_json(
                viz_canon,
                [
                    {
                        "id": "rates_hedge_chart",
                        "finance_domain": "fixed_income_risk",
                        "decision_question": "How should a treasurer compare floating-rate hedge structures?",
                        "recommended_charts": ["payoff curve", "scenario matrix"],
                        "avoid_charts": ["pie chart"],
                        "interactions": ["rate shock slider"],
                        "d3_observable_hooks": ["d3.line"],
                    }
                ],
            )

            rc = retrieval_router.main(
                [
                    "--prompts",
                    str(prompts),
                    "--manifest-json",
                    str(manifest),
                    "--cache-root",
                    str(cache_root),
                    "--viz-canon-json",
                    str(viz_canon),
                    "--output-jsonl",
                    str(output),
                    "--report-json",
                    str(report_json),
                    "--report-html",
                    str(report_html),
                    "--index-manifest",
                    str(index_manifest),
                    "--min-context-prompts",
                    "1",
                ]
            )

            self.assertEqual(rc, 0)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(rows[0]["prompt_id"], "fin06")
            self.assertGreaterEqual(rows[0]["context_count"], 1)
            report = json.loads(report_json.read_text())
            self.assertEqual(report["severity"], "pass")
            self.assertEqual(report["metrics"]["prompt_count"], 1)
            self.assertEqual(report["metrics"]["prompts_with_context"], 1)
            self.assertIn("report-data", report_html.read_text())
            manifest_payload = json.loads(index_manifest.read_text())
            self.assertEqual(manifest_payload["retrieval_router"]["context_path"], str(output))


if __name__ == "__main__":
    unittest.main()
