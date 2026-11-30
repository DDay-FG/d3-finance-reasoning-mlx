import json
import tempfile
import unittest
from pathlib import Path

from scripts import hard_prompt_analyze as analyze


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class HardPromptAnalyzeTests(unittest.TestCase):
    def test_analyzes_complete_generations_by_model_and_pillar(self):
        prompts = [
            {"id": "fin01", "pillar": "finance-reasoning", "prompt": "Explain IRR with a number."},
            {"id": "viz01", "pillar": "finance-dataviz", "prompt": "Design a D3 chart."},
        ]
        specs = [
            {"id": "base"},
            {"id": "v1"},
            {"id": "v2_best"},
        ]
        rows = []
        for prompt in prompts:
            for spec in specs:
                rows.append(
                    {
                        "model_id": spec["id"],
                        "prompt_id": prompt["id"],
                        "pillar": prompt["pillar"],
                        "prompt": prompt["prompt"],
                        "returncode": 0,
                        "response": (
                            "This answer explains the reasoning with a concrete 15% IRR calculation, "
                            "identifies the investment cash flow pattern, states the reinvestment caveat, "
                            "and proposes a D3 chart design with hover details, source notes, responsive "
                            "layout, and an interaction that exposes the underlying numerator and denominator."
                        ),
                    }
                )

        report = analyze.analyze_rows(prompts, specs, rows)

        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["expected_jobs"], 6)
        self.assertEqual(report["completed_jobs"], 6)
        self.assertEqual(report["missing_jobs"], 0)
        self.assertEqual(report["models"]["base"]["completed"], 2)
        self.assertEqual(report["pillars"]["finance-reasoning"]["completed"], 3)
        self.assertEqual(report["quality"]["flagged_jobs"], 0)

    def test_detects_missing_failed_empty_and_short_outputs(self):
        prompts = [
            {"id": "fin01", "pillar": "finance-reasoning", "prompt": "Explain IRR."},
            {"id": "fin02", "pillar": "finance-reasoning", "prompt": "Explain YTM."},
        ]
        specs = [{"id": "base"}]
        rows = [
            {"model_id": "base", "prompt_id": "fin01", "pillar": "finance-reasoning", "returncode": 0, "response": "ok"},
            {"model_id": "base", "prompt_id": "fin02", "pillar": "finance-reasoning", "returncode": 1, "response": "", "stderr_tail": "failed"},
        ]

        report = analyze.analyze_rows(prompts, specs, rows)

        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["completed_jobs"], 1)
        self.assertEqual(report["failed_jobs"], 1)
        self.assertEqual(report["missing_jobs"], 0)
        flags = {flag["reason"] for flag in report["quality"]["flags"]}
        self.assertIn("too_short", flags)
        self.assertIn("empty_response", flags)

    def test_flags_visible_chain_of_thought_scaffolding(self):
        row = {
            "model_id": "base",
            "prompt_id": "fin01",
            "pillar": "finance-reasoning",
            "returncode": 0,
            "response": (
                "Here is a thinking process that leads to the answer. First I will analyze the "
                "request, then deconstruct the concepts, then calculate the IRR. The answer is "
                "that a 3.0x MOIC over five years is approximately a 24.6% IRR, so the requested "
                "15% figure requires a longer hold or a different cash-flow convention."
            ),
        }

        flags = analyze.quality_flags(row)

        self.assertIn("chain_of_thought_leak", flags)

    def test_flags_visible_think_tags(self):
        row = {
            "model_id": "v2_best",
            "prompt_id": "mix02",
            "pillar": "finance+viz",
            "returncode": 0,
            "response": (
                "Sharpe penalizes total volatility, Sortino focuses on downside deviation, and Calmar "
                "uses maximum drawdown. </think> Final answer: use a quadrant scatter with Sharpe on "
                "x, Sortino on y, bubble size for Calmar, and color by strategy."
            ),
        }

        flags = analyze.quality_flags(row)

        self.assertIn("think_tag_leak", flags)

    def test_flags_unresolved_template_placeholders(self):
        row = {
            "model_id": "v2_best",
            "prompt_id": "ws_credit_memo_01",
            "pillar": "workstation:credit_memo",
            "returncode": 0,
            "response": (
                "Final answer: [Issuer] has net leverage of [X.X]x as of [report date]. "
                "This response has enough words to avoid the short-response flag while still "
                "containing unresolved template placeholders that should not be accepted as a "
                "finished finance answer for a local workstation evaluation."
            ),
        }

        flags = analyze.quality_flags(row)

        self.assertIn("unresolved_placeholder", flags)

    def test_flags_validator_pass_claims_without_tool_output(self):
        row = {
            "model_id": "v2_best",
            "prompt_id": "ws_macro_rates_01",
            "pillar": "workstation:macro_rates",
            "returncode": 0,
            "response": (
                "Artifact not produced in this text-only canary. Validation checklist: "
                "point_in_time_leakage_check: PASS. financial_formula_validator: PASS. "
                "citation_validator: PASS. This response has enough words to avoid a short "
                "output flag but it still claims validators passed even though no validator "
                "tool output exists in the generation record."
            ),
        }

        flags = analyze.quality_flags(row)

        self.assertIn("unverified_validator_pass_claim", flags)

    def test_flags_artifact_success_claims_when_artifact_not_produced(self):
        row = {
            "model_id": "v2_best",
            "prompt_id": "ws_powerpoint_generation_01",
            "pillar": "workstation:powerpoint_generation",
            "returncode": 0,
            "response": (
                "Artifact not produced in this text-only canary. Validation checklist: "
                "Slide titles state conclusions: yes. Chart source notes and units visible: yes. "
                "Appendix used for detail: yes. Open/render and layout validation would pass once "
                "rendered. This should be treated as unverified artifact-success language because "
                "no pptx_engine or validator output was actually recorded."
            ),
        }

        flags = analyze.quality_flags(row)

        self.assertIn("unverified_artifact_success_claim", flags)

    def test_flags_unsupported_concrete_financial_values_in_workstation_canary(self):
        row = {
            "model_id": "v2_2_iter40",
            "prompt_id": "ws_counterparty_risk_01",
            "pillar": "workstation:counterparty_risk",
            "prompt": (
                "Counterparty Risk smoke task 01: Given an exposure ladder in the base case scenario, "
                "assess exposure, collateral, ratings migration, wrong-way risk, and remediation steps."
            ),
            "returncode": 0,
            "response": (
                "Final answer: Base-case EAD = $42.5M, made up of current exposure of $18.2M "
                "and PFE of $24.3M at 99% VaR. Collateral covers 62% of current exposure. "
                "Ratings migration is Baa1 to Ba1 under stress. These precise values are not "
                "grounded in any supplied exposure ladder, but the prose is long enough to avoid "
                "the short-response quality flag."
            ),
        }

        flags = analyze.quality_flags(row)

        self.assertIn("unsupported_concrete_financial_value", flags)

    def test_does_not_flag_normal_prose_that_mentions_error_risk(self):
        row = {
            "model_id": "v2_best",
            "prompt_id": "chart02",
            "pillar": "chart-selection",
            "returncode": 0,
            "response": (
                "A dual-axis chart increases cognitive load and error risk because viewers must map each "
                "series to a different scale. Use small multiples or a normalized index instead, with clear "
                "axis labels, benchmark context, and tooltips for exact revenue and margin values."
            ),
        }

        flags = analyze.quality_flags(row)

        self.assertNotIn("error_text", flags)

    def test_flags_response_that_ends_mid_sentence(self):
        row = {
            "model_id": "v2_best",
            "prompt_id": "viz07",
            "pillar": "finance-dataviz",
            "returncode": 0,
            "response": (
                "The visualization should show EBIT flowing to interest expense, then animate a rate hike "
                "that increases the denominator and lowers coverage. Add a covenant threshold, a leverage "
                "slider, and labels that connect each scroll step to the formula. This is why highly levered firms"
            ),
        }

        flags = analyze.quality_flags(row)

        self.assertIn("nonterminal_ending", flags)

    def test_markdown_emphasis_after_punctuation_is_terminal(self):
        row = {
            "model_id": "v2_best",
            "prompt_id": "fin06",
            "pillar": "finance-reasoning",
            "returncode": 0,
            "response": (
                "A cap directly limits floating-rate cash interest at the cap strike, while a payer "
                "swaption gives the right to enter a pay-fixed swap in the future. Choose the cap for "
                "direct current-period debt protection and the swaption for future refinancing protection. "
                "**Cap = direct spot-rate ceiling; payer swaption = future swap-rate ceiling.**"
            ),
        }

        flags = analyze.quality_flags(row)

        self.assertNotIn("nonterminal_ending", flags)

    def test_markdown_checklist_final_item_is_terminal(self):
        row = {
            "model_id": "v2_2_iter40",
            "prompt_id": "ws_coding_multilanguage_01",
            "pillar": "workstation:coding_multilanguage",
            "returncode": 0,
            "response": (
                "No failing test log or source code was provided in the prompt, so no code change can be made. "
                "The canary requires a concrete failing test to reproduce, fix, and validate. Artifact: not "
                "produced in this text-only canary.\n\n"
                "Validation checklist:\n"
                "- [ ] Failing test log received and reproduced\n"
                "- [ ] Fix scoped to the failure, preserving existing style\n"
                "- [ ] unit_test_pass_check passes after fix\n"
                "- [ ] security_static_check passes (no uncontrolled network/file access)\n"
                "- [ ] code_sandbox executes cleanly"
            ),
        }

        flags = analyze.quality_flags(row)

        self.assertNotIn("nonterminal_ending", flags)

    def test_cli_writes_json_and_html_for_missing_generation_file(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prompts = root / "hard.jsonl"
            output = root / "missing.jsonl"
            report_json = root / "analysis.json"
            report_html = root / "analysis.html"
            write_jsonl(prompts, [{"id": "fin01", "pillar": "finance", "prompt": "Explain IRR."}])

            rc = analyze.main(
                [
                    "--prompts",
                    str(prompts),
                    "--generations",
                    str(output),
                    "--model-id",
                    "base",
                    "--output-json",
                    str(report_json),
                    "--output-html",
                    str(report_html),
                ]
            )

            self.assertEqual(rc, 0)
            payload = json.loads(report_json.read_text())
            self.assertEqual(payload["status"], "not_started")
            self.assertEqual(payload["expected_jobs"], 1)
            self.assertEqual(payload["missing_jobs"], 1)
            self.assertIn("Hard Prompt Generation Analysis", report_html.read_text())
            self.assertIn("report-data", report_html.read_text())


if __name__ == "__main__":
    unittest.main()
