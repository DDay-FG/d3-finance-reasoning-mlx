import json
import tempfile
import unittest
from pathlib import Path

from scripts import build_macrolens_repair_preview as builder
from scripts import semantic_gate_audit


def cache_payload(rows: list[dict]) -> dict:
    return {"features": [], "rows": [{"row_idx": i, "row": row, "truncated_cells": []} for i, row in enumerate(rows)]}


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")


def valuation_row(**overrides) -> dict:
    row = {
        "ticker": "AX",
        "date": "2021-03-31T00:00:00",
        "sector": "Financials",
        "industry": "Banks - Regional",
        "stmt_total_debt": 365_753_000.0,
        "stmt_total_equity": 1_345_650_000.0,
        "stmt_tax_provision": 22_404_000.0,
        "stmt_pretax_income": 76_049_000.0,
        "stmt_interest_expense": 20_005_000.0,
        "derived_debt_to_equity": 0.2718039609110839,
        "derived_effective_tax_rate": 0.29459953451064447,
        "derived_cost_of_debt": 0.054695381856061334,
    }
    row.update(overrides)
    return row


def registry() -> dict:
    return {
        "sources": [
            {
                "source_id": "macrolens/MacroLens",
                "hard_status": "train",
                "allowed_modes": {"derived_task": True, "direct_sft": False},
                "required_gates": [
                    "semantic_quality",
                    "distribution_balance",
                    "benchmark_leakage",
                    "point_in_time",
                    "deterministic_answer_validation",
                ],
            }
        ]
    }


class BuildMacrolensRepairPreviewTests(unittest.TestCase):
    def test_builds_governed_deterministic_metric_rows_that_pass_semantic_gate(self):
        rows = builder.build_preview_rows([valuation_row()], limit=10)

        self.assertEqual(
            [row["curriculum"]["distribution_bucket"] for row in rows],
            ["macrolens_debt_to_equity", "macrolens_effective_tax_rate", "macrolens_cost_of_debt"],
        )
        assistant_text = "\n".join(row["messages"][2]["content"] for row in rows)
        self.assertIn("0.272x", assistant_text)
        self.assertIn("29.5%", assistant_text)
        self.assertIn("5.47%", assistant_text)
        self.assertTrue(all(row["validation"]["deterministic_checks"][0]["passed"] for row in rows))

        report = semantic_gate_audit.audit_rows(rows, registry(), default_mode="derived_task")
        self.assertEqual(report["severity"], "pass")

    def test_skips_rows_with_unusable_or_inconsistent_metrics(self):
        rows = builder.build_preview_rows(
            [
                valuation_row(ticker="BAD", stmt_total_debt=0.0, derived_debt_to_equity=0.0, derived_cost_of_debt=None),
                valuation_row(ticker="ODD", stmt_tax_provision=None, derived_effective_tax_rate=None),
            ],
            limit=10,
        )

        ids = [row["id"] for row in rows]
        self.assertNotIn("macrolens_BAD_cost_of_debt_2021-03-31", ids)
        self.assertNotIn("macrolens_ODD_effective_tax_rate_2021-03-31", ids)
        self.assertIn("macrolens_BAD_debt_to_equity_2021-03-31", ids)

    def test_cli_writes_preview_jsonl_and_report(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cache = root / "valuation.json"
            out = root / "preview.jsonl"
            report = root / "report.json"
            write_json(cache, cache_payload([valuation_row()]))

            rc = builder.main(
                [
                    "--valuation-inputs",
                    str(cache),
                    "--limit",
                    "2",
                    "--output",
                    str(out),
                    "--report-json",
                    str(report),
                ]
            )

            self.assertEqual(rc, 0)
            self.assertEqual(len(out.read_text().splitlines()), 2)
            payload = json.loads(report.read_text())
            self.assertEqual(payload["rows"], 2)
            self.assertEqual(payload["source_id"], "macrolens/MacroLens")


if __name__ == "__main__":
    unittest.main()
