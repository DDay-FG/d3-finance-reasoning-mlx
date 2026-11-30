import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from scripts import build_treasury_rates_repair_preview as treasury
from scripts import data_lake
from scripts import semantic_gate_audit


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")


class TreasuryRatesRepairPreviewTests(unittest.TestCase):
    def fixture(self) -> dict:
        return {
            "source_id": "official/treasury_yield_curve",
            "source_url": "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?field_tdr_date_value=2026&type=daily_treasury_yield_curve",
            "source_revision": "daily_treasury_yield_curve_2026_sample",
            "release_date": "2026-01-02",
            "available_at": "2026-01-02",
            "observations": [
                {"date": "2026-01-02", "rates": {"2 Yr": 3.47, "10 Yr": 4.19, "30 Yr": 4.86}},
                {"date": "2026-01-05", "rates": {"2 Yr": 3.46, "10 Yr": 4.17, "30 Yr": 4.85}},
            ],
        }

    def registry(self) -> dict:
        return {
            "sources": [
                {
                    "source_id": "official/treasury_yield_curve",
                    "hard_status": "train",
                    "allowed_modes": {"derived_task": True, "direct_sft": False},
                    "required_gates": ["point_in_time", "deterministic_answer_validation"],
                }
            ]
        }

    def test_ingests_treasury_fixture_into_rates_curve_table_with_pit_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            db_path = root / "lake.db"
            fixture_path = root / "treasury.json"
            write_json(fixture_path, self.fixture())
            data_lake.init_database(db_path)

            report = treasury.ingest_fixture(db_path, fixture_path)

            self.assertEqual(report["inserted_rows"], 6)
            with closing(sqlite3.connect(db_path)) as conn:
                row = conn.execute(
                    "select curve_date, maturity, par_yield, available_at, source_hash from rates_curves where curve_date = ? and maturity = ?",
                    ("2026-01-02", "10 Yr"),
                ).fetchone()
            self.assertEqual(row[0], "2026-01-02")
            self.assertEqual(row[1], "10 Yr")
            self.assertEqual(row[2], 4.19)
            self.assertEqual(row[3], "2026-01-02")
            self.assertTrue(row[4].startswith("sha256:"))

    def test_builds_2s10s_spread_rows_that_pass_semantic_gate(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            db_path = root / "lake.db"
            fixture_path = root / "treasury.json"
            write_json(fixture_path, self.fixture())
            data_lake.init_database(db_path)
            treasury.ingest_fixture(db_path, fixture_path)

            rows = treasury.build_spread_rows(db_path, limit=2)

            self.assertEqual(len(rows), 2)
            first = rows[0]
            self.assertEqual(first["source_id"], "official/treasury_yield_curve")
            self.assertEqual(first["metadata"]["available_at"], "2026-01-02")
            self.assertEqual(first["validation"]["deterministic_checks"][0]["computed_bps"], 72.0)
            self.assertIn("source_input_hashes", first["metadata"])
            self.assertIn("72 basis points", first["messages"][2]["content"])

            gate = semantic_gate_audit.audit_rows(rows, self.registry(), default_mode="derived_task")
            self.assertEqual(gate["severity"], "pass")

    def test_cli_writes_repair_rows_and_reports(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            db_path = root / "lake.db"
            fixture_path = root / "treasury.json"
            output = root / "rows.jsonl"
            report_json = root / "report.json"
            write_json(fixture_path, self.fixture())
            data_lake.init_database(db_path)

            rc = treasury.main(
                [
                    "--db",
                    str(db_path),
                    "--fixture",
                    str(fixture_path),
                    "--output",
                    str(output),
                    "--report-json",
                    str(report_json),
                    "--limit",
                    "1",
                ]
            )

            self.assertEqual(rc, 0)
            self.assertEqual(len(output.read_text().splitlines()), 1)
            report = json.loads(report_json.read_text())
            self.assertEqual(report["source_id"], "official/treasury_yield_curve")
            self.assertEqual(report["repair_rows"], 1)
            self.assertEqual(report["ingest"]["inserted_rows"], 6)


if __name__ == "__main__":
    unittest.main()
