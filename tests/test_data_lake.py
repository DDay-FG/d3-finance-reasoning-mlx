import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from scripts import data_lake


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")


class DataLakeTests(unittest.TestCase):
    def test_schema_contains_workstation_tables_and_point_in_time_columns(self):
        with tempfile.TemporaryDirectory() as d:
            db_path = Path(d) / "lake.db"
            report = data_lake.init_database(db_path)

            self.assertEqual(report["severity"], "pass")
            self.assertEqual(report["missing_tables"], [])
            self.assertTrue(db_path.exists())

            with closing(sqlite3.connect(db_path)) as conn:
                tables = {
                    row[0]
                    for row in conn.execute(
                        "select name from sqlite_master where type = 'table' and name not like 'sqlite_%'"
                    )
                }
                self.assertTrue(set(data_lake.REQUIRED_TABLES).issubset(tables))
                for table in data_lake.POINT_IN_TIME_TABLES:
                    columns = {row[1] for row in conn.execute(f"pragma table_info({table})")}
                    self.assertTrue(set(data_lake.POINT_IN_TIME_COLUMNS).issubset(columns), table)

    def test_imports_source_registry_with_allowed_modes_and_required_gates(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            db_path = root / "lake.db"
            registry_path = root / "registry.json"
            write_json(
                registry_path,
                {
                    "sources": [
                        {
                            "source_id": "macrolens/MacroLens",
                            "url": "https://huggingface.co/datasets/macrolens/MacroLens",
                            "license": "cc-by-4.0",
                            "hard_status": "train",
                            "allowed_modes": {"derived_task": True, "direct_sft": False},
                            "required_gates": ["point_in_time", "deterministic_answer_validation"],
                        },
                        {
                            "source_id": "FinWorkBench/Finch",
                            "url": "https://huggingface.co/datasets/FinWorkBench/Finch",
                            "license": "cc-by-3.0",
                            "hard_status": "eval_only",
                            "allowed_modes": {"eval": True, "direct_sft": False},
                            "required_gates": ["benchmark_leakage"],
                        },
                    ]
                },
            )

            report = data_lake.init_database(db_path, registry_path=registry_path)

            self.assertEqual(report["source_registry_rows"], 2)
            with closing(sqlite3.connect(db_path)) as conn:
                row = conn.execute(
                    "select hard_status, allowed_modes_json, required_gates_json from source_registry where source_id = ?",
                    ("macrolens/MacroLens",),
                ).fetchone()
            self.assertEqual(row[0], "train")
            self.assertFalse(json.loads(row[1])["direct_sft"])
            self.assertIn("point_in_time", json.loads(row[2]))

    def test_cli_writes_database_json_and_html_report(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            db_path = root / "lake.db"
            registry_path = root / "registry.json"
            report_json = root / "lake.json"
            report_html = root / "lake.html"
            write_json(registry_path, {"sources": []})

            rc = data_lake.main(
                [
                    "init",
                    "--db",
                    str(db_path),
                    "--registry",
                    str(registry_path),
                    "--report-json",
                    str(report_json),
                    "--report-html",
                    str(report_html),
                ]
            )

            self.assertEqual(rc, 0)
            self.assertTrue(db_path.exists())
            self.assertEqual(json.loads(report_json.read_text())["severity"], "pass")
            self.assertIn("Local Data Lake Foundation", report_html.read_text())
            self.assertIn("report-data", report_html.read_text())


if __name__ == "__main__":
    unittest.main()
