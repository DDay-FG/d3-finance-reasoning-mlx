import json
import tempfile
import unittest
from pathlib import Path

from scripts import legacy_source_audit as legacy


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def row(source: str, row_id: str = "r1") -> dict:
    return {
        "id": row_id,
        "source": source,
        "pillar": "1",
        "messages": [
            {"role": "user", "content": "Compute revenue growth from 100 to 110."},
            {"role": "assistant", "content": "Revenue grew by 10%."},
        ],
    }


class LegacySourceAuditTests(unittest.TestCase):
    def test_known_legacy_source_has_provenance_but_is_not_v2_1_eligible_without_gate_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "generated.jsonl").write_text("{}\n")
            catalog = [
                {
                    "file": "generated.jsonl",
                    "label": "finance-reasoning-synthetic",
                    "pillar": "1-2",
                    "method": "Claude Opus 4.8, synthetic",
                }
            ]

            report = legacy.audit_rows([row("finance-reasoning-synthetic")], catalog, root)
            item = report["sources"][0]

            self.assertEqual(report["severity"], "fail")
            self.assertTrue(item["known_to_package"])
            self.assertTrue(item["source_files_exist"])
            self.assertFalse(item["v2_1_eligible"])
            self.assertIn("missing governed source_id", item["blocking_reasons"])
            self.assertIn("missing semantic gate evidence", item["blocking_reasons"])

    def test_unknown_legacy_source_is_quarantined(self):
        report = legacy.audit_rows([row("mystery-source")], [], Path("/tmp/nope"))
        item = report["sources"][0]

        self.assertEqual(report["severity"], "fail")
        self.assertFalse(item["known_to_package"])
        self.assertEqual(item["recommended_status"], "quarantine")
        self.assertIn("not declared in package_dataset.SOURCES", item["blocking_reasons"])

    def test_cli_writes_json_and_html_reports(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data_dir = root / "data"
            data_dir.mkdir()
            (data_dir / "generated.jsonl").write_text("{}\n")
            input_path = root / "rows.jsonl"
            json_out = root / "legacy.json"
            html_out = root / "legacy.html"
            write_jsonl(input_path, [row("finance-reasoning-synthetic")])

            rc = legacy.main(
                [
                    "--input",
                    str(input_path),
                    "--data-dir",
                    str(data_dir),
                    "--output-json",
                    str(json_out),
                    "--output-html",
                    str(html_out),
                ]
            )

            self.assertEqual(rc, 1)
            self.assertEqual(json.loads(json_out.read_text())["severity"], "fail")
            self.assertIn("Legacy Source Audit", html_out.read_text())


if __name__ == "__main__":
    unittest.main()
