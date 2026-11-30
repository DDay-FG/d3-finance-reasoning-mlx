import json
import tempfile
import unittest
from pathlib import Path

from scripts import filter_tail_budget_candidate as filt


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class FilterTailBudgetCandidateTests(unittest.TestCase):
    def test_filters_answer_tail_risk_rows_and_writes_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            input_train = root / "v2_6/train.jsonl"
            audit = root / "tail_audit.json"
            output_train = root / "v2_7/train.jsonl"
            manifest = root / "v2_7/manifest.json"
            write_jsonl(
                input_train,
                [
                    {"id": "keep-a", "source": "base"},
                    {"id": "drop-a", "source": "vidore"},
                    {"id": "keep-b", "source": "repair"},
                ],
            )
            write_json(
                audit,
                {
                    "severity": "fail",
                    "path": str(input_train),
                    "max_seq_length": 1152,
                    "metrics": {"answer_tail_risk_rows": 1},
                    "risk_rows": [
                        {
                            "id": "drop-a",
                            "source": "vidore",
                            "answer_tail_risk": True,
                            "answer_tail_dropped_tokens": 42,
                        }
                    ],
                },
            )

            rc = filt.main(
                [
                    "--input-train",
                    str(input_train),
                    "--tail-budget-audit",
                    str(audit),
                    "--output-train",
                    str(output_train),
                    "--manifest",
                    str(manifest),
                ]
            )

            self.assertEqual(rc, 0)
            output_rows = [json.loads(line) for line in output_train.read_text().splitlines()]
            self.assertEqual([row["id"] for row in output_rows], ["keep-a", "keep-b"])
            payload = json.loads(manifest.read_text())
            self.assertEqual(payload["input_rows"], 3)
            self.assertEqual(payload["removed_rows"], 1)
            self.assertEqual(payload["output_rows"], 2)
            self.assertEqual(payload["removed_ids"], ["drop-a"])
            self.assertEqual(payload["removed_sources"], {"vidore": 1})
            self.assertEqual(payload["tail_budget_audit"]["severity"], "fail")

    def test_refuses_truncated_tail_audit_risk_list(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            input_train = root / "train.jsonl"
            audit = root / "tail_audit.json"
            output_train = root / "out/train.jsonl"
            manifest = root / "out/manifest.json"
            write_jsonl(input_train, [{"id": "drop-a"}, {"id": "drop-b"}])
            write_json(
                audit,
                {
                    "severity": "fail",
                    "path": str(input_train),
                    "metrics": {"answer_tail_risk_rows": 2},
                    "risk_rows": [{"id": "drop-a", "answer_tail_risk": True}],
                },
            )

            rc = filt.main(
                [
                    "--input-train",
                    str(input_train),
                    "--tail-budget-audit",
                    str(audit),
                    "--output-train",
                    str(output_train),
                    "--manifest",
                    str(manifest),
                ]
            )

            self.assertEqual(rc, 1)
            self.assertFalse(output_train.exists())
            self.assertEqual(json.loads(manifest.read_text())["severity"], "fail")
            self.assertEqual(json.loads(manifest.read_text())["reason"], "tail_audit_risk_rows_truncated")

    def test_refuses_to_overwrite_input_train(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            input_train = root / "train.jsonl"
            audit = root / "tail_audit.json"
            manifest = root / "manifest.json"
            write_jsonl(input_train, [{"id": "keep-a"}])
            write_json(audit, {"severity": "pass", "metrics": {"answer_tail_risk_rows": 0}, "risk_rows": []})

            rc = filt.main(
                [
                    "--input-train",
                    str(input_train),
                    "--tail-budget-audit",
                    str(audit),
                    "--output-train",
                    str(input_train),
                    "--manifest",
                    str(manifest),
                ]
            )

            self.assertEqual(rc, 1)
            self.assertIn("refuses_to_overwrite_input", json.loads(manifest.read_text())["reason"])


if __name__ == "__main__":
    unittest.main()
