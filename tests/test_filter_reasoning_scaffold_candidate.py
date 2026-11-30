import json
import tempfile
import unittest
from pathlib import Path


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class FilterReasoningScaffoldCandidateTests(unittest.TestCase):
    def test_filters_short_reasoning_rows_and_preserves_approved_direct_answers(self):
        from scripts import filter_reasoning_scaffold_candidate as filt

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            input_train = root / "v2_7/train.jsonl"
            audit = root / "reasoning.json"
            output_train = root / "v2_8/train.jsonl"
            manifest = root / "v2_8/manifest.json"
            write_jsonl(
                input_train,
                [
                    {"id": "keep-reasoned", "source": "base"},
                    {"id": "drop-thin", "source": "finance-reasoning-synthetic"},
                    {"id": "keep-direct", "source": "local_workstation_canary_adjacent_repairs"},
                ],
            )
            write_json(
                audit,
                {
                    "severity": "warn",
                    "metrics": {
                        "short_reasoning_rows": 1,
                        "missing_think_rows": 1,
                    },
                    "short_reasoning_rows": [
                        {"id": "drop-thin", "source": "finance-reasoning-synthetic", "reasoning_words": 0}
                    ],
                    "missing_think_rows": [
                        {
                            "id": "keep-direct",
                            "source": "local_workstation_canary_adjacent_repairs",
                            "answer_words": 80,
                        }
                    ],
                },
            )

            rc = filt.main(
                [
                    "--input-train",
                    str(input_train),
                    "--reasoning-audit",
                    str(audit),
                    "--approved-missing-think-source",
                    "local_workstation_canary_adjacent_repairs",
                    "--output-train",
                    str(output_train),
                    "--manifest",
                    str(manifest),
                ]
            )

            self.assertEqual(rc, 0)
            output_rows = [json.loads(line) for line in output_train.read_text().splitlines()]
            self.assertEqual([row["id"] for row in output_rows], ["keep-reasoned", "keep-direct"])
            payload = json.loads(manifest.read_text())
            self.assertEqual(payload["severity"], "pass")
            self.assertEqual(payload["removed_ids"], ["drop-thin"])
            self.assertEqual(payload["approved_missing_think_ids"], ["keep-direct"])

    def test_refuses_unapproved_missing_think_rows(self):
        from scripts import filter_reasoning_scaffold_candidate as filt

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            input_train = root / "train.jsonl"
            audit = root / "reasoning.json"
            output_train = root / "out/train.jsonl"
            manifest = root / "out/manifest.json"
            write_jsonl(input_train, [{"id": "missing", "source": "unknown"}])
            write_json(
                audit,
                {
                    "severity": "warn",
                    "metrics": {"short_reasoning_rows": 0, "missing_think_rows": 1},
                    "short_reasoning_rows": [],
                    "missing_think_rows": [{"id": "missing", "source": "unknown"}],
                },
            )

            rc = filt.main(
                [
                    "--input-train",
                    str(input_train),
                    "--reasoning-audit",
                    str(audit),
                    "--approved-missing-think-source",
                    "local_workstation_canary_adjacent_repairs",
                    "--output-train",
                    str(output_train),
                    "--manifest",
                    str(manifest),
                ]
            )

            self.assertEqual(rc, 1)
            self.assertFalse(output_train.exists())
            payload = json.loads(manifest.read_text())
            self.assertEqual(payload["reason"], "unapproved_missing_think_rows")
            self.assertEqual(payload["unapproved_missing_think_ids"], ["missing"])

    def test_refuses_truncated_reasoning_audit_samples(self):
        from scripts import filter_reasoning_scaffold_candidate as filt

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            input_train = root / "train.jsonl"
            audit = root / "reasoning.json"
            output_train = root / "out/train.jsonl"
            manifest = root / "out/manifest.json"
            write_jsonl(input_train, [{"id": "drop-a"}, {"id": "drop-b"}])
            write_json(
                audit,
                {
                    "severity": "warn",
                    "metrics": {"short_reasoning_rows": 2, "missing_think_rows": 0},
                    "short_reasoning_rows": [{"id": "drop-a"}],
                    "missing_think_rows": [],
                },
            )

            rc = filt.main(
                [
                    "--input-train",
                    str(input_train),
                    "--reasoning-audit",
                    str(audit),
                    "--output-train",
                    str(output_train),
                    "--manifest",
                    str(manifest),
                ]
            )

            self.assertEqual(rc, 1)
            self.assertFalse(output_train.exists())
            self.assertEqual(json.loads(manifest.read_text())["reason"], "reasoning_audit_short_rows_truncated")

    def test_refuses_to_overwrite_input_train(self):
        from scripts import filter_reasoning_scaffold_candidate as filt

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            input_train = root / "train.jsonl"
            audit = root / "reasoning.json"
            manifest = root / "manifest.json"
            write_jsonl(input_train, [{"id": "keep"}])
            write_json(audit, {"severity": "pass", "metrics": {"short_reasoning_rows": 0, "missing_think_rows": 0}})

            rc = filt.main(
                [
                    "--input-train",
                    str(input_train),
                    "--reasoning-audit",
                    str(audit),
                    "--output-train",
                    str(input_train),
                    "--manifest",
                    str(manifest),
                ]
            )

            self.assertEqual(rc, 1)
            self.assertEqual(json.loads(manifest.read_text())["reason"], "refuses_to_overwrite_input_train")


if __name__ == "__main__":
    unittest.main()
