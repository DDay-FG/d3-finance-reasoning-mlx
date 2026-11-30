import json
import tempfile
import unittest
from pathlib import Path

from scripts import merge_repair_shard as merge


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def chat_row(row_id: str, prompt: str, source: str = "legacy") -> dict:
    return {
        "id": row_id,
        "source": source,
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": "<think>ok</think>\nanswer"},
        ],
    }


def registry() -> dict:
    return {
        "sources": [
            {
                "source_id": "vidore/vidore_v3_finance_en",
                "hard_status": "train",
                "allowed_modes": {"derived_task": True},
                "required_gates": [
                    "semantic_quality",
                    "distribution_balance",
                    "benchmark_leakage",
                    "point_in_time",
                    "evidence_retention_1152",
                    "citation_span",
                    "synthetic_provenance",
                ],
            }
        ]
    }


def repair_row(row_id: str, prompt: str = "Compute whether 18.841 is more than half of 30.") -> dict:
    span_id = "vidore_doc_p1_repurchases"
    evidence = "The program was $30 billion. Aggregate purchase price of common stock repurchases was 18,841 million."
    return {
        "id": row_id,
        "source_id": "vidore/vidore_v3_finance_en",
        "use_mode": "derived_task",
        "messages": [
            {"role": "system", "content": "You are a finance tutor."},
            {"role": "user", "content": f"{prompt}\nEvidence span {span_id}:\n{evidence}"},
            {"role": "assistant", "content": f"<think>18.841 / 30 = 0.628.</think>\nYes. [[span:{span_id}]]"},
        ],
        "evidence": {"supporting_spans": [{"span_id": span_id, "text": evidence, "required": True}]},
        "metadata": {
            "as_of_date": "2025-05-27",
            "release_date": "2025-02-14",
            "available_at": "2025-02-14",
            "source_hash": "sha256:abc",
            "benchmark_leakage_checked": True,
            "native_benchmark_row": False,
            "synthetic_provenance": {"generator": "gretel", "method": "sdg", "allowed_for_training": True},
        },
        "validation": {
            "deterministic_checks": [{"name": "ratio", "passed": True}],
            "semantic_quality_passed": True,
        },
        "curriculum": {"pillar": "finance_document_reasoning", "distribution_bucket": "repurchase_math"},
    }


class MergeRepairShardTests(unittest.TestCase):
    def test_merge_requires_semantic_gate_pass_and_writes_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            base = root / "base.jsonl"
            repair = root / "repair.jsonl"
            registry_path = root / "registry.json"
            out = root / "candidate/train.jsonl"
            manifest = root / "candidate/manifest.json"
            write_jsonl(base, [chat_row("base-1", "Existing prompt")])
            write_jsonl(repair, [repair_row("repair-1")])
            write_json(registry_path, registry())

            rc = merge.main(
                [
                    "--base-train",
                    str(base),
                    "--repair-shard",
                    str(repair),
                    "--registry",
                    str(registry_path),
                    "--output-train",
                    str(out),
                    "--manifest",
                    str(manifest),
                ]
            )

            self.assertEqual(rc, 0)
            self.assertEqual(len(out.read_text().splitlines()), 2)
            payload = json.loads(manifest.read_text())
            self.assertEqual(payload["base_rows"], 1)
            self.assertEqual(payload["accepted_repair_rows"], 1)
            self.assertEqual(payload["semantic_gate"]["severity"], "pass")

    def test_merge_rejects_ungated_repair_rows(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            base = root / "base.jsonl"
            repair = root / "repair.jsonl"
            registry_path = root / "registry.json"
            out = root / "candidate/train.jsonl"
            manifest = root / "candidate/manifest.json"
            bad = repair_row("repair-bad")
            bad["validation"]["deterministic_checks"][0]["passed"] = False
            write_jsonl(base, [chat_row("base-1", "Existing prompt")])
            write_jsonl(repair, [bad])
            write_json(registry_path, registry())

            rc = merge.main(
                [
                    "--base-train",
                    str(base),
                    "--repair-shard",
                    str(repair),
                    "--registry",
                    str(registry_path),
                    "--output-train",
                    str(out),
                    "--manifest",
                    str(manifest),
                ]
            )

            self.assertEqual(rc, 1)
            self.assertFalse(out.exists())
            self.assertEqual(json.loads(manifest.read_text())["semantic_gate"]["severity"], "fail")

    def test_merge_drops_prompt_duplicates_against_base(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prompt = "Duplicate prompt"
            base = root / "base.jsonl"
            repair = root / "repair.jsonl"
            registry_path = root / "registry.json"
            out = root / "candidate/train.jsonl"
            manifest = root / "candidate/manifest.json"
            write_jsonl(base, [chat_row("base-1", prompt)])
            write_jsonl(repair, [repair_row("repair-1", prompt=prompt)])
            write_json(registry_path, registry())

            rc = merge.main(
                [
                    "--base-train",
                    str(base),
                    "--repair-shard",
                    str(repair),
                    "--registry",
                    str(registry_path),
                    "--output-train",
                    str(out),
                    "--manifest",
                    str(manifest),
                ]
            )

            self.assertEqual(rc, 0)
            self.assertEqual(len(out.read_text().splitlines()), 1)
            self.assertEqual(json.loads(manifest.read_text())["dropped_prompt_duplicates"], 1)

    def test_cli_accepts_multiple_repair_shards(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            base = root / "base.jsonl"
            repair_a = root / "repair_a.jsonl"
            repair_b = root / "repair_b.jsonl"
            registry_path = root / "registry.json"
            out = root / "candidate/train.jsonl"
            manifest = root / "candidate/manifest.json"
            write_jsonl(base, [chat_row("base-1", "Existing prompt")])
            write_jsonl(repair_a, [repair_row("repair-a", prompt="Prompt A")])
            write_jsonl(repair_b, [repair_row("repair-b", prompt="Prompt B")])
            write_json(registry_path, registry())

            rc = merge.main(
                [
                    "--base-train",
                    str(base),
                    "--repair-shard",
                    str(repair_a),
                    "--repair-shard",
                    str(repair_b),
                    "--registry",
                    str(registry_path),
                    "--output-train",
                    str(out),
                    "--manifest",
                    str(manifest),
                ]
            )

            self.assertEqual(rc, 0)
            self.assertEqual(len(out.read_text().splitlines()), 3)
            payload = json.loads(manifest.read_text())
            self.assertEqual(payload["input_repair_rows"], 2)
            self.assertEqual(payload["accepted_repair_rows"], 2)
            self.assertEqual(payload["inputs"]["repair_shards"], [str(repair_a), str(repair_b)])


if __name__ == "__main__":
    unittest.main()
