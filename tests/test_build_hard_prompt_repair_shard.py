import json
import tempfile
import unittest
from pathlib import Path

from scripts import build_hard_prompt_repair_shard as builder
from scripts import semantic_gate_audit


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def registry() -> dict:
    return {
        "sources": [
            {
                "source_id": "distill_tutor/internal_hard_prompt_repairs",
                "hard_status": "train",
                "allowed_modes": {"derived_task": True, "direct_sft": False},
                "required_gates": [
                    "semantic_quality",
                    "distribution_balance",
                    "benchmark_leakage",
                    "synthetic_provenance",
                ],
            }
        ]
    }


class BuildHardPromptRepairShardTests(unittest.TestCase):
    def test_builds_adjacent_repairs_without_copying_hard_prompts(self):
        hard_prompts = [
            {
                "id": "fin01",
                "pillar": "finance-reasoning",
                "prompt": "In an LBO, walk through why a deal can post a 3.0x MOIC yet only a 15% IRR. Quantify with a concrete 5-year hold example.",
            },
            {
                "id": "mix02",
                "pillar": "finance+viz",
                "prompt": "Explain Sharpe vs Sortino vs Calmar, then design one visualization that lets an allocator compare 20 funds on all three without overwhelming them.",
            },
        ]

        rows = builder.build_rows(hard_prompts)

        self.assertEqual(len(rows), 5)
        hard_prompt_texts = {row["prompt"] for row in hard_prompts}
        user_texts = [builder.user_prompt(row) for row in rows]
        self.assertTrue(all(text not in hard_prompt_texts for text in user_texts))
        self.assertTrue(all(row["source_id"] == "distill_tutor/internal_hard_prompt_repairs" for row in rows))
        buckets = {row["curriculum"]["distribution_bucket"] for row in rows}
        self.assertEqual(
            buckets,
            {
                "moic_irr_premise_check",
                "rates_derivatives_hedge_selection",
                "risk_metric_visualization_selection",
                "coverage_ratio_scrollytelling_completeness",
                "credit_migration_sankey_completion",
            },
        )

    def test_rows_pass_semantic_gate(self):
        rows = builder.build_rows([])

        report = semantic_gate_audit.audit_rows(rows, registry(), default_mode="derived_task", max_seq_length=1152)

        self.assertEqual(report["severity"], "pass")
        self.assertEqual(report["rows"], 5)

    def test_builds_complete_sankey_repair_for_viz04_failure_mode(self):
        hard_prompts = [
            {
                "id": "viz04",
                "pillar": "finance-dataviz",
                "prompt": "A held-out native prompt about credit migration flows.",
            }
        ]

        rows = builder.build_rows(hard_prompts)

        row = next(row for row in rows if row["id"] == "hardrepair_credit_migration_sankey_complete_001")
        user = builder.user_prompt(row)
        assistant = row["messages"][-1]["content"]
        self.assertNotEqual(user, hard_prompts[0]["prompt"])
        self.assertIn("d3.sankey", assistant)
        self.assertIn("```js", assistant)
        self.assertEqual(assistant.count("```") % 2, 0)
        self.assertTrue(assistant.rstrip().endswith("."))
        self.assertEqual(
            row["metadata"]["synthetic_provenance"]["informed_by_hard_prompt_ids"],
            ["viz04"],
        )
        self.assertEqual(
            row["validation"]["deterministic_checks"][0]["name"],
            "sankey_answer_complete_code_fence_closed",
        )

    def test_cli_writes_shard_and_report(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            hard = root / "hard.jsonl"
            shard = root / "repair.jsonl"
            report = root / "report.json"
            write_jsonl(hard, [{"id": "fin01", "pillar": "finance", "prompt": "Held out prompt."}])

            rc = builder.main(["--hard-prompts", str(hard), "--output", str(shard), "--report-json", str(report)])

            self.assertEqual(rc, 0)
            self.assertEqual(len(shard.read_text().splitlines()), 5)
            payload = json.loads(report.read_text())
            self.assertEqual(payload["rows"], 5)
            self.assertEqual(payload["source_id"], "distill_tutor/internal_hard_prompt_repairs")


if __name__ == "__main__":
    unittest.main()
