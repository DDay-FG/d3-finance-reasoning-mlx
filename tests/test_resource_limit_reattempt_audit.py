import json
import tempfile
import unittest
from pathlib import Path

from scripts import resource_limit_reattempt_audit as audit


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\n")


class ResourceLimitReattemptAuditTests(unittest.TestCase):
    def test_holds_old_ceilings_when_system_is_noisy_even_if_candidate_data_passes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rollup = root / "rollup.json"
            readiness = root / "readiness.json"
            post_smoke = root / "post-smoke.json"
            tail = root / "tail.json"
            reasoning = root / "reasoning.json"
            train_gate = root / "training.json"
            resource_log = root / "resource.log"

            write_json(
                rollup,
                {
                    "decision": "hold_mlx",
                    "blockers": [{"process_key": "macos-mcp", "latest_cpu": 43.4, "max_cpu": 48.6}],
                    "latest": {"severity": "warn", "training_processes": []},
                },
            )
            write_json(
                readiness,
                {"decision": "hold_for_clean_system", "actions": {"attached_smoke_allowed": False}},
            )
            write_json(
                post_smoke,
                {
                    "decision": "hold_for_smoke_completion",
                    "actions": {"local_validation_allowed": False, "local_generation_allowed": False},
                },
            )
            write_json(tail, {"severity": "pass", "metrics": {"max_token_length": 1152, "over_max_seq_rows": 0, "answer_tail_risk_rows": 0}})
            write_json(reasoning, {"severity": "pass", "metrics": {"missing_think_rows": 0, "short_reasoning_rows": 0}})
            write_json(train_gate, {"decision": "hold_training_and_api", "actions": {"training_allowed": False, "api_judging_allowed": False}})
            resource_log.write_text("RuntimeError: [metal::malloc] Resource limit (499000) exceeded.\n")

            report = audit.build_report(
                contention_rollup=rollup,
                smoke_readiness=readiness,
                post_smoke_gate=post_smoke,
                tail_budget_audit=tail,
                reasoning_audit=reasoning,
                training_decision=train_gate,
                resource_logs=[resource_log],
            )

            self.assertEqual(report["decision"], "hold_all_reattempts_for_clean_window")
            self.assertFalse(report["actions"]["reattempt_64_layers_allowed"])
            self.assertFalse(report["actions"]["raise_sequence_length_allowed"])
            self.assertFalse(report["actions"]["bounded_32_layer_smoke_allowed"])
            self.assertEqual(report["limits"]["sequence_length_1152"]["status"], "keep_ceiling")
            self.assertEqual(report["limits"]["num_layers_64"]["status"], "do_not_reattempt")
            self.assertEqual(report["limits"]["num_layers_32"]["status"], "hold_for_clean_window")
            self.assertEqual(report["resource_limit_events"], 1)
            self.assertIn("macos-mcp", report["blockers"][0])

    def test_allows_only_bounded_32_smoke_when_readiness_is_clean(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rollup = root / "rollup.json"
            readiness = root / "readiness.json"
            post_smoke = root / "post-smoke.json"
            tail = root / "tail.json"
            reasoning = root / "reasoning.json"
            train_gate = root / "training.json"

            write_json(rollup, {"decision": "resume_mlx", "blockers": [], "latest": {"severity": "pass", "training_processes": []}})
            write_json(readiness, {"decision": "attached_smoke_ready", "actions": {"attached_smoke_allowed": True}})
            write_json(post_smoke, {"decision": "hold_for_smoke_completion", "actions": {"local_validation_allowed": False}})
            write_json(tail, {"severity": "pass", "metrics": {"max_token_length": 1152, "over_max_seq_rows": 0, "answer_tail_risk_rows": 0}})
            write_json(reasoning, {"severity": "pass", "metrics": {"missing_think_rows": 0, "short_reasoning_rows": 0}})
            write_json(train_gate, {"decision": "hold_training_and_api", "actions": {"training_allowed": False, "api_judging_allowed": False}})

            report = audit.build_report(
                contention_rollup=rollup,
                smoke_readiness=readiness,
                post_smoke_gate=post_smoke,
                tail_budget_audit=tail,
                reasoning_audit=reasoning,
                training_decision=train_gate,
                resource_logs=[],
            )

            self.assertEqual(report["decision"], "reattempt_bounded_32_layer_smoke_only")
            self.assertTrue(report["actions"]["bounded_32_layer_smoke_allowed"])
            self.assertFalse(report["actions"]["reattempt_64_layers_allowed"])
            self.assertFalse(report["actions"]["raise_sequence_length_allowed"])
            self.assertEqual(report["limits"]["num_layers_32"]["status"], "reattempt_bounded_smoke")

    def test_cli_writes_json_and_html_report_data(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            paths = {
                "rollup": root / "rollup.json",
                "readiness": root / "readiness.json",
                "post": root / "post.json",
                "tail": root / "tail.json",
                "reasoning": root / "reasoning.json",
                "training": root / "training.json",
                "out_json": root / "report.json",
                "out_html": root / "report.html",
            }
            write_json(paths["rollup"], {"decision": "resume_mlx", "blockers": [], "latest": {"severity": "pass", "training_processes": []}})
            write_json(paths["readiness"], {"decision": "attached_smoke_ready", "actions": {"attached_smoke_allowed": True}})
            write_json(paths["post"], {"decision": "hold_for_smoke_completion", "actions": {}})
            write_json(paths["tail"], {"severity": "pass", "metrics": {"max_token_length": 1152, "over_max_seq_rows": 0, "answer_tail_risk_rows": 0}})
            write_json(paths["reasoning"], {"severity": "pass", "metrics": {"missing_think_rows": 0, "short_reasoning_rows": 0}})
            write_json(paths["training"], {"decision": "hold_training_and_api", "actions": {"training_allowed": False}})

            rc = audit.main(
                [
                    "--contention-rollup",
                    str(paths["rollup"]),
                    "--smoke-readiness",
                    str(paths["readiness"]),
                    "--post-smoke-gate",
                    str(paths["post"]),
                    "--tail-budget-audit",
                    str(paths["tail"]),
                    "--reasoning-audit",
                    str(paths["reasoning"]),
                    "--training-decision",
                    str(paths["training"]),
                    "--output-json",
                    str(paths["out_json"]),
                    "--output-html",
                    str(paths["out_html"]),
                ]
            )

            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(paths["out_json"].read_text())["decision"], "reattempt_bounded_32_layer_smoke_only")
            self.assertIn('id="report-data"', paths["out_html"].read_text())


if __name__ == "__main__":
    unittest.main()
