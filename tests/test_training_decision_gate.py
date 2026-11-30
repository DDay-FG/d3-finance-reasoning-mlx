import json
import tempfile
import unittest
from pathlib import Path

from scripts import training_decision_gate as gate


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class TrainingDecisionGateTests(unittest.TestCase):
    def test_holds_training_and_rejects_legacy_path_from_current_gates(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            canary = root / "canary.json"
            resume = root / "resume.json"
            adversarial = root / "adversarial.json"
            clean = root / "clean.json"
            candidate = root / "candidate.json"
            legacy = root / "legacy.json"
            v1 = root / "v1.jsonl"
            v2 = root / "v2.jsonl"

            write_json(canary, {"status": "incomplete", "completed_jobs": 3, "missing_jobs": 7})
            write_json(resume, {"decision": "hold_mlx", "required_consecutive_safe": 2, "consecutive_safe_plans": 0})
            write_json(adversarial, {"decision": "hold_and_collect_more_evidence", "training_merge_allowed": False})
            write_json(clean, {"severity": "pass", "splits": {"train": {"rows": 1080}}, "overlaps": {"train__heldout_test": {"prompt_overlap": 0}}})
            write_json(candidate, {"severity": "pass", "splits": {"train": {"rows": 1139}}, "overlaps": {"train__heldout_test": {"prompt_overlap": 0}}})
            write_json(legacy, {"severity": "fail", "splits": {"train": {"placeholder_answers": 1, "unbalanced_code_fences": 2, "tail_trim_answer_changed": 16}}})
            write_jsonl(v1, [{"checkpoint": "0000600_adapters.safetensors", "label": "0000600", "test_loss": 1.128}])
            write_jsonl(
                v2,
                [
                    {"checkpoint": "0000100_adapters.safetensors", "label": "0000100", "test_loss": 1.426},
                    {"checkpoint": "0000200_adapters.safetensors", "label": "0000200", "test_loss": 1.305},
                ],
            )

            report = gate.build_report(
                canary_analysis=canary,
                resume_gate=resume,
                adversarial_audit=adversarial,
                clean_data_audit=clean,
                candidate_data_audit=candidate,
                legacy_data_audit=legacy,
                v1_selector_loss=v1,
                v2_selector_losses=[v2],
            )

            self.assertEqual(report["decision"], "hold_training_and_api")
            self.assertFalse(report["actions"]["api_judging_allowed"])
            self.assertFalse(report["actions"]["training_allowed"])
            self.assertEqual(report["data_policy"]["clean_data_status"], "eligible")
            self.assertEqual(report["data_policy"]["candidate_data_status"], "eligible_pending_canary")
            self.assertEqual(report["data_policy"]["legacy_data_status"], "rejected")
            self.assertEqual(report["selector"]["v1_best_loss"], 1.128)
            self.assertEqual(report["selector"]["v2_best_loss"], 1.305)
            self.assertEqual(report["selector"]["promotion_status"], "do_not_promote")
            self.assertIn("complete the remaining local canary jobs", report["next_steps"][0])

    def test_allows_training_review_only_after_complete_canary_and_passing_gates(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            canary = root / "canary.json"
            resume = root / "resume.json"
            adversarial = root / "adversarial.json"
            clean = root / "clean.json"
            candidate = root / "candidate.json"
            legacy = root / "legacy.json"
            v1 = root / "v1.jsonl"
            v2 = root / "v2.jsonl"

            write_json(canary, {"status": "complete", "completed_jobs": 30, "missing_jobs": 0})
            write_json(resume, {"decision": "execute_canary_allowed", "consecutive_safe_plans": 2})
            write_json(adversarial, {"decision": "evidence_ready", "training_merge_allowed": True})
            write_json(clean, {"severity": "pass", "splits": {"train": {"rows": 1080}}, "overlaps": {}})
            write_json(candidate, {"severity": "pass", "splits": {"train": {"rows": 1139}}, "overlaps": {}})
            write_json(legacy, {"severity": "fail", "splits": {"train": {"placeholder_answers": 1}}})
            write_jsonl(v1, [{"checkpoint": "v1.safetensors", "test_loss": 1.2}])
            write_jsonl(v2, [{"checkpoint": "v2.safetensors", "test_loss": 1.1}])

            report = gate.build_report(
                canary_analysis=canary,
                resume_gate=resume,
                adversarial_audit=adversarial,
                clean_data_audit=clean,
                candidate_data_audit=candidate,
                legacy_data_audit=legacy,
                v1_selector_loss=v1,
                v2_selector_losses=[v2],
            )

            self.assertEqual(report["decision"], "review_training_or_fusion_candidate")
            self.assertTrue(report["actions"]["training_allowed"])
            self.assertTrue(report["actions"]["api_judging_allowed"])
            self.assertEqual(report["selector"]["promotion_status"], "v2_beats_v1_selector")

    def test_eval_prompt_leakage_failure_blocks_training_review(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            canary = root / "canary.json"
            resume = root / "resume.json"
            adversarial = root / "adversarial.json"
            clean = root / "clean.json"
            candidate = root / "candidate.json"
            legacy = root / "legacy.json"
            leakage = root / "leakage.json"
            v1 = root / "v1.jsonl"
            v2 = root / "v2.jsonl"

            write_json(canary, {"status": "complete", "completed_jobs": 30, "missing_jobs": 0})
            write_json(resume, {"decision": "execute_canary_allowed", "consecutive_safe_plans": 2})
            write_json(adversarial, {"decision": "evidence_ready", "training_merge_allowed": True})
            write_json(clean, {"severity": "pass", "splits": {"train": {"rows": 1080}}, "overlaps": {}})
            write_json(candidate, {"severity": "pass", "splits": {"train": {"rows": 1139}}, "overlaps": {}})
            write_json(legacy, {"severity": "fail", "splits": {"train": {"placeholder_answers": 1}}})
            write_json(leakage, {"severity": "fail", "metrics": {"exact_overlaps": 1, "near_overlaps": 0}})
            write_jsonl(v1, [{"checkpoint": "v1.safetensors", "test_loss": 1.2}])
            write_jsonl(v2, [{"checkpoint": "v2.safetensors", "test_loss": 1.1}])

            report = gate.build_report(
                canary_analysis=canary,
                resume_gate=resume,
                adversarial_audit=adversarial,
                clean_data_audit=clean,
                candidate_data_audit=candidate,
                legacy_data_audit=legacy,
                eval_leakage_audit=leakage,
                v1_selector_loss=v1,
                v2_selector_losses=[v2],
            )

            self.assertEqual(report["decision"], "hold_training_and_api")
            self.assertFalse(report["actions"]["training_allowed"])
            self.assertEqual(report["data_policy"]["eval_prompt_leakage_status"], "rejected")
            self.assertIn("eval prompt leakage audit is fail", report["blockers"])

    def test_smoke_readiness_hold_blocks_training_without_canary_resume_gate(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            canary = root / "canary.json"
            smoke = root / "smoke-readiness.json"
            adversarial = root / "adversarial.json"
            clean = root / "clean.json"
            candidate = root / "candidate.json"
            legacy = root / "legacy.json"
            v1 = root / "v1.jsonl"
            v2 = root / "v2.jsonl"

            write_json(canary, {"status": "complete", "completed_jobs": 10, "missing_jobs": 0})
            write_json(
                smoke,
                {
                    "decision": "hold_for_clean_system",
                    "actions": {"attached_smoke_allowed": False},
                    "blockers": ["system audit severity is warn"],
                },
            )
            write_json(adversarial, {"decision": "hold_and_collect_more_evidence", "training_merge_allowed": False})
            write_json(clean, {"severity": "pass", "splits": {"train": {"rows": 1080}}, "overlaps": {}})
            write_json(candidate, {"severity": "pass", "splits": {"train": {"rows": 1150}}, "overlaps": {}})
            write_json(legacy, {"severity": "fail", "splits": {"train": {"tail_trim_answer_changed": 16}}})
            write_jsonl(v1, [{"checkpoint": "v1.safetensors", "test_loss": 1.128}])
            write_jsonl(v2, [{"checkpoint": "v2.safetensors", "test_loss": 1.305}])

            report = gate.build_report(
                canary_analysis=canary,
                resume_gate=None,
                smoke_readiness=smoke,
                adversarial_audit=adversarial,
                clean_data_audit=clean,
                candidate_data_audit=candidate,
                legacy_data_audit=legacy,
                v1_selector_loss=v1,
                v2_selector_losses=[v2],
            )

            self.assertEqual(report["decision"], "hold_training_and_api")
            self.assertFalse(report["actions"]["training_allowed"])
            self.assertEqual(report["execution_gate"]["type"], "smoke_readiness")
            self.assertEqual(report["execution_gate"]["decision"], "hold_for_clean_system")
            self.assertIn("smoke readiness decision is hold_for_clean_system", report["blockers"])
            self.assertIn("rerun smoke readiness", report["next_steps"][0])


if __name__ == "__main__":
    unittest.main()
