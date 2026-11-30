import json
import tempfile
import unittest
from pathlib import Path


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


class WorkstationAlignmentAuditTests(unittest.TestCase):
    def test_report_marks_completed_foundation_and_missing_workstation_pieces(self):
        from scripts import workstation_alignment_audit

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            guidance = root / "guidance.md"
            guidance.write_text("# Master spec\n## 8. Data lake design\n## 11. Concrete build sequence\n")
            write_json(
                root / "data/governance/source_registry.json",
                {
                    "sources": [
                        {"source_id": "macrolens/MacroLens", "hard_status": "train"},
                        {"source_id": "FinWorkBench/Finch", "hard_status": "eval_only"},
                        {"source_id": "Jackrong/Claude-opus-4.7-TraceInversion-5000x", "hard_status": "reject"},
                    ]
                },
            )
            write_json(
                root / "reports/data-lake-foundation-2026-06-01.json",
                {"severity": "pass", "missing_tables": [], "pit_missing_columns": {}, "source_registry_rows": 3},
            )
            write_json(
                root / "reports/local-hard-prompt-triad-modelspecific-report-2026-06-01.json",
                {
                    "verdict": "v2_best_operationally_dominates_local_baselines_but_needs_semantic_judging",
                    "metrics": {
                        "base": {"flagged_jobs": 23},
                        "v1": {"flagged_jobs": 29},
                        "v2_best": {"flagged_jobs": 1},
                    },
                },
            )
            (root / "adapters_v2_clean_continue_from_0100").mkdir(parents=True)
            (root / "adapters_v2_clean_continue_from_0100/0000200_adapters.safetensors").write_text("adapter")

            report = workstation_alignment_audit.build_alignment_report(root, guidance)
            phases = {phase["id"]: phase for phase in report["phases"]}

            self.assertEqual(report["severity"], "warn")
            self.assertEqual(phases["phase0_governance"]["status"], "complete")
            self.assertEqual(phases["data_lake_foundation"]["status"], "complete")
            self.assertEqual(phases["local_lora_checkpoint_lane"]["status"], "partial")
            self.assertEqual(phases["multi_model_runtime_stack"]["status"], "missing")
            self.assertIn("Qwen3.6-35B-A3B", phases["multi_model_runtime_stack"]["missing_capabilities"])
            self.assertEqual(report["next_decision"], "build_workstation_baselines_before_more_long_training")
            self.assertTrue(any("baseline" in action["action"] for action in report["next_actions"]))

    def test_cli_writes_json_and_html_report(self):
        from scripts import workstation_alignment_audit

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            guidance = root / "guidance.md"
            out_json = root / "alignment.json"
            out_html = root / "alignment.html"
            guidance.write_text("# Master spec\n## 11. Concrete build sequence\n")
            write_json(root / "data/governance/source_registry.json", {"sources": []})

            rc = workstation_alignment_audit.main(
                [
                    "--root",
                    str(root),
                    "--guidance",
                    str(guidance),
                    "--output-json",
                    str(out_json),
                    "--output-html",
                    str(out_html),
                ]
            )

            self.assertEqual(rc, 0)
            payload = json.loads(out_json.read_text())
            self.assertIn("guidance", payload)
            self.assertIn("phases", payload)
            html = out_html.read_text()
            self.assertIn("Workstation Alignment Audit", html)
            self.assertIn("report-data", html)

    def test_retrieval_phase_is_partial_when_first_recall_gate_exists(self):
        from scripts import workstation_alignment_audit

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            guidance = root / "guidance.md"
            guidance.write_text("# Master spec\n## 11. Concrete build sequence\n")
            write_json(root / "data/retrieval/local-evidence-manifest-2026-06-01.json", {"document_count": 2, "query_count": 2})
            write_json(
                root / "reports/retrieval-recall-gate-2026-06-01.json",
                {"severity": "pass", "metrics": {"recall_at_10": 1.0}, "document_count": 2, "query_count": 2},
            )
            write_json(root / "data/retrieval/bm25-index-2026-06-01.json", {"doc_count": 2})
            write_json(
                root / "reports/retrieval-bm25-citation-gate-2026-06-01.json",
                {
                    "severity": "warn",
                    "bm25": {"metrics": {"recall_at_10": 0.98, "mrr": 0.7}},
                    "citation_precision": {"metrics": {"citation_precision": 1.0, "gold_citation_coverage": 0.5}},
                },
            )
            (root / "scripts").mkdir()
            (root / "scripts/retrieval_manifest.py").write_text("# script\n")
            (root / "scripts/retrieval_bm25_gate.py").write_text("# script\n")

            phase = workstation_alignment_audit.audit_retrieval_stack(root)

            self.assertEqual(phase["status"], "partial")
            self.assertEqual(phase["metrics"]["first_recall_gate"], "pass")
            self.assertEqual(phase["metrics"]["bm25_gate"], "warn")
            self.assertEqual(phase["metrics"]["bm25_recall_at_10"], 0.98)
            self.assertEqual(phase["metrics"]["citation_precision"], 1.0)
            self.assertEqual(phase["metrics"]["gold_citation_coverage"], 0.5)
            self.assertIn("embedding/reranker production index", phase["missing_capabilities"])

    def test_retrieval_phase_prefers_cited_bm25_gate_when_available(self):
        from scripts import workstation_alignment_audit

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_json(
                root / "reports/retrieval-bm25-citation-gate-2026-06-01.json",
                {
                    "severity": "warn",
                    "bm25": {"metrics": {"recall_at_10": 0.98, "mrr": 0.7}},
                    "citation_precision": {"metrics": {"citation_precision": 1.0, "gold_citation_coverage": 0.18}},
                },
            )
            write_json(
                root / "reports/retrieval-bm25-citation-gate-cited-2026-06-01.json",
                {
                    "severity": "pass",
                    "bm25": {"metrics": {"recall_at_10": 0.981818, "mrr": 0.693116}},
                    "citation_precision": {"metrics": {"citation_precision": 1.0, "gold_citation_coverage": 1.0}},
                },
            )
            (root / "scripts").mkdir()
            (root / "scripts/retrieval_bm25_gate.py").write_text("# script\n")

            phase = workstation_alignment_audit.audit_retrieval_stack(root)

            self.assertEqual(phase["metrics"]["bm25_gate"], "pass")
            self.assertEqual(phase["metrics"]["bm25_report"], "retrieval-bm25-citation-gate-cited-2026-06-01.json")
            self.assertEqual(phase["metrics"]["gold_citation_coverage"], 1.0)

    def test_retrieval_phase_uses_official_filing_gate_when_available(self):
        from scripts import workstation_alignment_audit

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "scripts").mkdir()
            (root / "scripts/retrieval_bm25_gate.py").write_text("# script\n")
            (root / "scripts/official_filing_retrieval_gate.py").write_text("# script\n")
            write_json(
                root / "reports/retrieval-bm25-citation-gate-cited-2026-06-01.json",
                {
                    "severity": "pass",
                    "bm25": {"metrics": {"recall_at_10": 0.981818, "mrr": 0.693116}},
                    "citation_precision": {"metrics": {"citation_precision": 1.0, "gold_citation_coverage": 1.0}},
                },
            )
            write_json(
                root / "reports/official-filing-retrieval-gate-2026-06-01.json",
                {
                    "severity": "pass",
                    "metrics": {
                        "eligible_query_count": 3,
                        "recall_at_10": 1.0,
                        "mrr": 1.0,
                        "visual_qrel_count": 3,
                        "content_type_counts": {"Table": 2, "Text": 3},
                    },
                },
            )
            write_json(root / "data/retrieval/official-filing-exact-index-2026-06-01.json", {"page_count": 26})

            phase = workstation_alignment_audit.audit_retrieval_stack(root)

            self.assertEqual(phase["status"], "partial")
            self.assertEqual(phase["metrics"]["official_filing_gate"], "pass")
            self.assertEqual(phase["metrics"]["official_filing_recall_at_10"], 1.0)
            self.assertEqual(phase["metrics"]["visual_qrel_count"], 3)
            self.assertNotIn("visual-document retrieval eval", phase["missing_capabilities"])
            self.assertNotIn("BM25 exact-term retrieval over official filings", phase["missing_capabilities"])
            self.assertIn("embedding/reranker production index", phase["missing_capabilities"])

    def test_api_judge_phase_is_partial_for_dry_run_plan(self):
        from scripts import workstation_alignment_audit

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "scripts").mkdir()
            (root / "scripts/api_judge_hard_prompts.py").write_text("# script\n")
            (root / "reports").mkdir()
            (root / "reports/api-judge-hard-prompts-v2-vs-baselines-2026-06-01.jsonl").write_text(
                json.dumps({"status": "planned", "prompt_id": "fin01"}) + "\n"
            )
            write_json(
                root / "reports/api-judge-hard-prompts-v2-vs-baselines-2026-06-01.json",
                {"status": "dry_run", "severity": "pass", "planned_jobs": 2, "estimated_total_cost_usd": 0.5},
            )
            (root / "cost_ledger_eval.jsonl").write_text("")

            phase = workstation_alignment_audit.audit_api_judge_lane(root)

            self.assertEqual(phase["status"], "partial")
            self.assertEqual(phase["metrics"]["dry_run_status"], "pass")
            self.assertEqual(phase["metrics"]["planned_jobs"], 2)
            self.assertIn("actual judged rows", phase["missing_capabilities"])

    def test_lora_lane_records_broad_workstation_smoke_suite(self):
        from scripts import workstation_alignment_audit

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "adapters_v2_clean_continue_from_0100").mkdir(parents=True)
            (root / "adapters_v2_clean_continue_from_0100/0000200_adapters.safetensors").write_text("adapter")
            write_json(
                root / "reports/local-hard-prompt-triad-modelspecific-report-2026-06-01.json",
                {
                    "verdict": "v2_best_operationally_dominates_local_baselines_but_needs_semantic_judging",
                    "metrics": {"v2_best": {"flagged_jobs": 1}},
                },
            )
            write_json(
                root / "reports/workstation-smoke-suite-2026-06-01.json",
                {
                    "severity": "pass",
                    "metrics": {
                        "task_count": 250,
                        "family_count": 10,
                        "tasks_per_family": 25,
                    },
                },
            )
            (root / "eval").mkdir()
            (root / "eval/workstation_smoke_suite.jsonl").write_text(
                "".join(json.dumps({"id": f"ws_{i:03d}"}) + "\n" for i in range(250))
            )

            phase = workstation_alignment_audit.audit_lora_lane(root)

            self.assertEqual(phase["status"], "partial")
            self.assertEqual(phase["metrics"]["workstation_smoke_suite_status"], "pass")
            self.assertEqual(phase["metrics"]["workstation_smoke_task_count"], 250)
            self.assertNotIn("broad workstation smoke suite", phase["missing_capabilities"])

    def test_next_actions_keep_partial_api_judging_visible(self):
        from scripts import workstation_alignment_audit

        phases = [
            {"id": "multi_model_runtime_stack", "status": "complete"},
            {"id": "retrieval_and_rag_stack", "status": "complete"},
            {"id": "deliverable_tool_validators", "status": "complete"},
            {"id": "visualization_curriculum", "status": "complete"},
            {"id": "bounded_api_judging", "status": "partial"},
        ]

        actions = workstation_alignment_audit.build_next_actions(phases)

        self.assertTrue(any("API judge" in action["action"] for action in actions))

    def test_visualization_curriculum_is_complete_when_canon_report_passes(self):
        from scripts import workstation_alignment_audit

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "data/viz_canon").mkdir(parents=True)
            (root / "data/viz_canon/canon.json").write_text("[]\n")
            (root / "data/viz_canon/training_tasks.jsonl").write_text("{}\n")
            (root / "scripts").mkdir()
            (root / "scripts/build_viz_canon.py").write_text("# script\n")
            write_json(
                root / "reports/viz-canon-2026-06-01.json",
                {
                    "severity": "pass",
                    "metrics": {
                        "entry_count": 12,
                        "training_task_count": 12,
                        "missing_required_domains": [],
                        "entries_missing_good_bad_examples": [],
                        "entries_missing_d3_hooks": [],
                        "entries_missing_accessibility": [],
                    },
                },
            )

            phase = workstation_alignment_audit.audit_visualization_curriculum(root)

            self.assertEqual(phase["status"], "complete")
            self.assertEqual(phase["metrics"]["entry_count"], 12)
            self.assertEqual(phase["missing_capabilities"], [])

    def test_next_actions_keep_missing_visualization_curriculum_visible(self):
        from scripts import workstation_alignment_audit

        phases = [
            {"id": "multi_model_runtime_stack", "status": "complete"},
            {"id": "retrieval_and_rag_stack", "status": "complete"},
            {"id": "deliverable_tool_validators", "status": "complete"},
            {"id": "visualization_curriculum", "status": "missing"},
            {"id": "bounded_api_judging", "status": "complete"},
        ]

        actions = workstation_alignment_audit.build_next_actions(phases)

        self.assertTrue(any("visualization canon" in action["action"] for action in actions))

    def test_deliverable_validators_require_passing_report(self):
        from scripts import workstation_alignment_audit

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            script_paths = [
                "scripts/excel_validator.py",
                "scripts/pptx_validator.py",
                "scripts/docx_pdf_validator.py",
                "scripts/d3_renderer.py",
                "scripts/code_sandbox.py",
            ]
            for rel_path in script_paths:
                path = root / rel_path
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("# script\n")

            phase_without_report = workstation_alignment_audit.audit_tool_validators(root)
            self.assertEqual(phase_without_report["status"], "partial")
            self.assertIn("passing deliverable validator suite report", phase_without_report["missing_capabilities"])

            write_json(
                root / "reports/deliverable-validators-2026-06-01.json",
                {
                    "severity": "pass",
                    "metrics": {"validator_count": 5, "passing_validators": 5},
                    "validators": [
                        {"id": "excel_validator", "severity": "pass"},
                        {"id": "pptx_validator", "severity": "pass"},
                        {"id": "docx_pdf_validator", "severity": "pass"},
                        {"id": "d3_renderer", "severity": "pass"},
                        {"id": "code_sandbox", "severity": "pass"},
                    ],
                },
            )
            (root / "reports/deliverable-validators-2026-06-01.html").write_text("<script id='report-data'></script>")

            phase_with_report = workstation_alignment_audit.audit_tool_validators(root)
            self.assertEqual(phase_with_report["status"], "complete")
            self.assertEqual(phase_with_report["metrics"]["report_severity"], "pass")
            self.assertEqual(phase_with_report["missing_capabilities"], [])


if __name__ == "__main__":
    unittest.main()
