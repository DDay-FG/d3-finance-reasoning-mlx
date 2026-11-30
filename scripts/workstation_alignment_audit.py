#!/usr/bin/env python3
"""Audit current distill-tutor artifacts against the local finance-workstation strategy."""

from __future__ import annotations

import argparse
from collections import Counter
from html import escape
import json
import time
from pathlib import Path
from typing import Any


GUIDANCE_MARKERS = [
    "Qwen3.6-centered local finance workstation",
    "## 8. Data lake design",
    "## 10. Evaluation gates",
    "## 11. Concrete build sequence",
    "## 13. Local routing policy",
    "## 14. What to avoid",
]

LOCAL_MODEL_TARGETS = [
    {
        "id": "Qwen3.6-27B",
        "evidence": ["qwen3.6-opus48-d3-mlx-8bit/config.json", "fused-fp16/config.json"],
    },
    {"id": "Qwen3.6-35B-A3B", "evidence": ["models/qwen3.6-35b-a3b", "Qwen3.6-35B-A3B"]},
    {"id": "Qwen3-Coder-Next", "evidence": ["models/qwen3-coder-next", "Qwen3-Coder-Next"]},
    {"id": "Qwen3.5-122B-A10B", "evidence": ["models/qwen3.5-122b-a10b", "Qwen3.5-122B-A10B"]},
]


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def relative(root: Path, path: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def evidence(root: Path, rel_path: str) -> dict[str, Any]:
    path = root / rel_path
    return {
        "path": rel_path,
        "exists": path.exists(),
        "size": path.stat().st_size if path.exists() and path.is_file() else None,
    }


def status_from_booleans(required: list[bool], optional: list[bool] | None = None) -> str:
    optional = optional or []
    if all(required) and (not optional or any(optional)):
        return "complete"
    if any(required) or any(optional):
        return "partial"
    return "missing"


def audit_guidance(guidance_path: Path) -> dict[str, Any]:
    exists = guidance_path.exists()
    text = guidance_path.read_text(errors="replace") if exists else ""
    markers_found = [marker for marker in GUIDANCE_MARKERS if marker in text]
    return {
        "path": str(guidance_path),
        "exists": exists,
        "line_count": len(text.splitlines()) if exists else 0,
        "markers_expected": GUIDANCE_MARKERS,
        "markers_found": markers_found,
        "status": "complete" if exists and len(markers_found) >= 3 else ("partial" if exists else "missing"),
    }


def audit_phase0_governance(root: Path) -> dict[str, Any]:
    registry_path = root / "data/governance/source_registry.json"
    payload = load_json(registry_path)
    sources = payload.get("sources", []) if isinstance(payload, dict) else []
    status_counts = Counter(str(row.get("hard_status") or "unknown") for row in sources)
    required_statuses = {"train", "eval_only", "reject"}
    complete = registry_path.exists() and bool(sources) and required_statuses.issubset(status_counts)
    return {
        "id": "phase0_governance",
        "name": "Phase 0 Source Governance",
        "status": "complete" if complete else ("partial" if registry_path.exists() else "missing"),
        "evidence": [evidence(root, "data/governance/source_registry.json"), evidence(root, "reports/source-registry-phase0-report-2026-06-01.html")],
        "metrics": {"source_count": len(sources), "status_counts": dict(status_counts)},
        "missing_capabilities": [] if complete else ["governed source statuses with train/eval_only/reject coverage"],
        "decision": "source registry can gate future training inputs" if complete else "finish source registry before more external-data training",
    }


def audit_data_lake(root: Path) -> dict[str, Any]:
    report_path = root / "reports/data-lake-foundation-2026-06-01.json"
    report = load_json(report_path)
    db_exists = (root / "data/lake/distill_tutor.db").exists()
    report_pass = report.get("severity") == "pass"
    no_missing = not report.get("missing_tables") and not report.get("pit_missing_columns")
    complete = report_path.exists() and report_pass and no_missing
    return {
        "id": "data_lake_foundation",
        "name": "Local Data Lake Foundation",
        "status": "complete" if complete else ("partial" if report_path.exists() or db_exists else "missing"),
        "evidence": [evidence(root, "data/lake/distill_tutor.db"), evidence(root, "reports/data-lake-foundation-2026-06-01.json")],
        "metrics": {
            "report_severity": report.get("severity"),
            "source_registry_rows": report.get("source_registry_rows"),
            "missing_tables": report.get("missing_tables", []),
            "pit_missing_columns": report.get("pit_missing_columns", {}),
        },
        "missing_capabilities": [] if complete else ["passing data-lake schema report with point-in-time columns"],
        "decision": "schema foundation exists; ingestion and retrieval are still separate phases",
    }


def audit_semantic_data_quality(root: Path) -> dict[str, Any]:
    repair_report = load_json(root / "reports/semantic-gate-v2-1-hardprompt-repairs-2026-06-01.json")
    legacy_report = load_json(root / "reports/semantic-gate-v2-clean-train-2026-06-01.json")
    repair_pass = repair_report.get("severity") == "pass" or repair_report.get("status") == "pass"
    legacy_fail = legacy_report.get("severity") == "fail" or legacy_report.get("status") == "fail"
    status = "partial" if repair_pass else "missing"
    return {
        "id": "semantic_data_quality",
        "name": "Semantic Data Quality Gates",
        "status": status,
        "evidence": [
            evidence(root, "reports/semantic-gate-v2-1-hardprompt-repairs-2026-06-01.json"),
            evidence(root, "reports/semantic-gate-v2-clean-train-2026-06-01.json"),
        ],
        "metrics": {
            "repair_gate_status": repair_report.get("severity") or repair_report.get("status"),
            "legacy_gate_status": legacy_report.get("severity") or legacy_report.get("status"),
            "legacy_rows_are_pre_governance": bool(legacy_fail),
        },
        "missing_capabilities": ["row-level governed evidence for the 1080 legacy rows"],
        "decision": "admit only governed repair rows unless legacy provenance is reconstructed",
    }


def audit_lora_lane(root: Path) -> dict[str, Any]:
    checkpoint = root / "adapters_v2_clean_continue_from_0100/0000200_adapters.safetensors"
    triad_report = load_json(root / "reports/local-hard-prompt-triad-modelspecific-report-2026-06-01.json")
    smoke_report = load_json(root / "reports/v2-1-hardprompt-smoke-eval-2026-06-01.json")
    workstation_smoke_report = load_json(root / "reports/workstation-smoke-suite-2026-06-01.json")
    has_pilot = checkpoint.exists() and bool(triad_report)
    workstation_smoke_ready = (
        workstation_smoke_report.get("severity") == "pass"
        and workstation_smoke_report.get("metrics", {}).get("task_count") == 250
        and workstation_smoke_report.get("metrics", {}).get("family_count") == 10
        and workstation_smoke_report.get("metrics", {}).get("tasks_per_family") == 25
    )
    missing_capabilities = ["blind semantic judging", "fusion decision", "served release candidate"]
    if not workstation_smoke_ready:
        missing_capabilities.insert(0, "broad workstation smoke suite")
    status = "partial" if has_pilot else ("missing" if not checkpoint.exists() else "partial")
    return {
        "id": "local_lora_checkpoint_lane",
        "name": "Local LoRA Checkpoint Lane",
        "status": status,
        "evidence": [
            evidence(root, "adapters_v2_clean_continue_from_0100/0000200_adapters.safetensors"),
            evidence(root, "reports/local-hard-prompt-triad-modelspecific-report-2026-06-01.json"),
            evidence(root, "reports/v2-1-hardprompt-smoke-eval-2026-06-01.json"),
            evidence(root, "eval/workstation_smoke_suite.jsonl"),
            evidence(root, "reports/workstation-smoke-suite-2026-06-01.json"),
        ],
        "metrics": {
            "triad_verdict": triad_report.get("verdict"),
            "v2_best_flags": triad_report.get("metrics", {}).get("v2_best", {}).get("flagged_jobs"),
            "base_flags": triad_report.get("metrics", {}).get("base", {}).get("flagged_jobs"),
            "v1_flags": triad_report.get("metrics", {}).get("v1", {}).get("flagged_jobs"),
            "smoke_verdict": smoke_report.get("verdict"),
            "workstation_smoke_suite_status": workstation_smoke_report.get("severity"),
            "workstation_smoke_task_count": workstation_smoke_report.get("metrics", {}).get("task_count"),
            "workstation_smoke_family_count": workstation_smoke_report.get("metrics", {}).get("family_count"),
        },
        "missing_capabilities": missing_capabilities,
        "decision": "checkpoint is a pilot finalist, not a production workstation release",
    }


def model_available(root: Path, target: dict[str, Any]) -> bool:
    return any((root / candidate).exists() for candidate in target["evidence"])


def audit_multi_model_runtime(root: Path) -> dict[str, Any]:
    present = [target["id"] for target in LOCAL_MODEL_TARGETS if model_available(root, target)]
    missing = [target["id"] for target in LOCAL_MODEL_TARGETS if target["id"] not in present]
    if not present:
        status = "missing"
    elif missing:
        status = "partial"
    else:
        status = "complete"
    return {
        "id": "multi_model_runtime_stack",
        "name": "Multi-Model Local Runtime Stack",
        "status": status,
        "evidence": [
            evidence(root, "qwen3.6-opus48-d3-mlx-8bit/config.json"),
            evidence(root, "models/qwen3.6-35b-a3b"),
            evidence(root, "models/qwen3-coder-next"),
            evidence(root, "models/qwen3.5-122b-a10b"),
        ],
        "metrics": {"present_models": present, "target_models": [target["id"] for target in LOCAL_MODEL_TARGETS]},
        "missing_capabilities": missing,
        "decision": "build baseline inventory and routing before treating LoRA continuation as the main strategy",
    }


def audit_retrieval_stack(root: Path) -> dict[str, Any]:
    evidence_paths = [
        "reports/retrieval-recall-gate-2026-06-01.json",
        "data/retrieval/local-evidence-manifest-2026-06-01.json",
        "scripts/retrieval_manifest.py",
        "reports/retrieval-bm25-citation-gate-cited-2026-06-01.json",
        "data/retrieval/bm25-index-cited-2026-06-01.json",
        "reports/official-filing-retrieval-gate-2026-06-01.json",
        "data/retrieval/official-filing-exact-index-2026-06-01.json",
        "scripts/official_filing_retrieval_gate.py",
        "reports/retrieval-bm25-citation-gate-2026-06-01.json",
        "data/retrieval/bm25-index-2026-06-01.json",
        "scripts/retrieval_bm25_gate.py",
        "reports/retrieval-eval-2026-06-01.json",
        "data/retrieval/index_manifest.json",
        "scripts/retrieval_eval.py",
        "scripts/build_retrieval_index.py",
    ]
    exists = [item for item in evidence_paths if (root / item).exists()]
    recall_report = load_json(root / "reports/retrieval-recall-gate-2026-06-01.json")
    bm25_report_name = "retrieval-bm25-citation-gate-cited-2026-06-01.json"
    bm25_report = load_json(root / f"reports/{bm25_report_name}")
    if not bm25_report:
        bm25_report_name = "retrieval-bm25-citation-gate-2026-06-01.json"
        bm25_report = load_json(root / f"reports/{bm25_report_name}")
    official_report = load_json(root / "reports/official-filing-retrieval-gate-2026-06-01.json")
    official_metrics = official_report.get("metrics", {}) if isinstance(official_report.get("metrics"), dict) else {}
    first_gate_passed = recall_report.get("severity") == "pass"
    bm25_present = bool(bm25_report)
    production_evidence = [
        "reports/retrieval-eval-2026-06-01.json",
        "data/retrieval/index_manifest.json",
        "scripts/retrieval_eval.py",
        "scripts/build_retrieval_index.py",
    ]
    production_present = [item for item in production_evidence if (root / item).exists()]
    if first_gate_passed and len(production_present) >= 3:
        status = "complete"
    elif first_gate_passed or bm25_present or exists:
        status = "partial"
    else:
        status = "missing"
    bm25_metrics = bm25_report.get("bm25", {}).get("metrics", {}) if isinstance(bm25_report.get("bm25"), dict) else {}
    citation_metrics = (
        bm25_report.get("citation_precision", {}).get("metrics", {})
        if isinstance(bm25_report.get("citation_precision"), dict)
        else {}
    )
    missing_capabilities = ["embedding/reranker production index"]
    if official_report.get("severity") != "pass":
        missing_capabilities.extend(["visual-document retrieval eval", "BM25 exact-term retrieval over official filings"])
    if citation_metrics.get("gold_citation_coverage") != 1.0:
        missing_capabilities.append("citation coverage repair for uncited evidence rows")
    return {
        "id": "retrieval_and_rag_stack",
        "name": "Retrieval and RAG Stack",
        "status": status,
        "evidence": [evidence(root, item) for item in evidence_paths],
        "metrics": {
            "evidence_count": len(exists),
            "first_recall_gate": recall_report.get("severity"),
            "recall_at_10": recall_report.get("metrics", {}).get("recall_at_10") if isinstance(recall_report.get("metrics"), dict) else None,
            "document_count": recall_report.get("document_count"),
            "query_count": recall_report.get("query_count"),
            "bm25_gate": bm25_report.get("severity"),
            "bm25_report": bm25_report_name if bm25_report else None,
            "bm25_recall_at_10": bm25_metrics.get("recall_at_10"),
            "bm25_mrr": bm25_metrics.get("mrr"),
            "citation_precision": citation_metrics.get("citation_precision"),
            "gold_citation_coverage": citation_metrics.get("gold_citation_coverage"),
            "official_filing_gate": official_report.get("severity"),
            "official_filing_recall_at_10": official_metrics.get("recall_at_10"),
            "official_filing_mrr": official_metrics.get("mrr"),
            "official_filing_eligible_queries": official_metrics.get("eligible_query_count"),
            "visual_qrel_count": official_metrics.get("visual_qrel_count"),
        },
        "missing_capabilities": missing_capabilities,
        "decision": (
            "local lexical, BM25, citation, and official-filing page gates exist; production retrieval remains incomplete"
            if citation_metrics.get("gold_citation_coverage") == 1.0 and official_report.get("severity") == "pass"
            else (
                "local lexical, BM25, and citation coverage gates exist; production retrieval remains incomplete"
                if citation_metrics.get("gold_citation_coverage") == 1.0
                else "local lexical and BM25 gates exist; production retrieval and citation coverage remain incomplete"
            )
        ),
    }


def audit_tool_validators(root: Path) -> dict[str, Any]:
    expected = {
        "excel_validator": "scripts/excel_validator.py",
        "pptx_validator": "scripts/pptx_validator.py",
        "docx_pdf_validator": "scripts/docx_pdf_validator.py",
        "d3_renderer": "scripts/d3_renderer.py",
        "code_sandbox": "scripts/code_sandbox.py",
    }
    report_path = "reports/deliverable-validators-2026-06-01.json"
    report_html_path = "reports/deliverable-validators-2026-06-01.html"
    report = load_json(root / report_path)
    present = [name for name, path in expected.items() if (root / path).exists()]
    missing = [name for name in expected if name not in present]
    validators = report.get("validators", []) if isinstance(report.get("validators"), list) else []
    validator_statuses = {
        str(item.get("id")): item.get("severity")
        for item in validators
        if isinstance(item, dict) and item.get("id")
    }
    report_passed = (
        report.get("severity") == "pass"
        and report.get("metrics", {}).get("validator_count") == len(expected)
        and report.get("metrics", {}).get("passing_validators") == len(expected)
        and all(validator_statuses.get(name) == "pass" for name in expected)
    )
    missing_capabilities = list(missing)
    if not report_passed:
        missing_capabilities.append("passing deliverable validator suite report")
    if not missing and report_passed:
        status = "complete"
    elif present or report:
        status = "partial"
    else:
        status = "missing"
    return {
        "id": "deliverable_tool_validators",
        "name": "Deliverable Tool Validators",
        "status": status,
        "evidence": [evidence(root, path) for path in list(expected.values()) + [report_path, report_html_path]],
        "metrics": {
            "present": present,
            "report_severity": report.get("severity"),
            "validator_count": report.get("metrics", {}).get("validator_count") if isinstance(report.get("metrics"), dict) else None,
            "passing_validators": report.get("metrics", {}).get("passing_validators") if isinstance(report.get("metrics"), dict) else None,
            "validator_statuses": validator_statuses,
        },
        "missing_capabilities": missing_capabilities,
        "decision": (
            "artifact validators have passing local self-checks"
            if status == "complete"
            else "artifact validators are required before deliverable-heavy training"
        ),
    }


def audit_visualization_curriculum(root: Path) -> dict[str, Any]:
    paths = [
        "data/viz_canon",
        "data/viz_canon/canon.json",
        "data/viz_canon/training_tasks.jsonl",
        "reports/viz-canon-2026-06-01.json",
        "scripts/build_viz_canon.py",
    ]
    present = [path for path in paths if (root / path).exists()]
    report = load_json(root / "reports/viz-canon-2026-06-01.json")
    metrics = report.get("metrics", {}) if isinstance(report.get("metrics"), dict) else {}
    report_passed = report.get("severity") == "pass"
    complete = len(present) == len(paths) and report_passed
    missing_capabilities: list[str] = []
    if not report_passed:
        missing_capabilities.append("passing viz-canon audit report")
    if metrics.get("missing_required_domains"):
        missing_capabilities.append("finance-mapped chart taxonomy")
    if metrics.get("entries_missing_good_bad_examples"):
        missing_capabilities.append("bad/good examples")
    if metrics.get("entries_missing_d3_hooks"):
        missing_capabilities.append("D3 templates")
    if metrics.get("entries_missing_accessibility"):
        missing_capabilities.append("render/accessibility rubrics")
    if not (root / "data/viz_canon/training_tasks.jsonl").exists():
        missing_capabilities.append("curriculum training tasks")
    return {
        "id": "visualization_curriculum",
        "name": "D3 Visualization Curriculum",
        "status": "complete" if complete else ("partial" if present else "missing"),
        "evidence": [evidence(root, path) for path in paths],
        "metrics": {
            "present": present,
            "report_severity": report.get("severity"),
            "entry_count": metrics.get("entry_count"),
            "training_task_count": metrics.get("training_task_count"),
            "missing_required_domains": metrics.get("missing_required_domains", []),
        },
        "missing_capabilities": missing_capabilities,
        "decision": "finance visualization canon is ready for curriculum prompts" if complete else "build viz-canon before broad D3 visual-essay fine-tuning",
    }


def audit_api_judge_lane(root: Path) -> dict[str, Any]:
    paths = [
        "scripts/api_judge_hard_prompts.py",
        "reports/api-judge-hard-prompts-v2-vs-baselines-2026-06-01.jsonl",
        "reports/api-judge-hard-prompts-v2-vs-baselines-2026-06-01.json",
        "reports/api-judge-hard-prompts-v2-vs-baselines-2026-06-01.html",
        "cost_ledger_eval.jsonl",
    ]
    present = [path for path in paths if (root / path).exists()]
    report = load_json(root / "reports/api-judge-hard-prompts-v2-vs-baselines-2026-06-01.json")
    result_path = root / "reports/api-judge-hard-prompts-v2-vs-baselines-2026-06-01.jsonl"
    ledger_path = root / "cost_ledger_eval.jsonl"
    result_rows = 0
    judged_rows = 0
    if result_path.exists():
        for line in result_path.read_text().splitlines():
            if not line.strip():
                continue
            result_rows += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("status") in {"judged", "complete", "completed"} or row.get("winner"):
                judged_rows += 1
    ledger_rows = 0
    ledger_spend = 0.0
    if ledger_path.exists():
        for line in ledger_path.read_text().splitlines():
            if not line.strip():
                continue
            ledger_rows += 1
            try:
                ledger_spend += float(json.loads(line).get("cost_usd", 0.0))
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
    dry_run_ready = report.get("status") == "dry_run" and report.get("severity") in {"pass", "warn"}
    complete = judged_rows > 0 and ledger_rows > 0 and not report.get("blocked_by_budget")
    if complete:
        status = "complete"
    elif present or dry_run_ready:
        status = "partial"
    else:
        status = "missing"
    missing = []
    if not (root / "scripts/api_judge_hard_prompts.py").exists():
        missing.append("blind pairwise semantic judge harness")
    if not ledger_path.exists():
        missing.append("separate eval ledger")
    if not dry_run_ready:
        missing.append("dry-run budget estimate")
    if judged_rows == 0:
        missing.append("actual judged rows")
    return {
        "id": "bounded_api_judging",
        "name": "Bounded API Semantic Judging",
        "status": status,
        "evidence": [evidence(root, path) for path in paths],
        "metrics": {
            "present": present,
            "dry_run_status": report.get("severity"),
            "planned_jobs": report.get("planned_jobs"),
            "estimated_total_cost_usd": report.get("estimated_total_cost_usd"),
            "budget_cap_usd": report.get("budget_cap_usd"),
            "blocked_by_budget": report.get("blocked_by_budget"),
            "result_rows": result_rows,
            "judged_rows": judged_rows,
            "ledger_rows": ledger_rows,
            "ledger_spend_usd": round(ledger_spend, 6),
        },
        "missing_capabilities": missing,
        "decision": "spend only after dry-run estimates and deterministic local narrowing",
    }


def build_next_actions(phases: list[dict[str, Any]]) -> list[dict[str, str]]:
    by_id = {phase["id"]: phase for phase in phases}
    actions: list[dict[str, str]] = []
    if by_id["multi_model_runtime_stack"]["status"] != "complete":
        actions.append(
            {
                "priority": "P0",
                "action": "build baseline model-stack inventory and smoke eval plan",
                "reason": "The Pro guidance defines a workstation with local specialists; only the 27B LoRA lane is evidenced.",
            }
        )
    if by_id["retrieval_and_rag_stack"]["status"] != "complete":
        actions.append(
            {
                "priority": "P0",
                "action": "build retrieval/RAG manifest and first recall gate",
                "reason": "Finance correctness should be grounded in point-in-time evidence, not only adapter memory.",
            }
        )
    if by_id["deliverable_tool_validators"]["status"] != "complete":
        actions.append(
            {
                "priority": "P1",
                "action": "add deterministic Excel/PPT/D3/document validators",
                "reason": "The workstation target requires validated artifacts; model prose alone is not enough.",
            }
        )
    if by_id["visualization_curriculum"]["status"] != "complete":
        actions.append(
            {
                "priority": "P1",
                "action": "build finance visualization canon and curriculum tasks",
                "reason": "The target model needs finance-mapped D3 guidance, bad/good examples, and rubrics before broad visual-essay training.",
            }
        )
    if by_id["bounded_api_judging"]["status"] == "missing":
        actions.append(
            {
                "priority": "P1",
                "action": "stage dry-run-only API judge harness with separate eval ledger",
                "reason": "Use API spend only on finalist semantic decisions after local gates narrow scope.",
            }
        )
    elif by_id["bounded_api_judging"]["status"] == "partial":
        actions.append(
            {
                "priority": "P1",
                "action": "run bounded API judge execution with separate eval ledger",
                "reason": "Dry-run tasks and cost estimates exist; actual semantic judgments are still absent.",
            }
        )
    return actions


def build_alignment_report(root: Path, guidance_path: Path) -> dict[str, Any]:
    root = root.resolve()
    phases = [
        audit_phase0_governance(root),
        audit_data_lake(root),
        audit_semantic_data_quality(root),
        audit_lora_lane(root),
        audit_multi_model_runtime(root),
        audit_retrieval_stack(root),
        audit_tool_validators(root),
        audit_visualization_curriculum(root),
        audit_api_judge_lane(root),
    ]
    counts = Counter(phase["status"] for phase in phases)
    critical_missing = [
        phase["id"]
        for phase in phases
        if phase["status"] == "missing" and phase["id"] in {"phase0_governance", "data_lake_foundation"}
    ]
    severity = "fail" if critical_missing else ("warn" if counts.get("missing") or counts.get("partial") else "pass")
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "root": str(root),
        "guidance": audit_guidance(guidance_path),
        "severity": severity,
        "status_counts": dict(counts),
        "phases": phases,
        "next_decision": "build_workstation_baselines_before_more_long_training",
        "next_actions": build_next_actions(phases),
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def write_html(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    phase_rows = "".join(
        "<tr>"
        f"<td>{escape(phase['id'])}</td>"
        f"<td><span class=\"status {escape(phase['status'])}\">{escape(phase['status'])}</span></td>"
        f"<td>{escape(phase['decision'])}</td>"
        f"<td>{escape(', '.join(phase.get('missing_capabilities') or []) or 'none')}</td>"
        "</tr>"
        for phase in report["phases"]
    )
    action_rows = "".join(
        "<tr>"
        f"<td>{escape(action['priority'])}</td>"
        f"<td>{escape(action['action'])}</td>"
        f"<td>{escape(action['reason'])}</td>"
        "</tr>"
        for action in report["next_actions"]
    )
    evidence_rows = "".join(
        "<tr>"
        f"<td>{escape(phase['id'])}</td>"
        f"<td>{escape(str(item['path']))}</td>"
        f"<td>{'yes' if item['exists'] else 'no'}</td>"
        f"<td>{escape(str(item.get('size') or ''))}</td>"
        "</tr>"
        for phase in report["phases"]
        for item in phase["evidence"]
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Workstation Alignment Audit</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1120px)/2))}}main{{max-width:1120px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,50px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
section{{margin:16px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}.status{{display:inline-block;border-radius:6px;padding:2px 8px;font-weight:700}}.complete{{background:#dff3e4;color:#176136}}.partial,.warn{{background:#fff0c2;color:#744a00}}.missing,.fail{{background:#ffd9d9;color:#8a1f1f}}nav a{{color:#dce9ff;margin-right:12px}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}nav{{display:none}}}}
@media (prefers-reduced-motion:no-preference){{section{{transition:background .2s ease}}section:target{{background:#fffdf4}}}}
</style></head><body>
<header><div>{escape(str(report['generated_at']))}</div><h1>Workstation Alignment Audit</h1><p>Evidence map from the GPT-5.5 Pro local-finance-workstation guidance to the current distill-tutor artifacts.</p><nav><a href="#phases">Phases</a><a href="#actions">Next Actions</a><a href="#evidence">Evidence</a></nav></header>
<main>
<div class="metrics">
<div class="metric"><b>Severity</b><br>{escape(report['severity'])}</div>
<div class="metric"><b>Complete</b><br>{report['status_counts'].get('complete', 0)}</div>
<div class="metric"><b>Partial</b><br>{report['status_counts'].get('partial', 0)}</div>
<div class="metric"><b>Missing</b><br>{report['status_counts'].get('missing', 0)}</div>
</div>
<section id="phases"><h2>Phase Matrix</h2><table><thead><tr><th>Phase</th><th>Status</th><th>Decision</th><th>Missing Capabilities</th></tr></thead><tbody>{phase_rows}</tbody></table></section>
<section id="actions"><h2>Next Actions</h2><table><thead><tr><th>Priority</th><th>Action</th><th>Reason</th></tr></thead><tbody>{action_rows}</tbody></table></section>
<section id="evidence"><h2>Evidence</h2><table><thead><tr><th>Phase</th><th>Path</th><th>Exists</th><th>Size</th></tr></thead><tbody>{evidence_rows}</tbody></table></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--guidance",
        type=Path,
        default=Path("docs/guidance.md"),
    )
    parser.add_argument("--output-json", type=Path, default=Path("reports/workstation-alignment-audit-2026-06-01.json"))
    parser.add_argument("--output-html", type=Path, default=Path("reports/workstation-alignment-audit-2026-06-01.html"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_alignment_report(args.root, args.guidance)
    write_json(args.output_json, report)
    write_html(args.output_html, report)
    print(
        json.dumps(
            {
                "severity": report["severity"],
                "status_counts": report["status_counts"],
                "next_decision": report["next_decision"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
