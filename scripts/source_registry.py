#!/usr/bin/env python3
"""Phase-0 source registry and training exclusion guard for distill-tutor."""

from __future__ import annotations

import argparse
from html import escape
import json
import time
from pathlib import Path
from typing import Any


HARD_STATUSES = {"train", "eval_only", "quarantine", "reject"}


GPT_GUIDANCE_OVERRIDES: dict[str, dict[str, Any]] = {
    "macrolens/MacroLens": {
        "gpt_priority": 1,
        "hard_status": "train",
        "allowed_modes": {"derived_task": True, "retrieval_training": True, "eval": True},
        "required_gates": ["point_in_time", "deterministic_answer_validation", "semantic_quality"],
        "note": "Strategic core finance source, but raw rows require point-in-time deterministic task construction.",
    },
    "DeepAuto-AI/MacroLens": {
        "gpt_priority": 2,
        "hard_status": "quarantine",
        "required_gates": ["duplicate_source_review"],
        "note": "Duplicate-family MacroLens source; do not double-weight unless it proves non-duplicative value.",
    },
    "FinWorkBench/Finch": {
        "gpt_priority": 3,
        "hard_status": "eval_only",
        "allowed_modes": {"eval": True, "adjacent_repair_seed": True},
        "required_gates": ["benchmark_leakage", "artifact_validation"],
        "note": "Keep native rows held out; use structure and selected files to generate sibling tasks.",
    },
    "openai/gdpval": {
        "gpt_priority": 4,
        "hard_status": "eval_only",
        "allowed_modes": {"eval": True, "adjacent_repair_seed": True},
        "required_gates": ["benchmark_leakage", "license_review"],
        "note": "High-value professional holdout; generate non-leaking parallel tasks only.",
    },
    "AgenticFinLab/PortBench-Market": {
        "gpt_priority": 5,
        "hard_status": "train",
        "allowed_modes": {"derived_task": True, "eval": True},
        "required_gates": ["point_in_time", "deterministic_answer_validation", "benchmark_leakage"],
        "note": "Use for portfolio/market panels through checked task generation, not raw row copying.",
    },
    "AgenticFinLab/PortBench-QA": {
        "gpt_priority": 6,
        "hard_status": "eval_only",
        "allowed_modes": {"eval": True, "adjacent_repair_seed": True},
        "required_gates": ["benchmark_leakage", "semantic_quality"],
        "note": "Benchmark-shaped finance QA; no direct native SFT.",
    },
    "vidore/vidore_v3_finance_en": {
        "gpt_priority": 7,
        "hard_status": "train",
        "allowed_modes": {"derived_task": True, "retrieval_training": True, "eval": True},
        "required_gates": ["evidence_retention_1152", "citation_span", "synthetic_provenance"],
        "note": "Use joined query/qrel/page evidence, not native retrieval rows alone.",
    },
    "Joshua-Xia/vidore_v3_finance_en": {
        "gpt_priority": 8,
        "hard_status": "quarantine",
        "required_gates": ["duplicate_source_review"],
        "note": "Potential mirror; prefer canonical ViDoRe unless this fills a manifest gap.",
    },
    "mteb/Vidore3FinanceFrOCRRetrieval": {
        "gpt_priority": 9,
        "hard_status": "eval_only",
        "allowed_modes": {"eval": True, "adjacent_repair_seed": True, "retrieval_training": True},
        "required_gates": ["benchmark_leakage", "language_filter", "evidence_retention_1152"],
        "note": "Multilingual OCR retrieval source; keep benchmark rows out of native SFT.",
    },
    "HuggingFaceM4/Docmatix": {
        "gpt_priority": 10,
        "hard_status": "train",
        "allowed_modes": {"derived_task": True, "retrieval_training": True},
        "required_gates": ["finance_filter", "storage_manifest", "evidence_retention_1152"],
        "note": "Huge document-VQA source; finance-filter only.",
    },
    "MMMU/MMMU_Pro": {
        "gpt_priority": 11,
        "hard_status": "eval_only",
        "allowed_modes": {"eval": True},
        "required_gates": ["benchmark_leakage"],
    },
    "MMMU/MMMU": {
        "gpt_priority": 12,
        "hard_status": "eval_only",
        "allowed_modes": {"eval": True},
        "required_gates": ["benchmark_leakage"],
    },
    "mercor/apex-agents": {
        "gpt_priority": 13,
        "hard_status": "eval_only",
        "allowed_modes": {"eval": True},
        "required_gates": ["terms_review"],
        "note": "Evaluation-only per strategic guidance; training is forbidden.",
    },
    "defeatbeta/yahoo-finance-data": {
        "gpt_priority": 14,
        "hard_status": "train",
        "allowed_modes": {"derived_task": True, "retrieval_training": True},
        "required_gates": ["license_review", "point_in_time", "deterministic_answer_validation"],
    },
    "Davidsv/AmericanExpress_vision_dataset": {
        "gpt_priority": 15,
        "hard_status": "train",
        "allowed_modes": {"derived_task": True, "retrieval_training": True},
        "required_gates": ["language_filter", "privacy_review", "evidence_retention_1152"],
    },
    "openai/ih-challenge": {
        "gpt_priority": 17,
        "hard_status": "train",
        "allowed_modes": {"safety_training": True, "eval": True},
        "required_gates": ["license_review", "safety_scope"],
    },
    "yifishbossman/financial-analyst-data-full": {
        "gpt_priority": 19,
        "hard_status": "quarantine",
        "required_gates": ["future_date_leakage", "storage_manifest", "license_review"],
        "note": "Future-dated raw market-data risk and large pointer residue.",
    },
    "vgregoire/polymarket-users": {
        "gpt_priority": 23,
        "hard_status": "reject",
        "required_gates": ["privacy_review"],
    },
    "Traders-Lab/TroveLedger": {
        "gpt_priority": 24,
        "hard_status": "quarantine",
        "required_gates": ["license_review", "corporate_action_validation"],
    },
    "Jackrong/Claude-opus-4.7-TraceInversion-5000x": {
        "gpt_priority": 26,
        "hard_status": "reject",
        "required_gates": ["provenance_review"],
        "note": "Raw trace-inversion/hidden-reasoning-style data is not acceptable training material.",
    },
    "armand0e/qwen3.7-max-pi-traces": {
        "gpt_priority": 27,
        "hard_status": "reject",
        "required_gates": ["provenance_review"],
    },
    "WithinUsAI/claude_mythos_distilled_25k": {
        "gpt_priority": 28,
        "hard_status": "reject",
        "required_gates": ["provenance_review", "safety_review"],
    },
    "jescy525/izanagi-sft-v1-sources": {
        "gpt_priority": 30,
        "hard_status": "reject",
        "required_gates": ["license_review", "provenance_review"],
    },
}


EXTRA_SOURCES: list[dict[str, Any]] = [
    {
        "source_id": "official/sec_edgar",
        "url": "https://www.sec.gov/search-filings/edgar-application-programming-interfaces",
        "source_type": "official_api",
        "hard_status": "train",
        "allowed_modes": {"derived_task": True, "retrieval_training": True, "eval": True},
        "required_gates": ["point_in_time", "source_hash", "citation_span"],
        "decision_reason": "Canonical filings/XBRL source for U.S. company facts.",
    },
    {
        "source_id": "official/fred_alfred",
        "url": "https://fred.stlouisfed.org/docs/api/fred/",
        "source_type": "official_api",
        "hard_status": "train",
        "allowed_modes": {"derived_task": True, "retrieval_training": True},
        "required_gates": ["point_in_time", "vintage_date", "release_date"],
        "decision_reason": "Use ALFRED vintages to avoid revised macro-data leakage.",
    },
    {
        "source_id": "official/treasury_yield_curve",
        "url": "https://home.treasury.gov/resource-center/data-chart-center/interest-rates",
        "source_type": "official_api",
        "hard_status": "train",
        "allowed_modes": {"derived_task": True, "retrieval_training": True},
        "required_gates": ["point_in_time", "deterministic_answer_validation"],
        "decision_reason": "Rates and curve tasks with official timestamps.",
    },
    {
        "source_id": "public/cftc_occ_rates_derivatives_reference",
        "url": "https://www.cftc.gov/MarketReports/SwapsReports/DataDictionary/index.htm",
        "source_type": "public_reference",
        "hard_status": "train",
        "allowed_modes": {"retrieval_training": True, "derived_task": False, "eval": False},
        "required_gates": ["evidence_retention_1152", "citation_span", "semantic_quality", "benchmark_leakage", "source_hash", "license_review"],
        "decision_reason": "Small paraphrased public-reference shard for interest-rate cap and payer swaption retrieval context; use for RAG evidence, not native benchmark SFT.",
    },
    {
        "source_id": "public/lbo_moic_irr_formula_reference",
        "url": "local://distill-tutor/deterministic-finance-formulas/lbo-moic-irr",
        "source_type": "deterministic_formula_reference",
        "hard_status": "train",
        "allowed_modes": {"retrieval_training": True, "derived_task": False, "eval": False},
        "required_gates": [
            "evidence_retention_1152",
            "citation_span",
            "semantic_quality",
            "benchmark_leakage",
            "source_hash",
            "license_review",
            "deterministic_answer_validation",
        ],
        "decision_reason": "Small deterministic LBO MOIC/IRR formula shard for retrieval context; use for RAG evidence, not native benchmark SFT.",
    },
    {
        "source_id": "public/private_fund_performance_formula_reference",
        "url": "local://distill-tutor/deterministic-finance-formulas/private-fund-performance",
        "source_type": "deterministic_formula_reference",
        "hard_status": "train",
        "allowed_modes": {"retrieval_training": True, "derived_task": False, "eval": False},
        "required_gates": [
            "evidence_retention_1152",
            "citation_span",
            "semantic_quality",
            "benchmark_leakage",
            "source_hash",
            "license_review",
            "deterministic_answer_validation",
        ],
        "decision_reason": "Small deterministic DPI/RVPI/TVPI and fund IRR interpretation shard for retrieval context; use for RAG evidence, not native benchmark SFT.",
    },
    {
        "source_id": "public/bond_ytm_formula_reference",
        "url": "local://distill-tutor/deterministic-finance-formulas/bond-ytm",
        "source_type": "deterministic_formula_reference",
        "hard_status": "train",
        "allowed_modes": {"retrieval_training": True, "derived_task": False, "eval": False},
        "required_gates": [
            "evidence_retention_1152",
            "citation_span",
            "semantic_quality",
            "benchmark_leakage",
            "source_hash",
            "license_review",
            "deterministic_answer_validation",
        ],
        "decision_reason": "Small deterministic bond price/YTM formula shard for retrieval context; use for RAG evidence, not native benchmark SFT.",
    },
    {
        "source_id": "visualizing_org",
        "url": "https://www.visualizing.org/",
        "source_type": "visualization_canon",
        "hard_status": "train",
        "allowed_modes": {"derived_task": True, "eval": True},
        "required_gates": ["chart_schema", "misuse_case", "source_hash"],
        "decision_reason": "Chart-selection canon; convert into finance-mapped visualization tasks.",
    },
    {
        "source_id": "distill_tutor/internal_hard_prompt_repairs",
        "url": "local://distill-tutor/eval-adjacent-repairs",
        "source_type": "internal_curated",
        "hard_status": "train",
        "allowed_modes": {"derived_task": True, "eval": False},
        "required_gates": ["semantic_quality", "distribution_balance", "benchmark_leakage", "synthetic_provenance"],
        "decision_reason": "Human-reviewed adjacent repairs generated from held-out eval failures; never copy held-out prompts verbatim.",
    },
    {
        "source_id": "SWE-bench/SWE-bench_Verified",
        "url": "https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified",
        "source_type": "benchmark",
        "hard_status": "eval_only",
        "allowed_modes": {"eval": True},
        "required_gates": ["benchmark_leakage"],
        "decision_reason": "Coding evaluation only.",
    },
]


DEFAULT_ALLOWED_MODES = {
    "direct_sft": False,
    "derived_task": False,
    "adjacent_repair_seed": False,
    "retrieval_training": False,
    "safety_training": False,
    "eval": False,
}


def deep_decisions_by_repo(deep_report: dict[str, Any] | None) -> dict[str, str]:
    decisions: dict[str, str] = {}
    for record in (deep_report or {}).get("records", []):
        repo_id = str(record.get("repo_id") or "")
        decision = record.get("decision") if isinstance(record.get("decision"), dict) else {}
        if repo_id:
            decisions[repo_id] = str(decision.get("decision") or "")
    return decisions


def merge_modes(*mode_sets: dict[str, bool] | None) -> dict[str, bool]:
    merged = dict(DEFAULT_ALLOWED_MODES)
    for modes in mode_sets:
        if not modes:
            continue
        for key, value in modes.items():
            merged[key] = bool(value)
    return merged


def base_status_from_recommendation(recommendation: str) -> str:
    if recommendation.startswith("reject"):
        return "reject"
    if recommendation.startswith("eval"):
        return "eval_only"
    if recommendation.startswith("candidate") or recommendation.startswith("derive"):
        return "train"
    return "quarantine"


def base_modes_for(status: str, recommendation: str, deep_decision: str) -> dict[str, bool]:
    modes = dict(DEFAULT_ALLOWED_MODES)
    if status == "train":
        modes["eval"] = True
        modes["derived_task"] = recommendation.startswith("derive") or "derive" in deep_decision
        modes["retrieval_training"] = "retrieval" in recommendation or "retrieval" in deep_decision
    elif status == "eval_only":
        modes["eval"] = True
        modes["adjacent_repair_seed"] = "repair" in recommendation or "repair" in deep_decision
    return modes


def base_gates_for(record: dict[str, Any], status: str, deep_decision: str) -> list[str]:
    score = record.get("score") if isinstance(record.get("score"), dict) else {}
    gates: list[str] = []
    risks = " ".join(str(r).lower() for r in score.get("risks", []))
    category = str(score.get("category") or "").lower()
    recommendation = str(score.get("recommendation") or "")
    if status == "train":
        gates.extend(["semantic_quality", "distribution_balance"])
    if "benchmark" in risks or "benchmark" in category or "eval" in recommendation:
        gates.append("benchmark_leakage")
    if any(token in category for token in ["market", "macro", "finance"]) or "market" in risks:
        gates.append("point_in_time")
    if "retrieval" in category or "document" in category or "ocr" in category or "retrieval" in deep_decision:
        gates.extend(["evidence_retention_1152", "citation_span"])
    if not record.get("license"):
        gates.append("license_review")
    if "trace" in risks or "synthetic" in risks or "provenance" in risks:
        gates.append("provenance_review")
    return unique(gates)


def unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value and value not in seen:
            result.append(value)
            seen.add(value)
    return result


def registry_entry(record: dict[str, Any], deep_decision: str) -> dict[str, Any]:
    repo_id = str(record.get("repo_id"))
    score = record.get("score") if isinstance(record.get("score"), dict) else {}
    recommendation = str(score.get("recommendation") or "")
    override = GPT_GUIDANCE_OVERRIDES.get(repo_id, {})
    hard_status = str(override.get("hard_status") or base_status_from_recommendation(recommendation))
    if hard_status not in HARD_STATUSES:
        hard_status = "quarantine"
    required_gates = unique(base_gates_for(record, hard_status, deep_decision) + list(override.get("required_gates", [])))
    allowed_modes = merge_modes(base_modes_for(hard_status, recommendation, deep_decision), override.get("allowed_modes"))
    if hard_status in {"reject", "quarantine"}:
        allowed_modes = merge_modes()
    if hard_status == "eval_only":
        allowed_modes["direct_sft"] = False
        allowed_modes["derived_task"] = False
        allowed_modes["retrieval_training"] = bool(allowed_modes.get("retrieval_training"))
    return {
        "source_id": repo_id,
        "source_type": "hf_dataset",
        "url": record.get("url"),
        "license": record.get("license"),
        "hard_status": hard_status,
        "allowed_modes": allowed_modes,
        "required_gates": required_gates,
        "gpt_priority": override.get("gpt_priority"),
        "audit_recommendation": recommendation,
        "deep_decision": deep_decision,
        "category": score.get("category"),
        "row_estimate": record.get("row_estimate"),
        "decision_reason": override.get("note") or "; ".join(score.get("strengths", [])[:2]) or recommendation,
    }


def build_registry(source_report: dict[str, Any], deep_report: dict[str, Any] | None = None) -> dict[str, Any]:
    deep_by_repo = deep_decisions_by_repo(deep_report)
    entries = [registry_entry(record, deep_by_repo.get(str(record.get("repo_id")), "")) for record in source_report.get("records", [])]
    existing = {entry["source_id"] for entry in entries}
    for extra in EXTRA_SOURCES:
        if extra["source_id"] not in existing:
            entry = dict(extra)
            entry["allowed_modes"] = merge_modes(extra.get("allowed_modes"))
            entry.setdefault("license", None)
            entry.setdefault("gpt_priority", None)
            entries.append(entry)
    entries.sort(key=lambda e: (e.get("gpt_priority") is None, e.get("gpt_priority") or 10_000, e["source_id"]))
    counts: dict[str, int] = {}
    for entry in entries:
        counts[entry["hard_status"]] = counts.get(entry["hard_status"], 0) + 1
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "policy": "Phase 0 fail-closed source registry. Native training is allowed only when hard_status, allowed mode, and required gates all pass.",
        "status_counts": counts,
        "sources": entries,
    }


def registry_by_id(registry: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(source.get("source_id")): source for source in registry.get("sources", [])}


def check_training_request(
    registry: dict[str, Any],
    source_ids: list[str],
    use_mode: str,
    passed_gates: list[str],
) -> dict[str, Any]:
    by_id = registry_by_id(registry)
    gate_set = set(passed_gates)
    violations: list[dict[str, Any]] = []
    approvals: list[dict[str, Any]] = []
    for source_id in source_ids:
        source = by_id.get(source_id)
        if not source:
            violations.append({"source_id": source_id, "reason": "unknown source", "mode": use_mode})
            continue
        status = source.get("hard_status")
        modes = source.get("allowed_modes") if isinstance(source.get("allowed_modes"), dict) else {}
        if status in {"reject", "quarantine"}:
            violations.append({"source_id": source_id, "reason": f"hard_status is {status}", "mode": use_mode})
            continue
        if not modes.get(use_mode):
            violations.append({"source_id": source_id, "reason": f"mode {use_mode} is not allowed", "mode": use_mode})
            continue
        missing = [gate for gate in source.get("required_gates", []) if gate not in gate_set]
        if missing:
            violations.append(
                {
                    "source_id": source_id,
                    "reason": "missing required gates: " + ", ".join(missing),
                    "mode": use_mode,
                    "missing_gates": missing,
                }
            )
            continue
        approvals.append({"source_id": source_id, "mode": use_mode, "hard_status": status})
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "severity": "fail" if violations else "pass",
        "mode": use_mode,
        "passed_gates": passed_gates,
        "approvals": approvals,
        "violations": violations,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def write_registry_html(registry: dict[str, Any], path: Path) -> None:
    rows: list[str] = []
    for source in registry["sources"]:
        modes = [mode for mode, allowed in source.get("allowed_modes", {}).items() if allowed]
        rows.append(
            "<tr>"
            f"<td>{escape(source['source_id'])}</td>"
            f"<td>{escape(source.get('hard_status', ''))}</td>"
            f"<td>{escape(', '.join(modes) or 'none')}</td>"
            f"<td>{escape(', '.join(source.get('required_gates', [])) or 'none')}</td>"
            f"<td>{escape(str(source.get('gpt_priority') or ''))}</td>"
            f"<td>{escape(str(source.get('decision_reason') or ''))}</td>"
            "</tr>"
        )
    data = json.dumps(registry, ensure_ascii=False).replace("</", "<\\/")
    findings = [
        {
            "severity": "critical",
            "finding": "Native training is now fail-closed by source status, mode, and required gates.",
            "evidence": "The guard denies direct_sft for eval-only sources such as PortBench-QA and Finch, and denies trainable raw sources until their gates pass.",
        },
        {
            "severity": "high",
            "finding": "The GPT workstation plan is encoded as a registry, not just prose.",
            "evidence": "Strategic sources such as SEC EDGAR, FRED/ALFRED, Treasury, Visualizing.org, SWE-bench Verified, MacroLens, GDPval, Finch, PortBench, and ViDoRe now have hard statuses.",
        },
        {
            "severity": "high",
            "finding": "Benchmark-shaped sources are separated from repair-task generation.",
            "evidence": "GDPval, Finch, PortBench-QA, SWE-bench Verified, MMMU, and APEX-style sources are not direct SFT sources.",
        },
    ]
    finding_cards = "".join(
        "<article class=\"finding\">"
        f"<b>{escape(f['severity'])}</b>"
        f"<h3>{escape(f['finding'])}</h3>"
        f"<p>{escape(f['evidence'])}</p>"
        "</article>"
        for f in findings
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Distill Tutor Source Registry</title>
<style>
body{{margin:0;background:#f6f3ec;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#182638;color:#f8fafc;padding:28px max(24px,calc((100vw - 1180px)/2))}}main{{max-width:1180px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,52px);margin:8px 0;letter-spacing:0}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:16px 0}}
.card,section,.finding{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}nav{{position:sticky;top:0;background:#fff;border-bottom:1px solid #d8dee7;padding:10px max(24px,calc((100vw - 1180px)/2));z-index:2}}nav a{{color:#2457a6;margin-right:14px}}table{{width:100%;border-collapse:collapse}}
th,td{{border-bottom:1px solid #d8dee7;padding:8px;vertical-align:top;text-align:left}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}
.findings{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;margin:16px 0}}.finding h3{{margin:.5rem 0}}code{{background:#edf1f5;padding:1px 4px;border-radius:4px}}@media(max-width:800px){{table{{font-size:12px}}}}@media(prefers-reduced-motion:reduce){{html{{scroll-behavior:auto}}}}@media print{{nav{{display:none}}section,.card,.finding{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(registry['generated_at'])}</div><h1>Phase 0 Source Registry</h1><p>{escape(registry['policy'])}</p></header>
<nav><a href="#verdict">Verdict</a><a href="#findings">Findings</a><a href="#registry">Registry</a><a href="#next">Next Gates</a></nav>
<main><section id="verdict"><h2>Verdict</h2><p>The current project is now aligned with the GPT workstation guidance at Phase 0: every known external source has a hard status and a training request must name an allowed mode plus all required gates. This does not make any new source semantically safe; it prevents accidental unsafe use while those gates are built.</p></section>
<div class="cards">{''.join(f'<div class="card"><b>{escape(k)}</b><br>{v}</div>' for k, v in sorted(registry.get('status_counts', {}).items()))}</div>
<section id="findings"><h2>Findings</h2><div class="findings">{finding_cards}</div></section>
<section id="registry"><h2>Registry</h2><table><thead><tr><th>Source</th><th>Status</th><th>Allowed Modes</th><th>Required Gates</th><th>GPT Priority</th><th>Reason</th></tr></thead><tbody>{''.join(rows)}</tbody></table></section>
<section id="next"><h2>Next Gates</h2><p>Before v2.1 repair training, build concrete gate evidence for <code>point_in_time</code>, <code>deterministic_answer_validation</code>, <code>evidence_retention_1152</code>, <code>citation_span</code>, <code>benchmark_leakage</code>, and artifact validators. The registry is a blocker, not a quality substitute.</p></section></main>
<script id="report-data" type="application/json">{data}</script></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def cmd_build(args: argparse.Namespace) -> int:
    registry = build_registry(load_json(args.source_report), load_json(args.deep_report) if args.deep_report else None)
    write_json(args.output_json, registry)
    if args.output_html:
        write_registry_html(registry, args.output_html)
    print(json.dumps({"sources": len(registry["sources"]), "json": str(args.output_json), "html": str(args.output_html or "")}, indent=2))
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    report = check_training_request(load_json(args.registry), args.source, args.mode, args.gate)
    if args.output:
        write_json(args.output, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["severity"] == "pass" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--source-report", type=Path, required=True)
    build.add_argument("--deep-report", type=Path)
    build.add_argument("--output-json", type=Path, required=True)
    build.add_argument("--output-html", type=Path)
    build.set_defaults(func=cmd_build)

    check = sub.add_parser("check")
    check.add_argument("--registry", type=Path, required=True)
    check.add_argument("--source", action="append", required=True)
    check.add_argument("--mode", required=True)
    check.add_argument("--gate", action="append", default=[])
    check.add_argument("--output", type=Path)
    check.set_defaults(func=cmd_check)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
