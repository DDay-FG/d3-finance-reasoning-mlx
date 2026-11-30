#!/usr/bin/env python3
"""Build the 250-task local workstation smoke suite from the Pro guidance."""

from __future__ import annotations

import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path
import time
from typing import Any


FAMILY_SPECS: list[dict[str, Any]] = [
    {
        "family": "credit_memo",
        "label": "Credit Memo",
        "topic": "borrower credit memo",
        "task": "produce a concise credit memo with business risk, leverage, liquidity, covenant headroom, downside case, and recommendation",
        "contexts": ["10-K excerpt", "credit agreement summary", "management KPI table", "peer leverage table", "liquidity bridge"],
        "required_tools": ["finance_rag", "python_sandbox", "docx_pdf_engine"],
        "required_validators": ["citation_validator", "financial_formula_validator", "point_in_time_leakage_check", "docx_pdf_validator"],
        "rubric_checks": [
            "cites material credit claims to supplied evidence",
            "separates base case, downside case, and recommendation",
            "checks leverage, coverage, liquidity, and covenant headroom",
            "states date, unit, and source limitations",
        ],
        "requires_citations": True,
        "requires_artifact": True,
    },
    {
        "family": "counterparty_risk",
        "label": "Counterparty Risk",
        "topic": "counterparty exposure review",
        "task": "assess exposure, collateral, ratings migration, wrong-way risk, and remediation steps",
        "contexts": ["exposure ladder", "collateral schedule", "rating history", "CSA terms", "market stress notes"],
        "required_tools": ["finance_rag", "python_sandbox", "docx_pdf_engine"],
        "required_validators": ["citation_validator", "financial_formula_validator", "point_in_time_leakage_check"],
        "rubric_checks": [
            "distinguishes current exposure from potential future exposure",
            "identifies collateral and wrong-way-risk mechanics",
            "uses stress assumptions that are visible and dated",
            "gives action-oriented mitigants rather than generic risk prose",
        ],
        "requires_citations": True,
        "requires_artifact": False,
    },
    {
        "family": "portfolio_risk",
        "label": "Portfolio Risk",
        "topic": "portfolio construction and stress test",
        "task": "analyze concentration, factor exposure, drawdown, correlation, liquidity, and rebalancing tradeoffs",
        "contexts": ["holdings table", "benchmark weights", "return panel", "factor exposures", "stress-window returns"],
        "required_tools": ["python_sandbox", "finance_rag", "excel_engine"],
        "required_validators": ["financial_formula_validator", "citation_validator", "spreadsheet_recalc_check"],
        "rubric_checks": [
            "ties risk metrics to holdings and benchmark weights",
            "handles units, annualization, and sign conventions correctly",
            "separates risk diagnosis from trade recommendation",
            "explains concentration and correlation limits without overfitting one window",
        ],
        "requires_citations": True,
        "requires_artifact": False,
    },
    {
        "family": "macro_rates",
        "label": "Macro and Rates",
        "topic": "macro and rates scenario",
        "task": "reason through curve shocks, inflation, policy paths, duration, convexity, and point-in-time macro evidence",
        "contexts": ["ALFRED vintage", "Treasury curve table", "FRED release calendar", "duration ladder", "scenario memo"],
        "required_tools": ["finance_rag", "python_sandbox"],
        "required_validators": ["point_in_time_leakage_check", "financial_formula_validator", "citation_validator"],
        "rubric_checks": [
            "uses only data available as of the scenario date",
            "states curve-shock direction and sign conventions",
            "distinguishes current revised data from historical vintages",
            "checks duration, convexity, and carry math when relevant",
        ],
        "requires_citations": True,
        "requires_artifact": False,
    },
    {
        "family": "sec_xbrl_parsing",
        "label": "SEC XBRL Parsing",
        "topic": "filing and XBRL reconciliation",
        "task": "extract filing facts, reconcile XBRL values to statements, and flag restatements or taxonomy mismatches",
        "contexts": ["10-K page image", "XBRL facts", "statement table", "footnote excerpt", "acceptance timestamp"],
        "required_tools": ["doc_parser", "finance_rag", "python_sandbox"],
        "required_validators": ["citation_validator", "point_in_time_leakage_check", "table_reconciliation_check"],
        "rubric_checks": [
            "links every extracted fact to accession, period, unit, and concept",
            "handles sign, scale, and taxonomy label differences",
            "does not use restated data before its filing timestamp",
            "reports unresolved extraction ambiguity instead of inventing values",
        ],
        "requires_citations": True,
        "requires_artifact": False,
    },
    {
        "family": "spreadsheet_generation",
        "label": "Spreadsheet Generation",
        "topic": "institutional Excel model",
        "task": "generate a workbook with assumptions, source tab, formulas, scenarios, audit checks, and charts",
        "contexts": ["source data table", "scenario assumptions", "historical financials", "valuation drivers", "audit requirements"],
        "required_tools": ["excel_engine", "python_sandbox"],
        "required_validators": ["excel_validator", "spreadsheet_recalc_check", "citation_validator"],
        "rubric_checks": [
            "uses formulas instead of hard-coded outputs where formulas are expected",
            "includes source, assumptions, scenario, output, and audit tabs",
            "has no broken references and passes reconciliation checks",
            "documents units, dates, and source notes inside the workbook",
        ],
        "requires_citations": True,
        "requires_artifact": True,
    },
    {
        "family": "powerpoint_generation",
        "label": "PowerPoint Generation",
        "topic": "committee deck",
        "task": "generate an institutional presentation with storyline, source notes, charts, appendix, and visual hierarchy",
        "contexts": ["memo summary", "chart data", "investment thesis", "risk register", "appendix tables"],
        "required_tools": ["pptx_engine", "python_sandbox"],
        "required_validators": ["pptx_validator", "citation_validator", "chart_source_note_check"],
        "rubric_checks": [
            "uses slide titles that state conclusions",
            "keeps chart source notes and units visible",
            "uses appendix pages for detail rather than crowding core slides",
            "passes open/render and basic layout validation",
        ],
        "requires_citations": True,
        "requires_artifact": True,
    },
    {
        "family": "word_pdf_memo",
        "label": "Word/PDF Memo",
        "topic": "professional finance memo",
        "task": "generate a cited Word or PDF memo with executive summary, analysis, tables, caveats, and appendix",
        "contexts": ["filing excerpt", "calculation table", "source notes", "risk factors", "chart image"],
        "required_tools": ["docx_pdf_engine", "python_sandbox", "finance_rag"],
        "required_validators": ["docx_pdf_validator", "citation_validator", "financial_formula_validator"],
        "rubric_checks": [
            "puts the recommendation and key risks before detail",
            "cites material claims and calculation sources",
            "keeps tables readable with units and dates",
            "includes caveats and appendix references without hiding bad facts",
        ],
        "requires_citations": True,
        "requires_artifact": True,
    },
    {
        "family": "d3_visual_essay",
        "label": "D3 Visual Essay",
        "topic": "interactive finance visualization",
        "task": "design and implement a D3 visual essay that chooses a non-misleading chart, renders responsively, and validates cleanly",
        "contexts": ["chart dataset", "finance question", "viz canon entry", "source note", "accessibility requirements"],
        "required_tools": ["d3_renderer", "code_sandbox", "python_sandbox"],
        "required_validators": ["d3_renderer", "playwright_render_check", "accessibility_check", "citation_validator"],
        "rubric_checks": [
            "chooses the least misleading chart for the financial question",
            "renders without console errors at desktop and mobile widths",
            "includes reduced-motion behavior and accessible labels",
            "preserves source notes, units, and export path",
        ],
        "requires_citations": True,
        "requires_artifact": True,
    },
    {
        "family": "coding_multilanguage",
        "label": "Multilanguage Coding",
        "topic": "finance/data-viz code repair",
        "task": "repair or implement tested code for data pipelines, numerical finance, D3, or local tool orchestration",
        "contexts": ["failing test log", "source file excerpt", "expected behavior", "sample data", "runtime constraints"],
        "required_tools": ["code_sandbox", "python_sandbox"],
        "required_validators": ["code_sandbox", "unit_test_pass_check", "security_static_check"],
        "rubric_checks": [
            "reproduces the failing behavior before changing code",
            "keeps the fix scoped to the failure and existing style",
            "passes language-specific tests or compiler checks",
            "does not introduce uncontrolled network calls or unsafe file access",
        ],
        "requires_citations": False,
        "requires_artifact": True,
    },
]

SCENARIOS = [
    "base case",
    "downside case",
    "upside case",
    "liquidity stress",
    "covenant stress",
    "refinancing window",
    "margin compression",
    "volume shock",
    "working-capital swing",
    "interest-rate shock",
    "FX translation",
    "commodity input shock",
    "customer concentration",
    "supplier disruption",
    "rating downgrade",
    "duration hedge",
    "curve steepener",
    "curve flattener",
    "M&A synergy case",
    "portfolio reweighting",
    "benchmark attribution",
    "restatement check",
    "filing update",
    "board review",
    "investment committee review",
]

LANGUAGES = ["Python", "Rust", "TypeScript", "JavaScript", "Go", "C", "C++", "Elixir", "SQL", "shell"]


def build_task(spec: dict[str, Any], index: int) -> dict[str, Any]:
    scenario = SCENARIOS[index - 1]
    context = spec["contexts"][(index - 1) % len(spec["contexts"])]
    task_id = f"ws_{spec['family']}_{index:02d}"
    language_clause = ""
    if spec["family"] == "coding_multilanguage":
        language_clause = f" Target language: {LANGUAGES[(index - 1) % len(LANGUAGES)]}."
    prompt = (
        f"{spec['label']} smoke task {index:02d}: Given a {context} in the {scenario} scenario, "
        f"{spec['task']}.{language_clause} Return the final answer or artifact summary with explicit validation evidence."
    )
    return {
        "id": task_id,
        "family": spec["family"],
        "label": spec["label"],
        "split": "eval_only",
        "training_allowed": False,
        "requires_citations": bool(spec["requires_citations"]),
        "requires_artifact": bool(spec["requires_artifact"]),
        "scenario": scenario,
        "context_stub": context,
        "topic": spec["topic"],
        "prompt": prompt,
        "required_tools": list(spec["required_tools"]),
        "required_validators": list(spec["required_validators"]),
        "rubric_checks": list(spec["rubric_checks"]),
        "source_policy": {
            "point_in_time_required": spec["family"] in {"credit_memo", "counterparty_risk", "macro_rates", "sec_xbrl_parsing", "portfolio_risk"},
            "material_claim_citations_required": bool(spec["requires_citations"]),
            "holdout_only": True,
        },
        "release_gate": "local_workstation_smoke_eval",
    }


def build_suite() -> list[dict[str, Any]]:
    return [build_task(spec, index) for spec in FAMILY_SPECS for index in range(1, 26)]


def expected_family_counts(tasks: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(str(task.get("family")) for task in tasks)
    return {spec["family"]: counts.get(spec["family"], 0) for spec in FAMILY_SPECS}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))
    return rows


def audit_suite(tasks: list[dict[str, Any]], hard_prompts: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    hard_prompts = hard_prompts or []
    family_counts = expected_family_counts(tasks)
    ids = [str(task.get("id")) for task in tasks]
    duplicate_ids = sorted([task_id for task_id, count in Counter(ids).items() if count > 1])
    hard_ids = {str(row.get("id")) for row in hard_prompts if row.get("id")}
    overlap = sorted(set(ids).intersection(hard_ids))
    missing_tools = sorted(task["id"] for task in tasks if not task.get("required_tools"))
    missing_validators = sorted(task["id"] for task in tasks if not task.get("required_validators"))
    trainable_rows = sorted(task["id"] for task in tasks if task.get("split") != "eval_only" or task.get("training_allowed") is not False)
    bad_family_counts = {family: count for family, count in family_counts.items() if count != 25}
    validator_counts = Counter(
        validator for task in tasks for validator in task.get("required_validators", [])
    )
    required_validator_markers = {
        "excel_validator",
        "pptx_validator",
        "docx_pdf_validator",
        "d3_renderer",
        "code_sandbox",
        "point_in_time_leakage_check",
        "citation_validator",
    }
    missing_validator_markers = sorted(required_validator_markers.difference(validator_counts))
    failures: list[str] = []
    if len(tasks) != 250:
        failures.append("task_count_not_250")
    if len(family_counts) != 10 or bad_family_counts:
        failures.append("family_mix_not_10_by_25")
    if duplicate_ids:
        failures.append("duplicate_task_ids")
    if overlap:
        failures.append("hard_prompt_id_overlap")
    if missing_tools:
        failures.append("missing_required_tools")
    if missing_validators:
        failures.append("missing_required_validators")
    if trainable_rows:
        failures.append("rows_not_eval_only")
    if missing_validator_markers:
        failures.append("missing_validator_marker_coverage")
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "severity": "pass" if not failures else "fail",
        "failures": failures,
        "metrics": {
            "task_count": len(tasks),
            "family_count": len(family_counts),
            "tasks_per_family": min(family_counts.values()) if family_counts else 0,
            "family_counts": family_counts,
            "duplicate_ids": duplicate_ids,
            "overlap_with_hard_prompts": overlap,
            "missing_tools": missing_tools,
            "missing_validators": missing_validators,
            "trainable_rows": trainable_rows,
            "validator_counts": dict(sorted(validator_counts.items())),
            "missing_validator_marker_coverage": missing_validator_markers,
            "artifact_required_count": sum(1 for task in tasks if task.get("requires_artifact")),
            "citation_required_count": sum(1 for task in tasks if task.get("requires_citations")),
        },
        "decision": (
            "workstation smoke suite is ready for local baseline generation planning"
            if not failures
            else "repair smoke-suite structure before using it as an eval gate"
        ),
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def write_manifest(path: Path, tasks: list[dict[str, Any]], report: dict[str, Any]) -> None:
    manifest = {
        "generated_at": report["generated_at"],
        "task_count": len(tasks),
        "split": "eval_only",
        "training_allowed": False,
        "families": report["metrics"]["family_counts"],
        "report": str(path.parent.parent / "reports/workstation-smoke-suite-2026-06-01.json"),
        "decision": report["decision"],
    }
    write_json(path, manifest)


def write_html(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    families = report["metrics"]["family_counts"]
    family_rows = "".join(
        "<tr>"
        f"<td>{escape(family)}</td>"
        f"<td>{count}</td>"
        f"<td>{'pass' if count == 25 else 'fail'}</td>"
        "</tr>"
        for family, count in families.items()
    )
    validator_rows = "".join(
        "<tr>"
        f"<td>{escape(name)}</td>"
        f"<td>{count}</td>"
        "</tr>"
        for name, count in report["metrics"]["validator_counts"].items()
    )
    failure_items = "".join(f"<li>{escape(item)}</li>" for item in report["failures"]) or "<li>None</li>"
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Workstation Smoke Suite</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1120px)/2))}}main{{max-width:1120px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,50px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
section{{margin:16px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}.pass{{color:#176136;font-weight:700}}.fail{{color:#8a1f1f;font-weight:700}}nav a{{color:#dce9ff;margin-right:12px}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}nav{{display:none}}}}
@media (prefers-reduced-motion:no-preference){{section{{transition:background .2s ease}}section:target{{background:#fffdf4}}}}
</style></head><body>
<header><div>{escape(str(report['generated_at']))}</div><h1>Workstation Smoke Suite</h1><p>Deterministic 250-task local baseline suite for finance reasoning, deliverables, D3, code, filings, and macro/rates evaluation.</p><nav><a href="#verdict">Verdict</a><a href="#families">Families</a><a href="#validators">Validators</a></nav></header>
<main>
<section id="verdict"><h2>Verdict</h2><div class="metrics">
<div class="metric"><b>Severity</b><br><span class="{escape(report['severity'])}">{escape(report['severity'])}</span></div>
<div class="metric"><b>Tasks</b><br>{report['metrics']['task_count']}</div>
<div class="metric"><b>Families</b><br>{report['metrics']['family_count']}</div>
<div class="metric"><b>Failures</b><br>{len(report['failures'])}</div>
</div><p>{escape(report['decision'])}</p><h3>Failure Markers</h3><ul>{failure_items}</ul></section>
<section id="families"><h2>Family Coverage</h2><table><thead><tr><th>Family</th><th>Tasks</th><th>Status</th></tr></thead><tbody>{family_rows}</tbody></table></section>
<section id="validators"><h2>Validator Coverage</h2><table><thead><tr><th>Validator</th><th>Referenced Tasks</th></tr></thead><tbody>{validator_rows}</tbody></table></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hard-prompts", type=Path, default=Path("eval/hard_prompts.jsonl"))
    parser.add_argument("--output-jsonl", type=Path, default=Path("eval/workstation_smoke_suite.jsonl"))
    parser.add_argument("--output-manifest", type=Path, default=Path("eval/workstation_smoke_suite_manifest.json"))
    parser.add_argument("--report-json", type=Path, default=Path("reports/workstation-smoke-suite-2026-06-01.json"))
    parser.add_argument("--report-html", type=Path, default=Path("reports/workstation-smoke-suite-2026-06-01.html"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tasks = build_suite()
    hard_prompts = read_jsonl(args.hard_prompts)
    report = audit_suite(tasks, hard_prompts)
    write_jsonl(args.output_jsonl, tasks)
    write_manifest(args.output_manifest, tasks, report)
    write_json(args.report_json, report)
    write_html(args.report_html, report)
    print(
        json.dumps(
            {
                "severity": report["severity"],
                "task_count": report["metrics"]["task_count"],
                "family_count": report["metrics"]["family_count"],
                "failures": report["failures"],
            },
            indent=2,
        )
    )
    return 0 if report["severity"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
