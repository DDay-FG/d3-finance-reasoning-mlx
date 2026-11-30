#!/usr/bin/env python3
"""Adversarial audit of current model-improvement assumptions and repair-data readiness."""

from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path
import time
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def ledger_bytes(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0


def finding(
    item_id: str,
    severity: str,
    status: str,
    claim: str,
    evidence: str,
    decision: str,
) -> dict[str, Any]:
    return {
        "id": item_id,
        "severity": severity,
        "status": status,
        "claim": claim,
        "evidence": evidence,
        "decision": decision,
    }


def build_report(
    canary_analysis: Path,
    repair_report: Path,
    semantic_gate: Path,
    contention_rollup: Path,
    cost_ledger: Path,
    candidate_manifest: Path | None = None,
    candidate_data_audit: Path | None = None,
    candidate_tail_budget_audit: Path | None = None,
    candidate_reasoning_audit: Path | None = None,
) -> dict[str, Any]:
    canary = load_json(canary_analysis)
    repair = load_json(repair_report)
    gate = load_json(semantic_gate)
    rollup = load_json(contention_rollup)
    manifest = load_json(candidate_manifest) if candidate_manifest else {}
    data_audit = load_json(candidate_data_audit) if candidate_data_audit else {}
    tail_budget_audit = load_json(candidate_tail_budget_audit) if candidate_tail_budget_audit else {}
    reasoning_audit = load_json(candidate_reasoning_audit) if candidate_reasoning_audit else {}
    ledger_size = ledger_bytes(cost_ledger)

    findings: list[dict[str, Any]] = []
    canary_complete = canary.get("status") == "complete" and int(canary.get("missing_jobs") or 0) == 0
    gate_pass = gate.get("severity") == "pass" and not gate.get("violations")
    exact_overlaps = repair.get("exact_prompt_overlaps") or []
    repair_rows = int(repair.get("rows") or 0)
    rollup_decision = rollup.get("decision")
    latest_training = rollup.get("latest", {}).get("training_processes") or []
    data_audit_severity = data_audit.get("severity")
    data_audit_pass = candidate_data_audit is None or data_audit_severity == "pass"
    tail_budget_severity = tail_budget_audit.get("severity")
    tail_budget_pass = candidate_tail_budget_audit is None or tail_budget_severity == "pass"
    tail_budget_metrics = tail_budget_audit.get("metrics") or {}
    reasoning_severity = reasoning_audit.get("severity")
    reasoning_metrics = reasoning_audit.get("metrics") or {}
    accepted_repair_rows = manifest.get("accepted_repair_rows")
    dropped_prompt_duplicates = manifest.get("dropped_prompt_duplicates")
    repeated_contention_blockers = [
        str(item.get("process_key"))
        for item in rollup.get("blockers") or []
        if isinstance(item, dict) and int(item.get("seen_in_audits") or 0) >= 3 and item.get("process_key")
    ]

    if not canary_complete:
        findings.append(
            finding(
                "incomplete_canary_blocks_merge",
                "high",
                "open",
                "A partial canary cannot justify retraining or fusion decisions.",
                f"Canary status {canary.get('status')} with {canary.get('completed_jobs')} completed and {canary.get('missing_jobs')} missing jobs.",
                "Keep repair rows staged until the remaining canary jobs complete and are analyzed.",
            )
        )

    if rollup_decision == "hold_mlx":
        blocker_summary = ", ".join(
            f"{item.get('process_key')} max {item.get('max_cpu')}%"
            for item in (rollup.get("blockers") or [])[:3]
            if isinstance(item, dict)
        )
        findings.append(
            finding(
                "contention_is_not_model_failure",
                "medium",
                "evidence_backed",
                "Current canary hold is a system-contention decision, not a model-quality conclusion.",
                f"Rollup decision hold_mlx across {rollup.get('audit_count')} audits; blockers: {blocker_summary or 'none'}; latest training processes: {len(latest_training)}.",
                "Do not downgrade the model or alter training assumptions because generation was not run.",
            )
        )
        if repeated_contention_blockers:
            findings.append(
                finding(
                    "repeated_contention_requires_clean_window_for_limit_retest",
                    "high",
                    "open",
                    "Repeated external contention prevents a fair retest of training-limit assumptions.",
                    f"Repeated blockers across at least 3 audits: {', '.join(repeated_contention_blockers)}.",
                    "Reopen prior viability assumptions only after a clean-window smoke or probe, not from held-system evidence.",
                )
            )

    if not gate_pass:
        findings.append(
            finding(
                "semantic_gate_blocks_merge",
                "critical",
                "blocked",
                "Repair rows are not trainable unless the semantic gate passes.",
                f"Semantic gate severity {gate.get('severity')} with {len(gate.get('violations') or [])} violations.",
                "Do not merge the repair shard into any training split.",
            )
        )
    elif repair_rows:
        findings.append(
            finding(
                "repair_gate_passed_but_staged",
                "medium",
                "staged",
                "The repair shard passed source-registry checks but still needs merge-context evidence.",
                f"Repair rows {repair_rows}; exact prompt overlaps {len(exact_overlaps)}; gate severity pass.",
                "Hold for v2.1 merge policy after the full canary identifies the broader failure pattern.",
            )
        )

    if candidate_manifest and accepted_repair_rows is not None:
        accepted = int(accepted_repair_rows or 0)
        dropped = int(dropped_prompt_duplicates or 0)
        if dropped:
            findings.append(
                finding(
                    "candidate_manifest_limits_incremental_signal",
                    "medium",
                    "evidence_backed",
                    "The candidate manifest narrows the real incremental training signal.",
                    f"Manifest accepted {accepted} repair rows and dropped {dropped} prompt duplicates.",
                    "Interpret candidate impact from accepted rows, not from the pre-merge shard row count.",
                )
            )

    if candidate_data_audit:
        if data_audit_pass:
            findings.append(
                finding(
                    "candidate_data_quality_passed",
                    "low",
                    "closed",
                    "The candidate training split passed the severe data-quality audit.",
                    f"Data-audit severity is {data_audit_severity}.",
                    "Candidate data quality does not currently block a clean-system smoke.",
                )
            )
        else:
            findings.append(
                finding(
                    "candidate_data_quality_blocks_merge",
                    "critical",
                    "blocked",
                    "Candidate training data must not be used when the severe data-quality audit is not pass.",
                    f"Data-audit severity is {data_audit_severity}.",
                    "Fix or quarantine data-quality failures before any smoke, merge, or continuation training.",
                )
            )

    if candidate_tail_budget_audit:
        if tail_budget_pass:
            findings.append(
                finding(
                    "candidate_tail_budget_passed",
                    "low",
                    "closed",
                    "The candidate training split fits the verified sequence budget.",
                    (
                        f"Tail-budget severity is {tail_budget_severity}; "
                        f"over-max rows {tail_budget_metrics.get('over_max_seq_rows')}; "
                        f"answer-tail risk rows {tail_budget_metrics.get('answer_tail_risk_rows')}."
                    ),
                    "Candidate sequence length does not currently block a clean-system smoke.",
                )
            )
        else:
            findings.append(
                finding(
                    "candidate_tail_budget_blocks_smoke",
                    "critical",
                    "blocked",
                    "Candidate training data must not be used when tokenizer evidence shows answer-tail truncation risk.",
                    (
                        f"Tail-budget severity is {tail_budget_severity}; "
                        f"over-max rows {tail_budget_metrics.get('over_max_seq_rows')}; "
                        f"answer-tail risk rows {tail_budget_metrics.get('answer_tail_risk_rows')}; "
                        f"dropped answer-tail tokens {tail_budget_metrics.get('answer_tail_dropped_tokens')}."
                    ),
                    "Repair, filter, or quarantine sequence-unsafe rows before any smoke, merge, or continuation training.",
                )
            )

    if candidate_reasoning_audit:
        if reasoning_severity == "pass":
            findings.append(
                finding(
                    "candidate_reasoning_scaffold_passed",
                    "low",
                    "closed",
                    "The candidate training split has explicit reasoning scaffolds on audited rows.",
                    (
                        f"Reasoning audit severity is pass; missing-think rows "
                        f"{reasoning_metrics.get('missing_think_rows')}; short-reasoning rows "
                        f"{reasoning_metrics.get('short_reasoning_rows')}."
                    ),
                    "Reasoning scaffold coverage does not currently need review.",
                )
            )
        else:
            findings.append(
                finding(
                    "candidate_reasoning_scaffold_warn",
                    "medium",
                    "review",
                    "Some candidate rows lack explicit reasoning scaffolds or have thin reasoning spans.",
                    (
                        f"Reasoning audit severity is {reasoning_severity}; missing-think rows "
                        f"{reasoning_metrics.get('missing_think_rows')}; short-reasoning rows "
                        f"{reasoning_metrics.get('short_reasoning_rows')}; short-answer rows "
                        f"{reasoning_metrics.get('short_answer_rows')}."
                    ),
                    "Review before long training; this warning does not by itself block a bounded smoke.",
                )
            )

    if exact_overlaps:
        findings.append(
            finding(
                "exact_prompt_overlap_blocks_merge",
                "critical",
                "blocked",
                "Native held-out canary prompts must not be copied into training.",
                f"Exact overlap row ids: {', '.join(str(item) for item in exact_overlaps)}.",
                "Quarantine overlapping rows.",
            )
        )

    if ledger_size == 0:
        findings.append(
            finding(
                "api_budget_preserved",
                "low",
                "closed",
                "No eval/API spend occurred in this lane.",
                f"{cost_ledger} is {ledger_size} bytes.",
                "Keep API judging deferred until local candidates are narrowed.",
            )
        )
    else:
        findings.append(
            finding(
                "api_budget_nonzero",
                "medium",
                "review",
                "The eval/API ledger is no longer empty.",
                f"{cost_ledger} is {ledger_size} bytes.",
                "Review spend before any further API judging.",
            )
        )

    candidate_data_trainable = (
        canary_complete and gate_pass and data_audit_pass and tail_budget_pass and not exact_overlaps and repair_rows > 0
    )
    training_merge_allowed = candidate_data_trainable and rollup_decision != "hold_mlx"
    if not gate_pass or not data_audit_pass or not tail_budget_pass or exact_overlaps:
        decision = "repair_data_not_trainable"
    elif not canary_complete or rollup_decision == "hold_mlx":
        decision = "hold_and_collect_more_evidence"
    elif training_merge_allowed:
        decision = "merge_candidate_ready"
    else:
        decision = "no_repair_rows"

    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "decision": decision,
        "training_merge_allowed": training_merge_allowed,
        "inputs": {
            "canary_analysis": str(canary_analysis),
            "repair_report": str(repair_report),
            "semantic_gate": str(semantic_gate),
            "contention_rollup": str(contention_rollup),
            "cost_ledger": str(cost_ledger),
            "candidate_manifest": str(candidate_manifest) if candidate_manifest else None,
            "candidate_data_audit": str(candidate_data_audit) if candidate_data_audit else None,
            "candidate_tail_budget_audit": str(candidate_tail_budget_audit) if candidate_tail_budget_audit else None,
            "candidate_reasoning_audit": str(candidate_reasoning_audit) if candidate_reasoning_audit else None,
        },
        "metrics": {
            "canary_status": canary.get("status"),
            "canary_completed_jobs": canary.get("completed_jobs"),
            "canary_missing_jobs": canary.get("missing_jobs"),
            "repair_rows": repair_rows,
            "exact_prompt_overlaps": len(exact_overlaps),
            "semantic_gate": gate.get("severity"),
            "contention_decision": rollup_decision,
            "api_ledger_bytes": ledger_size,
            "manifest_input_repair_rows": manifest.get("input_repair_rows"),
            "manifest_accepted_repair_rows": accepted_repair_rows,
            "manifest_dropped_prompt_duplicates": dropped_prompt_duplicates,
            "candidate_data_audit": data_audit_severity,
            "candidate_tail_budget_audit": tail_budget_severity,
            "candidate_tail_budget_over_max_seq_rows": tail_budget_metrics.get("over_max_seq_rows"),
            "candidate_tail_budget_answer_tail_risk_rows": tail_budget_metrics.get("answer_tail_risk_rows"),
            "candidate_reasoning_audit": reasoning_severity,
            "candidate_reasoning_missing_think_rows": reasoning_metrics.get("missing_think_rows"),
            "candidate_reasoning_short_reasoning_rows": reasoning_metrics.get("short_reasoning_rows"),
            "candidate_data_trainable": candidate_data_trainable,
            "repeated_contention_blockers": repeated_contention_blockers,
        },
        "findings": findings,
        "boundary": "This audit can stage decisions and blockers, but it does not merge training data, run MLX, or spend API budget.",
    }


def write_html(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    finding_rows = "".join(
        "<tr>"
        f"<td>{escape(item['severity'])}</td>"
        f"<td>{escape(item['status'])}</td>"
        f"<td>{escape(item['id'])}</td>"
        f"<td>{escape(item['claim'])}</td>"
        f"<td>{escape(item['decision'])}</td>"
        "</tr>"
        for item in report["findings"]
    )
    metric_cards = "".join(
        f"<div class=\"metric\"><b>{escape(str(key))}</b><br>{escape(str(value))}</div>"
        for key, value in report["metrics"].items()
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Adversarial Assumption Audit</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1120px)/2))}}main{{max-width:1120px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,50px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
section{{margin:16px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}code{{background:#eef2f7;border:1px solid #dbe3ed;border-radius:5px;padding:1px 4px;font:12px/1.45 ui-monospace,Menlo,Consolas,monospace;overflow-wrap:anywhere}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(str(report['generated_at']))}</div><h1>Adversarial Assumption Audit</h1><p>{escape(report['boundary'])}</p></header>
<main>
<div class="metrics"><div class="metric"><b>Decision</b><br>{escape(report['decision'])}</div><div class="metric"><b>Merge Allowed</b><br>{str(report['training_merge_allowed']).lower()}</div>{metric_cards}</div>
<section><h2>Findings</h2><table><thead><tr><th>Severity</th><th>Status</th><th>ID</th><th>Claim</th><th>Decision</th></tr></thead><tbody>{finding_rows}</tbody></table></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canary-analysis", type=Path, required=True)
    parser.add_argument("--repair-report", type=Path, required=True)
    parser.add_argument("--semantic-gate", type=Path, required=True)
    parser.add_argument("--contention-rollup", type=Path, required=True)
    parser.add_argument("--cost-ledger", type=Path, default=Path("cost_ledger_eval.jsonl"))
    parser.add_argument("--candidate-manifest", type=Path)
    parser.add_argument("--candidate-data-audit", type=Path)
    parser.add_argument("--candidate-tail-budget-audit", type=Path)
    parser.add_argument("--candidate-reasoning-audit", type=Path)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-html", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_report(
        canary_analysis=args.canary_analysis,
        repair_report=args.repair_report,
        semantic_gate=args.semantic_gate,
        contention_rollup=args.contention_rollup,
        cost_ledger=args.cost_ledger,
        candidate_manifest=args.candidate_manifest,
        candidate_data_audit=args.candidate_data_audit,
        candidate_tail_budget_audit=args.candidate_tail_budget_audit,
        candidate_reasoning_audit=args.candidate_reasoning_audit,
    )
    write_json(args.output_json, report)
    if args.output_html:
        write_html(args.output_html, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
