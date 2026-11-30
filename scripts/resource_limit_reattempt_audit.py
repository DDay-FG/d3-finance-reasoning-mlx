#!/usr/bin/env python3
"""Audit whether prior MLX training ceilings should be reattempted."""

from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path
import time
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    payload["_path"] = str(path)
    return payload


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def metric(report: dict[str, Any], name: str, default: Any = None) -> Any:
    metrics = report.get("metrics")
    if isinstance(metrics, dict) and name in metrics:
        return metrics[name]
    return report.get(name, default)


def count_resource_limit_events(paths: list[Path]) -> int:
    total = 0
    for path in paths:
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        total += text.count("Resource limit (499000) exceeded")
    return total


def blocker_labels(rollup: dict[str, Any]) -> list[str]:
    labels: list[str] = []
    for item in rollup.get("blockers") or []:
        if not isinstance(item, dict):
            continue
        key = str(item.get("process_key") or "unknown")
        latest = item.get("latest_cpu")
        if latest is None:
            labels.append(key)
        else:
            labels.append(f"{key} latest_cpu={latest}")
    return labels


def build_report(
    *,
    contention_rollup: Path,
    smoke_readiness: Path,
    post_smoke_gate: Path,
    tail_budget_audit: Path,
    reasoning_audit: Path,
    training_decision: Path,
    resource_logs: list[Path],
) -> dict[str, Any]:
    rollup = load_json(contention_rollup)
    readiness = load_json(smoke_readiness)
    post_smoke = load_json(post_smoke_gate)
    tail = load_json(tail_budget_audit)
    reasoning = load_json(reasoning_audit)
    training = load_json(training_decision)

    system_clean = rollup.get("decision") == "resume_mlx" and readiness.get("actions", {}).get("attached_smoke_allowed") is True
    tail_pass = tail.get("severity") == "pass"
    reasoning_pass = reasoning.get("severity") == "pass"
    candidate_trainable = tail_pass and reasoning_pass
    resource_limit_events = count_resource_limit_events(resource_logs)

    bounded_32_allowed = bool(system_clean and candidate_trainable and post_smoke.get("decision") == "hold_for_smoke_completion")
    if bounded_32_allowed:
        decision = "reattempt_bounded_32_layer_smoke_only"
        num_layers_32_status = "reattempt_bounded_smoke"
    elif rollup.get("decision") != "resume_mlx":
        decision = "hold_all_reattempts_for_clean_window"
        num_layers_32_status = "hold_for_clean_window"
    else:
        decision = "hold_for_candidate_or_gate_evidence"
        num_layers_32_status = "hold_for_gate_evidence"

    max_token_length = metric(tail, "max_token_length")
    over_max_rows = int(metric(tail, "over_max_seq_rows", 0) or 0)
    answer_tail_risk_rows = int(metric(tail, "answer_tail_risk_rows", 0) or 0)
    missing_think_rows = int(metric(reasoning, "missing_think_rows", 0) or 0)
    short_reasoning_rows = int(metric(reasoning, "short_reasoning_rows", 0) or 0)

    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "decision": decision,
        "actions": {
            "bounded_32_layer_smoke_allowed": bounded_32_allowed,
            "reattempt_64_layers_allowed": False,
            "raise_sequence_length_allowed": False,
            "long_training_allowed": False,
            "fusion_allowed": False,
            "api_judging_allowed": False,
            "local_validation_allowed": bool(post_smoke.get("actions", {}).get("local_validation_allowed")),
        },
        "blockers": blocker_labels(rollup),
        "resource_limit_events": resource_limit_events,
        "limits": {
            "sequence_length_1152": {
                "status": "keep_ceiling",
                "evidence": (
                    f"tail budget severity={tail.get('severity')}; max_token_length={max_token_length}; "
                    f"over_max_seq_rows={over_max_rows}; answer_tail_risk_rows={answer_tail_risk_rows}"
                ),
                "decision": "Do not raise max_seq_length above 1152 without a new clean probe that proves backward memory safety.",
            },
            "num_layers_64": {
                "status": "do_not_reattempt",
                "evidence": f"resource_limit_events_in_logs={resource_limit_events}; current_rollup={rollup.get('decision')}",
                "decision": "Do not reattempt all-layer LoRA from noisy or unchanged evidence; the bounded 32-layer smoke is the only next training lane.",
            },
            "num_layers_32": {
                "status": num_layers_32_status,
                "evidence": f"readiness={readiness.get('decision')}; attached_smoke_allowed={readiness.get('actions', {}).get('attached_smoke_allowed')}",
                "decision": "Run only the bounded v2.8 32-layer smoke after a fresh clean readiness gate.",
            },
            "reasoning_data_quality": {
                "status": "pass" if reasoning_pass else "hold",
                "evidence": f"reasoning severity={reasoning.get('severity')}; missing_think_rows={missing_think_rows}; short_reasoning_rows={short_reasoning_rows}",
                "decision": "Do not use data quality as a reason to reopen resource ceilings; it only clears the bounded v2.8 candidate.",
            },
        },
        "inputs": {
            "contention_rollup": str(contention_rollup),
            "smoke_readiness": str(smoke_readiness),
            "post_smoke_gate": str(post_smoke_gate),
            "tail_budget_audit": str(tail_budget_audit),
            "reasoning_audit": str(reasoning_audit),
            "training_decision": str(training_decision),
            "resource_logs": [str(path) for path in resource_logs],
        },
        "source_decisions": {
            "contention_rollup": rollup.get("decision"),
            "smoke_readiness": readiness.get("decision"),
            "post_smoke_gate": post_smoke.get("decision"),
            "training_decision": training.get("decision"),
        },
        "next_steps": [
            "rerun smoke readiness after a clean system window",
            "launch only the bounded v2.8 32-layer seq1152 smoke if attached_smoke_ready",
            "do not raise sequence length, reattempt 64 layers, fuse, serve, or spend API budget from current evidence",
        ],
        "boundary": "Decision-only resource-limit audit. It does not run MLX, mutate adapters, fuse, serve, or spend API budget.",
    }


def write_html(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    blockers = "".join(f"<li>{escape(item)}</li>" for item in report["blockers"]) or "<li>None</li>"
    rows = "".join(
        "<tr>"
        f"<td>{escape(name)}</td>"
        f"<td>{escape(str(item['status']))}</td>"
        f"<td>{escape(str(item['evidence']))}</td>"
        f"<td>{escape(str(item['decision']))}</td>"
        "</tr>"
        for name, item in report["limits"].items()
    )
    next_steps = "".join(f"<li>{escape(item)}</li>" for item in report["next_steps"])
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Resource Limit Reattempt Audit</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1120px)/2))}}main{{max-width:1120px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,50px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
section{{margin:16px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}code{{background:#eef2f7;border:1px solid #dbe3ed;border-radius:5px;padding:1px 4px;font:12px/1.45 ui-monospace,Menlo,Consolas,monospace;overflow-wrap:anywhere}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(str(report['generated_at']))}</div><h1>Resource Limit Reattempt Audit</h1><p>{escape(report['boundary'])}</p></header>
<main>
<div class="metrics">
<div class="metric"><b>Decision</b><br>{escape(report['decision'])}</div>
<div class="metric"><b>32L Smoke</b><br>{escape(str(report['actions']['bounded_32_layer_smoke_allowed']))}</div>
<div class="metric"><b>64L Retry</b><br>{escape(str(report['actions']['reattempt_64_layers_allowed']))}</div>
<div class="metric"><b>Raise Seq</b><br>{escape(str(report['actions']['raise_sequence_length_allowed']))}</div>
</div>
<section><h2>Blockers</h2><ul>{blockers}</ul></section>
<section><h2>Limit Decisions</h2><table><thead><tr><th>Limit</th><th>Status</th><th>Evidence</th><th>Decision</th></tr></thead><tbody>{rows}</tbody></table></section>
<section><h2>Next Steps</h2><ol>{next_steps}</ol></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contention-rollup", type=Path, required=True)
    parser.add_argument("--smoke-readiness", type=Path, required=True)
    parser.add_argument("--post-smoke-gate", type=Path, required=True)
    parser.add_argument("--tail-budget-audit", type=Path, required=True)
    parser.add_argument("--reasoning-audit", type=Path, required=True)
    parser.add_argument("--training-decision", type=Path, required=True)
    parser.add_argument("--resource-log", type=Path, action="append", default=[])
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-html", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_report(
        contention_rollup=args.contention_rollup,
        smoke_readiness=args.smoke_readiness,
        post_smoke_gate=args.post_smoke_gate,
        tail_budget_audit=args.tail_budget_audit,
        reasoning_audit=args.reasoning_audit,
        training_decision=args.training_decision,
        resource_logs=args.resource_log,
    )
    write_json(args.output_json, report)
    if args.output_html:
        write_html(args.output_html, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
