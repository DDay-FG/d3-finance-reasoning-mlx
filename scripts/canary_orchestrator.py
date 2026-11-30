#!/usr/bin/env python3
"""Decision-only controller for the guarded workstation canary chain."""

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


def merge_rollup_inputs(*groups: list[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for item in group:
            if item not in seen:
                merged.append(item)
                seen.add(item)
    return merged


def build_canary_command(
    *,
    suite: Path,
    output_generations: Path,
    report_json: Path,
    report_html: Path,
    live_audit_output: Path,
    cpu_threshold: float,
    execute: bool,
) -> list[str]:
    command = [
        "python3",
        "scripts/workstation_smoke_canary.py",
        "--suite",
        str(suite),
        "--output-generations",
        str(output_generations),
        "--report-json",
        str(report_json),
        "--report-html",
        str(report_html),
        "--live-system-audit",
        "--live-system-audit-output",
        str(live_audit_output),
        "--cpu-threshold",
        str(cpu_threshold),
    ]
    command.append("--execute" if execute else "--dry-run")
    return command


def build_report(
    *,
    plan: dict[str, Any],
    rollup: dict[str, Any],
    resume_gate: dict[str, Any],
    execute_requested: bool,
) -> dict[str, Any]:
    resume_allowed = resume_gate.get("decision") == "execute_canary_allowed"
    rollup_allowed = rollup.get("decision") == "resume_mlx"
    plan_safe = bool(plan.get("safe_to_run"))
    blockers: list[str] = []
    if not plan_safe:
        blockers.append("latest live-guard plan is not safe")
    if not rollup_allowed:
        blockers.append(f"contention rollup decision is {rollup.get('decision')}")
    if not resume_allowed:
        blockers.append(f"resume gate decision is {resume_gate.get('decision')}")

    canary_execute_allowed = not blockers
    will_execute = canary_execute_allowed and execute_requested
    if will_execute:
        decision = "execute_canary"
    elif canary_execute_allowed:
        decision = "ready_dry_run"
    else:
        decision = "hold"

    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "decision": decision,
        "actions": {
            "canary_execute_allowed": canary_execute_allowed,
            "execute_requested": will_execute,
            "will_execute": will_execute,
        },
        "blockers": blockers,
        "plan": {
            "path": plan.get("_path"),
            "safe_to_run": plan.get("safe_to_run"),
            "planned_jobs": plan.get("planned_jobs"),
            "completed_before": plan.get("completed_before"),
            "status": plan.get("status"),
        },
        "rollup": {
            "path": rollup.get("_path"),
            "decision": rollup.get("decision"),
            "audit_count": rollup.get("audit_count"),
        },
        "resume_gate": {
            "path": resume_gate.get("_path"),
            "decision": resume_gate.get("decision"),
            "consecutive_safe_plans": resume_gate.get("consecutive_safe_plans"),
            "required_consecutive_safe": resume_gate.get("required_consecutive_safe"),
        },
        "boundary": "Decision-only controller. It does not run MLX unless a caller separately invokes an explicit execute command.",
    }


def write_html(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    blockers = "".join(f"<li>{escape(item)}</li>" for item in report["blockers"]) or "<li>None</li>"
    rows = "".join(
        f"<tr><td>{escape(section)}</td><td><code>{escape(str(item.get('path') or ''))}</code></td><td>{escape(str(item.get('decision') or item.get('safe_to_run') or ''))}</td></tr>"
        for section, item in [
            ("plan", report["plan"]),
            ("rollup", report["rollup"]),
            ("resume_gate", report["resume_gate"]),
        ]
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Canary Orchestrator Decision</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1040px)/2))}}main{{max-width:1040px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,50px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
section{{margin:16px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}code{{background:#eef2f7;border:1px solid #dbe3ed;border-radius:5px;padding:1px 4px;font:12px/1.45 ui-monospace,Menlo,Consolas,monospace;overflow-wrap:anywhere}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(str(report['generated_at']))}</div><h1>Canary Orchestrator Decision</h1><p>{escape(report['boundary'])}</p></header>
<main>
<div class="metrics">
<div class="metric"><b>Decision</b><br>{escape(report['decision'])}</div>
<div class="metric"><b>Allowed</b><br>{str(report['actions']['canary_execute_allowed']).lower()}</div>
<div class="metric"><b>Will Execute</b><br>{str(report['actions']['will_execute']).lower()}</div>
</div>
<section><h2>Blockers</h2><ul>{blockers}</ul></section>
<section><h2>Inputs</h2><table><thead><tr><th>Item</th><th>Path</th><th>State</th></tr></thead><tbody>{rows}</tbody></table></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--rollup", type=Path, required=True)
    parser.add_argument("--resume-gate", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-html", type=Path)
    parser.add_argument("--execute", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_report(
        plan=load_json(args.plan),
        rollup=load_json(args.rollup),
        resume_gate=load_json(args.resume_gate),
        execute_requested=args.execute,
    )
    write_json(args.output_json, report)
    if args.output_html:
        write_html(args.output_html, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["decision"] != "hold" else 1


if __name__ == "__main__":
    raise SystemExit(main())
