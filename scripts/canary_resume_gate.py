#!/usr/bin/env python3
"""Gate local canary execution on consecutive clean preflights and rollup state."""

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


def plan_sort_key(plan: dict[str, Any]) -> str:
    return str(plan.get("generated_at") or plan.get("_path") or "")


def plan_is_clean(plan: dict[str, Any]) -> bool:
    audit = plan.get("system_audit") if isinstance(plan.get("system_audit"), dict) else {}
    return (
        bool(plan.get("safe_to_run"))
        and audit.get("severity") == "pass"
        and not audit.get("training_processes")
        and not audit.get("high_cpu_processes")
    )


def consecutive_clean_count(plans: list[dict[str, Any]]) -> int:
    count = 0
    for plan in reversed(plans):
        if not plan_is_clean(plan):
            break
        count += 1
    return count


def build_report(
    plan_paths: list[Path],
    rollup_path: Path,
    required_consecutive_safe: int = 2,
) -> dict[str, Any]:
    plans = sorted((load_json(path) for path in plan_paths), key=plan_sort_key)
    rollup = load_json(rollup_path)
    clean_count = consecutive_clean_count(plans)
    latest_plan = plans[-1] if plans else {}
    reasons: list[str] = []
    if not plans:
        reasons.append("no live-guard plans provided")
    if clean_count < required_consecutive_safe:
        reasons.append(f"need {required_consecutive_safe} consecutive safe live-guard plans")
    if rollup.get("decision") != "resume_mlx":
        reasons.append(f"contention rollup decision is {rollup.get('decision')}")
    audit = latest_plan.get("system_audit") if isinstance(latest_plan.get("system_audit"), dict) else {}
    if audit.get("training_processes"):
        reasons.append("latest live-guard plan has active training processes")
    if audit.get("high_cpu_processes"):
        reasons.append("latest live-guard plan has high CPU processes")
    decision = "hold_mlx" if reasons else "execute_canary_allowed"
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "decision": decision,
        "required_consecutive_safe": required_consecutive_safe,
        "consecutive_safe_plans": clean_count,
        "plan_count": len(plans),
        "latest_plan": {
            "path": str(latest_plan.get("_path") or ""),
            "generated_at": latest_plan.get("generated_at"),
            "safe_to_run": latest_plan.get("safe_to_run"),
            "planned_jobs": latest_plan.get("planned_jobs"),
            "completed_before": latest_plan.get("completed_before"),
            "system_audit": latest_plan.get("system_audit", {}),
        },
        "rollup": {
            "path": str(rollup.get("_path") or ""),
            "decision": rollup.get("decision"),
            "audit_count": rollup.get("audit_count"),
            "latest": rollup.get("latest", {}),
        },
        "reasons": reasons,
        "boundary": "Decision gate only. This script does not run MLX generation, merge data, fuse, or spend API budget.",
    }


def write_html(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    reasons = "".join(f"<li>{escape(reason)}</li>" for reason in report["reasons"]) or "<li>None</li>"
    latest_audit = report["latest_plan"].get("system_audit") or {}
    high_cpu = latest_audit.get("high_cpu_processes") or []
    high_cpu_rows = "".join(
        "<tr>"
        f"<td>{escape(str(item.get('command') or 'unknown'))}</td>"
        f"<td>{escape(str(item.get('cpu') or ''))}</td>"
        f"<td>{escape(str(item.get('sample_index') or ''))}</td>"
        "</tr>"
        for item in high_cpu
        if isinstance(item, dict)
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Canary Resume Gate</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1040px)/2))}}main{{max-width:1040px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,50px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
section{{margin:16px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}code{{background:#eef2f7;border:1px solid #dbe3ed;border-radius:5px;padding:1px 4px;font:12px/1.45 ui-monospace,Menlo,Consolas,monospace;overflow-wrap:anywhere}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(str(report['generated_at']))}</div><h1>Canary Resume Gate</h1><p>{escape(report['boundary'])}</p></header>
<main>
<div class="metrics">
<div class="metric"><b>Decision</b><br>{escape(report['decision'])}</div>
<div class="metric"><b>Consecutive Clean</b><br>{report['consecutive_safe_plans']} / {report['required_consecutive_safe']}</div>
<div class="metric"><b>Rollup</b><br>{escape(str(report['rollup'].get('decision')))}</div>
</div>
<section><h2>Reasons</h2><ul>{reasons}</ul></section>
<section><h2>Latest Plan</h2><p><code>{escape(report['latest_plan'].get('path') or '')}</code></p><p>safe_to_run: <code>{escape(str(report['latest_plan'].get('safe_to_run')))}</code>; planned_jobs: <code>{escape(str(report['latest_plan'].get('planned_jobs')))}</code>; completed_before: <code>{escape(str(report['latest_plan'].get('completed_before')))}</code></p></section>
<section><h2>Latest High CPU</h2><table><thead><tr><th>Command</th><th>CPU</th><th>Sample</th></tr></thead><tbody>{high_cpu_rows or '<tr><td colspan="3">None</td></tr>'}</tbody></table></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, action="append", required=True)
    parser.add_argument("--rollup", type=Path, required=True)
    parser.add_argument("--required-consecutive-safe", type=int, default=2)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-html", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_report(args.plan, args.rollup, required_consecutive_safe=args.required_consecutive_safe)
    write_json(args.output_json, report)
    if args.output_html:
        write_html(args.output_html, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["decision"] == "execute_canary_allowed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
