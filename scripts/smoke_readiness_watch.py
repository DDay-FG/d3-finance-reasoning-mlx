#!/usr/bin/env python3
"""Decision-only clean-window watcher for attached LoRA smoke readiness."""

from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path
import time
from typing import Any

try:
    from scripts import smoke_config_readiness
    from scripts import smoke_retry_orchestrator
except ModuleNotFoundError:  # pragma: no cover - direct script execution fallback
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts import smoke_config_readiness
    from scripts import smoke_retry_orchestrator


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def build_report(
    *,
    system_audit: Path,
    candidate_data_audit: Path,
    config_path: Path,
    resume_adapter_file: Path,
    adapter_dir: Path,
    log_output: Path,
) -> dict[str, Any]:
    readiness = smoke_config_readiness.build_report(
        system_audit=system_audit,
        candidate_data_audit=candidate_data_audit,
        config_path=config_path,
        resume_adapter_file=resume_adapter_file,
        adapter_dir=adapter_dir,
        log_output=log_output,
    )
    attached_allowed = bool(readiness["actions"]["attached_smoke_allowed"])
    if attached_allowed:
        decision = "attached_smoke_ready_no_execute"
    else:
        decision = readiness["decision"]
    next_steps = [
        "do not launch from this watcher; use the readiness launch command only after confirming the clean window",
        "keep API judging, fusion, and long training blocked until smoke evidence exists",
    ]
    if not attached_allowed:
        next_steps.insert(0, "rerun after the blocking condition is removed and a fresh system audit is clean")
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "decision": decision,
        "actions": {
            "attached_smoke_allowed": attached_allowed,
            "will_execute": False,
            "long_training_allowed": False,
            "fusion_allowed": False,
            "api_judging_allowed": False,
        },
        "blockers": readiness["blockers"],
        "readiness": readiness,
        "launch_command": readiness["launch_command"],
        "log_output": str(log_output),
        "next_steps": next_steps,
        "boundary": "Decision-only watcher. It writes audit/readiness evidence and never runs MLX, modifies adapters, fuses, serves, or spends API budget.",
    }


def write_html(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    blockers = "".join(f"<li>{escape(item)}</li>" for item in report["blockers"]) or "<li>None</li>"
    next_steps = "".join(f"<li>{escape(item)}</li>" for item in report["next_steps"])
    command = escape(str(report["launch_command"] or "None"))
    high_cpu_rows = "".join(
        "<tr>"
        f"<td>{escape(str(item.get('cpu')))}%</td>"
        f"<td>{escape(str(item.get('command')))}</td>"
        "</tr>"
        for item in report["readiness"]["system"]["high_cpu_processes"]
        if isinstance(item, dict)
    ) or '<tr><td colspan="2">None</td></tr>'
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Smoke Readiness Watch</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1120px)/2))}}main{{max-width:1120px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,50px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
section{{margin:16px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}code{{background:#eef2f7;border:1px solid #dbe3ed;border-radius:5px;padding:1px 4px;font:12px/1.45 ui-monospace,Menlo,Consolas,monospace;overflow-wrap:anywhere}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(str(report['generated_at']))}</div><h1>Smoke Readiness Watch</h1><p>{escape(report['boundary'])}</p></header>
<main>
<div class="metrics">
<div class="metric"><b>Decision</b><br>{escape(report['decision'])}</div>
<div class="metric"><b>Smoke Allowed</b><br>{escape(str(report['actions']['attached_smoke_allowed']))}</div>
<div class="metric"><b>Will Execute</b><br>{escape(str(report['actions']['will_execute']))}</div>
<div class="metric"><b>Readiness</b><br>{escape(str(report['readiness']['decision']))}</div>
</div>
<section><h2>Blockers</h2><ul>{blockers}</ul></section>
<section><h2>System High CPU</h2><table><thead><tr><th>CPU</th><th>Command</th></tr></thead><tbody>{high_cpu_rows}</tbody></table></section>
<section><h2>Launch Command</h2><code>{command}</code></section>
<section><h2>Next Steps</h2><ol>{next_steps}</ol></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system-audit-input", type=Path)
    parser.add_argument("--system-audit-output", type=Path, required=True)
    parser.add_argument("--cpu-threshold", type=float, default=35.0)
    parser.add_argument("--audit-samples", type=int, default=3)
    parser.add_argument("--audit-interval-sec", type=float, default=5.0)
    parser.add_argument("--candidate-data-audit", type=Path, required=True)
    parser.add_argument("--config-path", type=Path, required=True)
    parser.add_argument("--resume-adapter-file", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--log-output", type=Path, required=True)
    parser.add_argument("--readiness-output-json", type=Path)
    parser.add_argument("--readiness-output-html", type=Path)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-html", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    smoke_retry_orchestrator.write_system_audit(
        args.system_audit_output,
        cpu_threshold=args.cpu_threshold,
        system_audit_input=args.system_audit_input,
        audit_samples=args.audit_samples,
        audit_interval_sec=args.audit_interval_sec,
    )
    report = build_report(
        system_audit=args.system_audit_output,
        candidate_data_audit=args.candidate_data_audit,
        config_path=args.config_path,
        resume_adapter_file=args.resume_adapter_file,
        adapter_dir=args.adapter_dir,
        log_output=args.log_output,
    )
    readiness = report["readiness"]
    if args.readiness_output_json:
        write_json(args.readiness_output_json, readiness)
    if args.readiness_output_html:
        smoke_config_readiness.write_html(args.readiness_output_html, readiness)
    write_json(args.output_json, report)
    if args.output_html:
        write_html(args.output_html, report)
    print(
        json.dumps(
            {
                "decision": report["decision"],
                "attached_smoke_allowed": report["actions"]["attached_smoke_allowed"],
                "will_execute": report["actions"]["will_execute"],
                "blockers": report["blockers"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report["actions"]["attached_smoke_allowed"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
