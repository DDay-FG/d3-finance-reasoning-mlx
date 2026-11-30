#!/usr/bin/env python3
"""Roll up system-activity audits into a concrete MLX resume/hold decision."""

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


def process_key(command: str) -> str:
    text = command.strip()
    if "macos-mcp" in text:
        return "macos-mcp"
    if "WindowServer" in text:
        return "WindowServer"
    if "codex" in text.lower():
        return "codex"
    if "Chrome" in text or "Google Chrome" in text:
        return "Chrome"
    if "Brave Browser" in text:
        return "Brave"
    if "securityd" in text:
        return "securityd"
    if not text:
        return "unknown"
    executable = text.split()[0]
    return Path(executable).name or executable


def quiesce_recommendation(blocker: dict[str, Any]) -> dict[str, Any]:
    key = str(blocker.get("process_key") or "")
    base = {
        "process_key": key,
        "latest_cpu": blocker.get("latest_cpu", 0.0),
        "max_cpu": blocker.get("max_cpu", 0.0),
        "seen_in_audits": blocker.get("seen_in_audits", 0),
    }
    if key == "macos-mcp":
        return {
            **base,
            "action_type": "operator_quiesce",
            "requires_user_confirmation": True,
            "recommended_action": "Pause Claude Desktop macOS MCP activity or quit Claude Desktop before the MLX smoke window, then rerun the system audit.",
            "risk": "may interrupt Claude Desktop MCP functionality",
        }
    if key == "WindowServer":
        return {
            **base,
            "action_type": "reduce_ui_activity",
            "requires_user_confirmation": False,
            "recommended_action": "Let UI activity settle, avoid moving windows, and close animation-heavy views before rerunning the audit.",
            "risk": "low",
        }
    if key == "Chrome":
        return {
            **base,
            "action_type": "operator_quiesce",
            "requires_user_confirmation": True,
            "recommended_action": "Close or suspend high-CPU Chrome tabs before the MLX smoke window, then rerun the system audit.",
            "risk": "may interrupt browser work",
        }
    if key == "codex":
        return {
            **base,
            "action_type": "coordinate_agent",
            "requires_user_confirmation": True,
            "recommended_action": "Pause or wait for the other Codex lane before using timing or throughput evidence from MLX.",
            "risk": "may interrupt another active agent task",
        }
    return {
        **base,
        "action_type": "wait_or_inspect",
        "requires_user_confirmation": False,
        "recommended_action": f"Wait for {key} to fall below the CPU threshold or inspect it before launching MLX.",
        "risk": "unknown",
    }


def build_quiesce_plan(blockers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [quiesce_recommendation(blocker) for blocker in blockers]


def high_cpu_processes(audit: dict[str, Any]) -> list[dict[str, Any]]:
    values = audit.get("high_cpu_processes")
    return [item for item in values if isinstance(item, dict)] if isinstance(values, list) else []


def training_processes(audit: dict[str, Any]) -> list[dict[str, Any]]:
    values = audit.get("training_processes")
    return [item for item in values if isinstance(item, dict)] if isinstance(values, list) else []


def audit_sort_key(audit: dict[str, Any]) -> str:
    return str(audit.get("generated_at") or audit.get("timestamp") or audit.get("_path") or "")


def summarize_blockers(audits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for audit in audits:
        seen_in_this_audit: set[str] = set()
        for process in high_cpu_processes(audit):
            key = process_key(str(process.get("command") or ""))
            record = grouped.setdefault(
                key,
                {
                    "process_key": key,
                    "seen_in_audits": 0,
                    "max_cpu": 0.0,
                    "latest_cpu": 0.0,
                    "sample_commands": [],
                },
            )
            cpu = float(process.get("cpu") or 0.0)
            if key not in seen_in_this_audit:
                record["seen_in_audits"] += 1
                seen_in_this_audit.add(key)
            record["max_cpu"] = max(record["max_cpu"], cpu)
            record["latest_cpu"] = cpu
            command = str(process.get("command") or "")
            if command and command not in record["sample_commands"][:3]:
                record["sample_commands"].append(command)
    return sorted(grouped.values(), key=lambda item: (-item["seen_in_audits"], -item["max_cpu"], item["process_key"]))


def build_report(paths: list[Path], cpu_threshold: float = 35.0) -> dict[str, Any]:
    audits = sorted((load_json(path) for path in paths), key=audit_sort_key)
    latest = audits[-1] if audits else {}
    latest_training = training_processes(latest)
    blockers = summarize_blockers(audits)
    quiesce_plan = build_quiesce_plan(blockers)
    reasons: list[str] = []
    latest_severity = latest.get("severity")
    if latest_severity and latest_severity != "pass":
        reasons.append(f"latest audit severity is {latest_severity}")
    if latest_training:
        reasons.append("active training processes present")
    if high_cpu_processes(latest):
        reasons.append("latest audit has high CPU processes")
    decision = "hold_mlx" if reasons else "resume_mlx"
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "decision": decision,
        "cpu_threshold": cpu_threshold,
        "audit_count": len(audits),
        "inputs": [str(path) for path in paths],
        "latest": {
            "path": str(latest.get("_path") or ""),
            "generated_at": latest.get("generated_at"),
            "severity": latest.get("severity"),
            "high_cpu_processes": high_cpu_processes(latest),
            "training_processes": latest_training,
        },
        "blockers": blockers,
        "quiesce_plan": quiesce_plan,
        "reasons": reasons,
        "boundary": "Resume MLX only when the latest live audit passes and no training process is active.",
    }


def write_html(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    blocker_rows = "".join(
        "<tr>"
        f"<td>{escape(item['process_key'])}</td>"
        f"<td>{item['seen_in_audits']}</td>"
        f"<td>{item['max_cpu']:.1f}%</td>"
        f"<td>{item['latest_cpu']:.1f}%</td>"
        f"<td>{escape(item['sample_commands'][0] if item['sample_commands'] else '')}</td>"
        "</tr>"
        for item in report["blockers"]
    )
    reasons = "".join(f"<li>{escape(reason)}</li>" for reason in report["reasons"]) or "<li>None</li>"
    quiesce_rows = "".join(
        "<tr>"
        f"<td>{escape(item['process_key'])}</td>"
        f"<td>{escape(item['action_type'])}</td>"
        f"<td>{'yes' if item['requires_user_confirmation'] else 'no'}</td>"
        f"<td>{escape(item['recommended_action'])}</td>"
        f"<td>{escape(item['risk'])}</td>"
        "</tr>"
        for item in report.get("quiesce_plan", [])
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>System Contention Rollup</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1120px)/2))}}main{{max-width:1120px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,50px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
section{{margin:16px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}code{{background:#eef2f7;border:1px solid #dbe3ed;border-radius:5px;padding:1px 4px;font:12px/1.45 ui-monospace,Menlo,Consolas,monospace;overflow-wrap:anywhere}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(str(report['generated_at']))}</div><h1>System Contention Rollup</h1><p>{escape(report['boundary'])}</p></header>
<main>
<div class="metrics">
<div class="metric"><b>Decision</b><br>{escape(report['decision'])}</div>
<div class="metric"><b>Audits</b><br>{report['audit_count']}</div>
<div class="metric"><b>Latest</b><br>{escape(str(report['latest'].get('severity')))}</div>
</div>
<section><h2>Reasons</h2><ul>{reasons}</ul></section>
<section><h2>Blockers</h2><table><thead><tr><th>Process</th><th>Seen</th><th>Max CPU</th><th>Latest CPU</th><th>Sample Command</th></tr></thead><tbody>{blocker_rows or '<tr><td colspan="5">None</td></tr>'}</tbody></table></section>
<section><h2>Quiesce Plan</h2><table><thead><tr><th>Process</th><th>Action</th><th>Confirm</th><th>Recommendation</th><th>Risk</th></tr></thead><tbody>{quiesce_rows or '<tr><td colspan="5">None</td></tr>'}</tbody></table></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--cpu-threshold", type=float, default=35.0)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-html", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_report(args.input, cpu_threshold=args.cpu_threshold)
    write_json(args.output_json, report)
    if args.output_html:
        write_html(args.output_html, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["decision"] == "resume_mlx" else 1


if __name__ == "__main__":
    raise SystemExit(main())
