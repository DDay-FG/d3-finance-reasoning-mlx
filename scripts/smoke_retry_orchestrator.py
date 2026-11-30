#!/usr/bin/env python3
"""Dry-run-first orchestrator for the v2.2 smoke retry gate."""

from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path
import shlex
import subprocess
import time
from typing import Any

try:
    from scripts import smoke_retry_gate
    from scripts import training_orchestration
except ModuleNotFoundError:  # pragma: no cover - exercised by direct script tests
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts import smoke_retry_gate
    from scripts import training_orchestration


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    payload["_path"] = str(path)
    return payload


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def combine_system_audit_samples(samples: list[dict[str, Any]], *, cpu_threshold: float) -> dict[str, Any]:
    high_cpu: list[dict[str, Any]] = []
    training: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for index, sample in enumerate(samples, start=1):
        for process in sample.get("high_cpu_processes", []):
            if isinstance(process, dict):
                high_cpu.append({**process, "sample_index": index})
        for process in sample.get("training_processes", []):
            if isinstance(process, dict):
                training.append({**process, "sample_index": index})
        top = sample.get("top_processes", [{}])
        top_process = top[0] if isinstance(top, list) and top else {}
        summaries.append(
            {
                "sample_index": index,
                "severity": sample.get("severity"),
                "high_cpu_count": len(sample.get("high_cpu_processes", [])),
                "training_count": len(sample.get("training_processes", [])),
                "top_cpu": top_process.get("cpu") if isinstance(top_process, dict) else None,
                "top_command": top_process.get("command") if isinstance(top_process, dict) else None,
            }
        )
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "severity": "warn" if high_cpu or training or any(sample.get("severity") != "pass" for sample in samples) else "pass",
        "cpu_threshold": cpu_threshold,
        "sample_count": len(samples),
        "high_cpu_processes": high_cpu,
        "training_processes": training,
        "sample_summaries": summaries,
    }


def collect_system_audit_samples(sample_count: int, *, cpu_threshold: float, interval_sec: float) -> dict[str, Any]:
    samples: list[dict[str, Any]] = []
    for index in range(sample_count):
        samples.append(
            training_orchestration.build_system_audit(
                training_orchestration.current_ps_output(),
                cpu_threshold=cpu_threshold,
            )
        )
        if index + 1 < sample_count:
            time.sleep(interval_sec)
    return combine_system_audit_samples(samples, cpu_threshold=cpu_threshold)


def write_system_audit(
    path: Path,
    *,
    cpu_threshold: float,
    system_audit_input: Path | None,
    audit_samples: int,
    audit_interval_sec: float,
) -> dict[str, Any]:
    if system_audit_input:
        payload = load_json(system_audit_input)
    else:
        payload = collect_system_audit_samples(
            audit_samples,
            cpu_threshold=cpu_threshold,
            interval_sec=audit_interval_sec,
        )
    write_json(path, payload)
    return payload


def launch_command(base_command: str | None, log_output: Path) -> str | None:
    if not base_command:
        return None
    return f"{base_command} > {log_output} 2>&1"


def default_pid_output(log_output: Path) -> Path:
    return Path(str(log_output) + ".pid.json")


def default_exit_status_output(log_output: Path) -> Path:
    return Path(str(log_output) + ".exit.json")


def launch_detached(
    command: str,
    *,
    cwd: Path,
    log_output: Path,
    pid_output: Path,
    exit_status_output: Path,
) -> dict[str, Any]:
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    log_output.parent.mkdir(parents=True, exist_ok=True)
    pid_output.parent.mkdir(parents=True, exist_ok=True)
    exit_status_output.parent.mkdir(parents=True, exist_ok=True)
    wrapper = (
        "(\n"
        f"{command}\n"
        ")\n"
        "rc=$?\n"
        "finished_at=$(date +%Y-%m-%dT%H:%M:%S%z)\n"
        f"printf '{{\"exit_code\":%s,\"finished_at\":\"%s\"}}\\n' \"$rc\" \"$finished_at\" > {shlex.quote(str(exit_status_output))}\n"
        "exit \"$rc\"\n"
    )
    launcher = (
        f"nohup /bin/sh -c {shlex.quote(wrapper)} "
        f"> {shlex.quote(str(log_output))} 2>&1 < /dev/null & echo $!"
    )
    proc = subprocess.run(
        ["/bin/sh", "-c", launcher],
        cwd=cwd,
        text=True,
        capture_output=True,
        check=True,
    )
    pid = int(proc.stdout.strip().splitlines()[-1])
    payload = {
        "pid": pid,
        "started_at": started_at,
        "command": command,
        "log_output": str(log_output),
        "exit_status_output": str(exit_status_output),
    }
    write_json(pid_output, payload)
    if not exit_status_output.exists():
        write_json(
            exit_status_output,
            {
                "state": "running",
                "pid": pid,
                "started_at": started_at,
                "command": command,
                "log_output": str(log_output),
            },
        )
    return {**payload, "pid_output": str(pid_output)}


def classify_launch_tracking(
    *,
    pid_output: Path,
    exit_status_output: Path,
    active_pids: set[int] | None = None,
) -> dict[str, Any]:
    if not pid_output.exists():
        return {"state": "not_launched", "pid_output": str(pid_output), "exit_status_output": str(exit_status_output)}
    pid_payload = load_json(pid_output)
    pid = int(pid_payload.get("pid") or 0)
    exit_payload = load_json(exit_status_output) if exit_status_output.exists() else {}
    if "exit_code" in exit_payload:
        return {"state": "exited", "pid": pid, "exit_code": exit_payload["exit_code"], "exit_status": exit_payload}
    if active_pids is None:
        active_pids = training_orchestration.active_training_pids("")
    if pid in active_pids:
        return {"state": "running", "pid": pid, "exit_status": exit_payload}
    return {"state": "lost_without_exit_status", "pid": pid, "exit_status": exit_payload}


def build_report(
    *,
    system_audit_input: Path,
    candidate_data_audit: Path,
    failed_32_log: Path,
    prior_success_32_log: Path,
    adapter_dir: Path,
    config_path: Path,
    log_output: Path,
    execute_requested: bool,
    clean_resource_limit_failures: int,
) -> dict[str, Any]:
    gate = smoke_retry_gate.build_report(
        system_audit=system_audit_input,
        candidate_data_audit=candidate_data_audit,
        failed_32_log=failed_32_log,
        prior_success_32_log=prior_success_32_log,
        adapter_dir=adapter_dir,
        config_path=config_path,
        clean_resource_limit_failures=clean_resource_limit_failures,
    )
    command = launch_command(gate.get("next_command"), log_output)
    retry_allowed = bool(gate["actions"]["retry_32_allowed"])
    will_execute = execute_requested and retry_allowed
    if will_execute:
        decision = "execute_retry_32"
    elif retry_allowed:
        decision = "dry_run_retry_32_available"
    else:
        decision = gate["decision"]
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "decision": decision,
        "actions": {
            "execute_requested": execute_requested,
            "will_execute": will_execute,
            "retry_32_allowed": retry_allowed,
            "fallback_24_allowed": bool(gate["actions"]["fallback_24_allowed"]),
            "long_training_allowed": False,
            "fusion_allowed": False,
            "api_judging_allowed": False,
        },
        "gate": gate,
        "launch_command": command,
        "log_output": str(log_output),
        "boundary": "Dry-run-first orchestrator. It launches MLX only with --execute and a retry_32 gate allowance.",
    }


def write_html(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    blockers = "".join(f"<li>{escape(item)}</li>" for item in report["gate"]["blockers"]) or "<li>None</li>"
    command = escape(str(report["launch_command"] or "None"))
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Smoke Retry Orchestrator</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1120px)/2))}}main{{max-width:1120px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,50px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
section{{margin:16px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:16px 0}}code{{background:#eef2f7;border:1px solid #dbe3ed;border-radius:5px;padding:1px 4px;font:12px/1.45 ui-monospace,Menlo,Consolas,monospace;overflow-wrap:anywhere}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(str(report['generated_at']))}</div><h1>Smoke Retry Orchestrator</h1><p>{escape(report['boundary'])}</p></header>
<main>
<div class="metrics">
<div class="metric"><b>Decision</b><br>{escape(report['decision'])}</div>
<div class="metric"><b>Execute Requested</b><br>{escape(str(report['actions']['execute_requested']))}</div>
<div class="metric"><b>Will Execute</b><br>{escape(str(report['actions']['will_execute']))}</div>
<div class="metric"><b>Gate</b><br>{escape(report['gate']['decision'])}</div>
</div>
<section><h2>Blockers</h2><ul>{blockers}</ul></section>
<section><h2>Launch Command</h2><code>{command}</code></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system-audit-input", type=Path)
    parser.add_argument("--system-audit-output", type=Path, default=Path("reports/system-activity-audit-smoke-retry-orchestrator.json"))
    parser.add_argument("--cpu-threshold", type=float, default=35.0)
    parser.add_argument("--audit-samples", type=int, default=3)
    parser.add_argument("--audit-interval-sec", type=float, default=0.5)
    parser.add_argument("--candidate-data-audit", type=Path, required=True)
    parser.add_argument("--failed-32-log", type=Path, required=True)
    parser.add_argument("--prior-success-32-log", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--config-path", type=Path, required=True)
    parser.add_argument("--log-output", type=Path, required=True)
    parser.add_argument("--pid-output", type=Path)
    parser.add_argument("--exit-status-output", type=Path)
    parser.add_argument("--clean-resource-limit-failures", type=int, default=0)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-html", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    system_audit = write_system_audit(
        args.system_audit_output,
        cpu_threshold=args.cpu_threshold,
        system_audit_input=args.system_audit_input,
        audit_samples=args.audit_samples,
        audit_interval_sec=args.audit_interval_sec,
    )
    report = build_report(
        system_audit_input=args.system_audit_output,
        candidate_data_audit=args.candidate_data_audit,
        failed_32_log=args.failed_32_log,
        prior_success_32_log=args.prior_success_32_log,
        adapter_dir=args.adapter_dir,
        config_path=args.config_path,
        log_output=args.log_output,
        execute_requested=args.execute,
        clean_resource_limit_failures=args.clean_resource_limit_failures,
    )
    pid_output = args.pid_output or default_pid_output(args.log_output)
    exit_status_output = args.exit_status_output or default_exit_status_output(args.log_output)
    report["launch_tracking"] = {
        "pid_output": str(pid_output),
        "exit_status_output": str(exit_status_output),
    }
    report["system_audit"] = {
        "path": str(args.system_audit_output),
        "severity": system_audit.get("severity"),
    }
    if report["actions"]["will_execute"]:
        report["launch"] = launch_detached(
            report["gate"]["next_command"],
            cwd=Path.cwd(),
            log_output=args.log_output,
            pid_output=pid_output,
            exit_status_output=exit_status_output,
        )
    write_json(args.output_json, report)
    if args.output_html:
        write_html(args.output_html, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["decision"] != "hold_for_clean_system" else 1


if __name__ == "__main__":
    raise SystemExit(main())
