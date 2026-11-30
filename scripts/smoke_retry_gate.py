#!/usr/bin/env python3
"""Decide whether to retry the v2.2 32-layer smoke or isolate at 24 layers."""

from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path
import time
from typing import Any

try:
    from scripts import training_orchestration as orch
except ModuleNotFoundError:  # pragma: no cover - exercised by direct script tests
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts import training_orchestration as orch


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    payload["_path"] = str(path)
    return payload


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def log_state(path: Path) -> dict[str, Any]:
    state = orch.parse_train_log(path.read_text() if path.exists() else "")
    return {
        "path": str(path),
        "status": state.status,
        "last_iter": state.last_iter,
        "train_loss": state.train_loss,
        "peak_mem_gb": state.peak_mem_gb,
        "last_error": state.last_error,
        "missing": not path.exists(),
    }


def train_rows(audit: dict[str, Any]) -> int:
    train = audit.get("splits", {}).get("train", {})
    return int(train.get("rows") or 0) if isinstance(train, dict) else 0


def build_retry_command(config_path: Path) -> str:
    return (
        "PYTHONUNBUFFERED=1 MTL_SHADER_VALIDATION=0 MLX_METAL_DEBUG=0 "
        "caffeinate -dimsu nice -n 5 "
        "/opt/homebrew/Cellar/mlx-lm/0.31.3/libexec/bin/python "
        f"scripts/train_lora_fixedpad.py --train --config {config_path}"
    )


def build_report(
    *,
    system_audit: Path,
    candidate_data_audit: Path,
    failed_32_log: Path,
    prior_success_32_log: Path,
    adapter_dir: Path,
    config_path: Path,
    clean_resource_limit_failures: int = 0,
) -> dict[str, Any]:
    system = load_json(system_audit)
    candidate = load_json(candidate_data_audit)
    failed = log_state(failed_32_log)
    prior = log_state(prior_success_32_log)
    checkpoints = [path.name for path in orch.checkpoint_files(adapter_dir)]

    system_pass = system.get("severity") == "pass"
    active_training = bool(system.get("training_processes"))
    candidate_pass = candidate.get("severity") == "pass"
    resource_limit_failure = failed["status"] == "resource_limit"
    prior_32_success = prior["status"] == "running_or_complete" and (prior["last_iter"] or 0) >= 40

    blockers: list[str] = []
    if not system_pass:
        blockers.append(f"system audit severity is {system.get('severity')}")
    if active_training:
        blockers.append("system audit reports active training processes")
    if not candidate_pass:
        blockers.append(f"candidate data audit severity is {candidate.get('severity')}")
    if not resource_limit_failure:
        blockers.append(f"failed 32-layer log status is {failed['status']}")
    if not prior_32_success:
        blockers.append("prior 32-layer smoke success is not proven")
    if checkpoints:
        blockers.append("v2.2 smoke adapter directory already contains checkpoint files")

    if blockers:
        if not system_pass or active_training:
            decision = "hold_for_clean_system"
        elif not candidate_pass:
            decision = "hold_for_candidate_data"
        else:
            decision = "hold_for_stronger_evidence"
        retry_32_allowed = False
        fallback_24_allowed = False
        next_command = None
    elif clean_resource_limit_failures >= 2:
        decision = "run_24_layer_isolation"
        retry_32_allowed = False
        fallback_24_allowed = True
        next_command = None
    else:
        decision = "retry_32_in_clean_window"
        retry_32_allowed = True
        fallback_24_allowed = False
        next_command = build_retry_command(config_path)

    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "decision": decision,
        "actions": {
            "retry_32_allowed": retry_32_allowed,
            "fallback_24_allowed": fallback_24_allowed,
            "long_training_allowed": False,
            "fusion_allowed": False,
            "api_judging_allowed": False,
        },
        "blockers": blockers,
        "system": {
            "path": str(system_audit),
            "severity": system.get("severity"),
            "high_cpu_processes": system.get("high_cpu_processes", []),
            "training_processes": system.get("training_processes", []),
        },
        "candidate": {
            "path": str(candidate_data_audit),
            "severity": candidate.get("severity"),
            "train_rows": train_rows(candidate),
        },
        "failed_32_smoke": failed,
        "prior_success_32_smoke": {
            **prior,
            "success_proven": prior_32_success,
        },
        "adapter_dir": {
            "path": str(adapter_dir),
            "checkpoint_count": len(checkpoints),
            "checkpoints": checkpoints,
        },
        "clean_resource_limit_failures": clean_resource_limit_failures,
        "next_command": next_command,
        "next_steps": [
            "rerun this gate with a fresh pass system audit before any 32-layer retry",
            "count only resource-limit failures observed under clean system audits toward the 24-layer fallback threshold",
            "keep long training, fusion, serving, and API judging blocked until smoke evidence exists",
        ],
        "boundary": "Decision gate only. It does not run MLX, modify adapters, fuse, serve, or spend API budget.",
    }


def write_html(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    blockers = "".join(f"<li>{escape(item)}</li>" for item in report["blockers"]) or "<li>None</li>"
    next_steps = "".join(f"<li>{escape(item)}</li>" for item in report["next_steps"])
    command = escape(str(report["next_command"] or "None"))
    high_cpu_rows = "".join(
        "<tr>"
        f"<td>{escape(str(item.get('cpu')))}%</td>"
        f"<td>{escape(str(item.get('command')))}</td>"
        "</tr>"
        for item in report["system"]["high_cpu_processes"]
        if isinstance(item, dict)
    ) or "<tr><td colspan=\"2\">None</td></tr>"
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Smoke Retry Gate</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1120px)/2))}}main{{max-width:1120px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,50px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
section{{margin:16px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}code{{background:#eef2f7;border:1px solid #dbe3ed;border-radius:5px;padding:1px 4px;font:12px/1.45 ui-monospace,Menlo,Consolas,monospace;overflow-wrap:anywhere}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(str(report['generated_at']))}</div><h1>Smoke Retry Gate</h1><p>{escape(report['boundary'])}</p></header>
<main>
<div class="metrics">
<div class="metric"><b>Decision</b><br>{escape(report['decision'])}</div>
<div class="metric"><b>Retry 32</b><br>{escape(str(report['actions']['retry_32_allowed']))}</div>
<div class="metric"><b>Fallback 24</b><br>{escape(str(report['actions']['fallback_24_allowed']))}</div>
<div class="metric"><b>Clean Failures</b><br>{escape(str(report['clean_resource_limit_failures']))}</div>
</div>
<section><h2>Blockers</h2><ul>{blockers}</ul></section>
<section><h2>System High CPU</h2><table><thead><tr><th>CPU</th><th>Command</th></tr></thead><tbody>{high_cpu_rows}</tbody></table></section>
<section><h2>Next Command</h2><code>{command}</code></section>
<section><h2>Next Steps</h2><ol>{next_steps}</ol></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system-audit", type=Path, required=True)
    parser.add_argument("--candidate-data-audit", type=Path, required=True)
    parser.add_argument("--failed-32-log", type=Path, required=True)
    parser.add_argument("--prior-success-32-log", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--config-path", type=Path, required=True)
    parser.add_argument("--clean-resource-limit-failures", type=int, default=0)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-html", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_report(
        system_audit=args.system_audit,
        candidate_data_audit=args.candidate_data_audit,
        failed_32_log=args.failed_32_log,
        prior_success_32_log=args.prior_success_32_log,
        adapter_dir=args.adapter_dir,
        config_path=args.config_path,
        clean_resource_limit_failures=args.clean_resource_limit_failures,
    )
    write_json(args.output_json, report)
    if args.output_html:
        write_html(args.output_html, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["decision"] in {"retry_32_in_clean_window", "run_24_layer_isolation"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
