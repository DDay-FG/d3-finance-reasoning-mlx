#!/usr/bin/env python3
"""Readiness gate for a bounded attached LoRA smoke config."""

from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path
import time
from typing import Any

try:
    from scripts import training_orchestration
except ModuleNotFoundError:  # pragma: no cover - direct script execution fallback
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts import training_orchestration


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    payload["_path"] = str(path)
    return payload


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def train_rows(audit: dict[str, Any]) -> int:
    train = audit.get("splits", {}).get("train", {})
    return int(train.get("rows") or 0) if isinstance(train, dict) else 0


def adapter_artifacts(adapter_dir: Path) -> list[str]:
    if not adapter_dir.exists():
        return []
    artifacts = [path.name for path in training_orchestration.checkpoint_files(adapter_dir)]
    if (adapter_dir / "adapters.safetensors").exists():
        artifacts.append("adapters.safetensors")
    return sorted(artifacts)


def build_launch_command(config_path: Path) -> str:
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
    config_path: Path,
    resume_adapter_file: Path,
    adapter_dir: Path,
    log_output: Path,
) -> dict[str, Any]:
    system = load_json(system_audit)
    candidate = load_json(candidate_data_audit)
    artifacts = adapter_artifacts(adapter_dir)

    blockers: list[str] = []
    if system.get("severity") != "pass":
        blockers.append(f"system audit severity is {system.get('severity')}")
    if system.get("training_processes"):
        blockers.append("system audit reports active training processes")
    if candidate.get("severity") != "pass":
        blockers.append(f"candidate data audit severity is {candidate.get('severity')}")
    if not config_path.exists():
        blockers.append("config file is missing")
    if not resume_adapter_file.exists():
        blockers.append("resume adapter checkpoint is missing")
    if artifacts:
        blockers.append("adapter directory already contains checkpoint files")

    if not blockers:
        decision = "attached_smoke_ready"
        allowed = True
    elif system.get("severity") != "pass" or system.get("training_processes"):
        decision = "hold_for_clean_system"
        allowed = False
    elif artifacts:
        decision = "hold_for_artifact_safety"
        allowed = False
    elif candidate.get("severity") != "pass":
        decision = "hold_for_candidate_data"
        allowed = False
    else:
        decision = "hold_for_missing_inputs"
        allowed = False

    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "decision": decision,
        "actions": {
            "attached_smoke_allowed": allowed,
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
        "config": {
            "path": str(config_path),
            "exists": config_path.exists(),
        },
        "resume_adapter_file": {
            "path": str(resume_adapter_file),
            "exists": resume_adapter_file.exists(),
        },
        "adapter_dir": {
            "path": str(adapter_dir),
            "exists": adapter_dir.exists(),
            "artifact_count": len(artifacts),
            "artifacts": artifacts,
        },
        "launch_command": build_launch_command(config_path) if allowed else None,
        "log_output": str(log_output),
        "next_steps": [
            "launch only after this gate returns attached_smoke_ready on a fresh live system audit",
            "run attached or foreground-monitored so the first backward/resource-limit evidence is not lost",
            "after iter 20/40 checkpoints, evaluate locally before fusion or paid API judging",
        ],
        "boundary": "Decision gate only. It does not run MLX, modify adapters, fuse, serve, or spend API budget.",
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
        for item in report["system"]["high_cpu_processes"]
        if isinstance(item, dict)
    ) or "<tr><td colspan=\"2\">None</td></tr>"
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Smoke Config Readiness</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1120px)/2))}}main{{max-width:1120px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,50px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
section{{margin:16px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}code{{background:#eef2f7;border:1px solid #dbe3ed;border-radius:5px;padding:1px 4px;font:12px/1.45 ui-monospace,Menlo,Consolas,monospace;overflow-wrap:anywhere}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(str(report['generated_at']))}</div><h1>Smoke Config Readiness</h1><p>{escape(report['boundary'])}</p></header>
<main>
<div class="metrics">
<div class="metric"><b>Decision</b><br>{escape(report['decision'])}</div>
<div class="metric"><b>Smoke Allowed</b><br>{escape(str(report['actions']['attached_smoke_allowed']))}</div>
<div class="metric"><b>Train Rows</b><br>{escape(str(report['candidate']['train_rows']))}</div>
<div class="metric"><b>Adapter Artifacts</b><br>{escape(str(report['adapter_dir']['artifact_count']))}</div>
</div>
<section><h2>Blockers</h2><ul>{blockers}</ul></section>
<section><h2>System High CPU</h2><table><thead><tr><th>CPU</th><th>Command</th></tr></thead><tbody>{high_cpu_rows}</tbody></table></section>
<section><h2>Launch Command</h2><code>{command}</code></section>
<section><h2>Next Steps</h2><ol>{next_steps}</ol></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system-audit", type=Path, required=True)
    parser.add_argument("--candidate-data-audit", type=Path, required=True)
    parser.add_argument("--config-path", type=Path, required=True)
    parser.add_argument("--resume-adapter-file", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--log-output", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-html", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = build_report(
        system_audit=args.system_audit,
        candidate_data_audit=args.candidate_data_audit,
        config_path=args.config_path,
        resume_adapter_file=args.resume_adapter_file,
        adapter_dir=args.adapter_dir,
        log_output=args.log_output,
    )
    write_json(args.output_json, report)
    if args.output_html:
        write_html(args.output_html, report)
    print(
        json.dumps(
            {
                "decision": report["decision"],
                "attached_smoke_allowed": report["actions"]["attached_smoke_allowed"],
                "blockers": report["blockers"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report["actions"]["attached_smoke_allowed"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
