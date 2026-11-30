#!/usr/bin/env python3
"""Inventory local model-stack artifacts and stage a safe baseline smoke-eval plan."""

from __future__ import annotations

import argparse
from html import escape
import json
import time
from pathlib import Path
from typing import Any


TARGETS = [
    {
        "id": "Qwen3.6-27B",
        "role": "primary local flagship and current LoRA student",
        "required_artifacts": [
            "qwen3.6-opus48-d3-mlx-8bit/config.json",
            "qwen3.6-opus48-d3-mlx-8bit/tokenizer_config.json",
        ],
        "optional_artifacts": [
            "adapters/0000600_adapters.safetensors",
            "adapters_v2_clean_continue_from_0100/0000200_adapters.safetensors",
            "adapters_v2_2_workstation_smoke_from_0200/0000040_adapters.safetensors",
            "fused-fp16/config.json",
        ],
    },
    {
        "id": "Qwen3.6-35B-A3B",
        "role": "fast local worker for triage, drafting, and routing",
        "required_artifacts": ["models/qwen3.6-35b-a3b/config.json", "Qwen3.6-35B-A3B/config.json"],
        "optional_artifacts": [],
    },
    {
        "id": "Qwen3-Coder-Next",
        "role": "local coding specialist for repository and D3/TypeScript repair",
        "required_artifacts": ["models/qwen3-coder-next/config.json", "Qwen3-Coder-Next/config.json"],
        "optional_artifacts": [],
    },
    {
        "id": "Qwen3.5-122B-A10B",
        "role": "heavy local document and vision reviewer",
        "required_artifacts": ["models/qwen3.5-122b-a10b/config.json", "Qwen3.5-122B-A10B/config.json"],
        "optional_artifacts": [],
    },
]

SYSTEM_AUDIT_CANDIDATES = [
    "reports/system-activity-audit-2026-06-01-post-workstation-alignment.json",
    "reports/system-activity-audit-2026-06-01-workstation-alignment-preflight.json",
    "reports/system-activity-audit-2026-06-01-after-local-baselines.json",
]


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def artifact(root: Path, rel_path: str) -> dict[str, Any]:
    path = root / rel_path
    return {
        "path": rel_path,
        "exists": path.exists(),
        "kind": "dir" if path.is_dir() else ("file" if path.is_file() else "missing"),
        "size": path.stat().st_size if path.exists() and path.is_file() else None,
    }


def artifact_exists(root: Path, rel_path: str) -> bool:
    return (root / rel_path).exists()


def target_status(root: Path, target: dict[str, Any]) -> dict[str, Any]:
    required = [artifact(root, path) for path in target["required_artifacts"]]
    optional = [artifact(root, path) for path in target["optional_artifacts"]]
    required_present = any(item["exists"] for item in required)
    optional_present = any(item["exists"] for item in optional)
    if required_present and (optional_present or not optional):
        status = "present"
    elif required_present or optional_present:
        status = "partial"
    else:
        status = "missing"
    return {
        "id": target["id"],
        "role": target["role"],
        "status": status,
        "required_artifacts": required,
        "optional_artifacts": optional,
    }


def latest_system_audit(root: Path) -> dict[str, Any]:
    for rel_path in SYSTEM_AUDIT_CANDIDATES:
        path = root / rel_path
        if path.exists():
            payload = load_json(path)
            payload["path"] = rel_path
            return payload
    return {"path": None, "severity": "missing", "training_processes": ["unknown"], "high_cpu_processes": ["unknown"]}


def build_smoke_eval_plan(root: Path, targets: list[dict[str, Any]]) -> dict[str, Any]:
    audit = latest_system_audit(root)
    hard_prompts_present = artifact_exists(root, "eval/hard_prompts.jsonl")
    no_training = not audit.get("training_processes")
    low_contention = audit.get("severity") == "pass" and not audit.get("high_cpu_processes")
    target_by_id = {target["id"]: target for target in targets}
    qwen27_ready = target_by_id["Qwen3.6-27B"]["status"] in {"present", "partial"}
    candidates: dict[str, dict[str, Any]] = {}
    if artifact_exists(root, "qwen3.6-opus48-d3-mlx-8bit/config.json"):
        candidates["qwen36_27b_base"] = {
            "model_id": "base",
            "artifact": "qwen3.6-opus48-d3-mlx-8bit",
            "notes": "Use existing model-specific hard-prompt baseline settings.",
        }
        candidates["qwen36_27b_v1_fused"] = {
            "model_id": "v1",
            "artifact": "qwen3.6-opus48-d3-mlx-8bit plus adapters/",
            "notes": "Do not use v2 no-thinking chat-template override for v1.",
        }
    if artifact_exists(root, "adapters_v2_clean_continue_from_0100/0000200_adapters.safetensors"):
        candidates["qwen36_27b_v2_best"] = {
            "model_id": "v2_best",
            "artifact": "adapters_v2_clean_continue_from_0100/0000200_adapters.safetensors",
            "notes": "Current pilot finalist; semantic quality is not yet proven.",
        }
    if artifact_exists(root, "adapters_v2_2_workstation_smoke_from_0200/0000040_adapters.safetensors"):
        candidates["qwen36_27b_v2_2_iter40"] = {
            "model_id": "v2_2_iter40",
            "artifact": "adapters_v2_2_workstation_smoke_from_0200/0000040_adapters.safetensors",
            "notes": "Fresh v2.2 workstation smoke checkpoint; evaluate locally before fusion or API judging.",
        }
    safe_to_run = bool(hard_prompts_present and no_training and low_contention and qwen27_ready and candidates)
    blockers: list[str] = []
    if not hard_prompts_present:
        blockers.append("missing eval/hard_prompts.jsonl")
    if not no_training:
        blockers.append("active training processes present")
    if not low_contention:
        blockers.append("system audit is not clean")
    if not qwen27_ready:
        blockers.append("Qwen3.6-27B artifacts not available")
    if not candidates:
        blockers.append("no local smoke-eval candidates found")
    return {
        "safe_to_run": safe_to_run,
        "system_audit": {
            "path": audit.get("path"),
            "severity": audit.get("severity"),
            "training_processes": audit.get("training_processes", []),
            "high_cpu_processes": audit.get("high_cpu_processes", []),
        },
        "hard_prompts": "eval/hard_prompts.jsonl" if hard_prompts_present else None,
        "candidates": candidates,
        "blockers": blockers,
        "recommended_scope": "Do local smoke/eval planning before more long training; keep API judging dry-run-only until deterministic gates narrow failures.",
    }


def build_inventory(root: Path) -> dict[str, Any]:
    root = root.resolve()
    targets = [target_status(root, target) for target in TARGETS]
    missing_targets = [target["id"] for target in targets if target["status"] == "missing"]
    partial_targets = [target["id"] for target in targets if target["status"] == "partial"]
    if not missing_targets and not partial_targets:
        severity = "pass"
    elif any(target["status"] != "missing" for target in targets):
        severity = "warn"
    else:
        severity = "fail"
    plan = build_smoke_eval_plan(root, targets)
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "root": str(root),
        "severity": severity,
        "targets": targets,
        "missing_targets": missing_targets,
        "partial_targets": partial_targets,
        "smoke_eval_plan": plan,
        "next_decision": "inventory_missing_specialists_before_training_scaleup" if missing_targets else "run_quantized_baselines_before_training_scaleup",
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def write_html(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    target_rows = "".join(
        "<tr>"
        f"<td>{escape(target['id'])}</td>"
        f"<td><span class=\"status {escape(target['status'])}\">{escape(target['status'])}</span></td>"
        f"<td>{escape(target['role'])}</td>"
        f"<td>{escape(', '.join(item['path'] for item in target['required_artifacts'] if item['exists']) or 'none')}</td>"
        "</tr>"
        for target in report["targets"]
    )
    candidate_rows = "".join(
        "<tr>"
        f"<td>{escape(name)}</td>"
        f"<td>{escape(str(candidate['model_id']))}</td>"
        f"<td>{escape(str(candidate['artifact']))}</td>"
        f"<td>{escape(str(candidate['notes']))}</td>"
        "</tr>"
        for name, candidate in report["smoke_eval_plan"]["candidates"].items()
    )
    blocker_rows = "".join(
        f"<li>{escape(blocker)}</li>" for blocker in report["smoke_eval_plan"]["blockers"]
    ) or "<li>None</li>"
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Model Stack Inventory</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1120px)/2))}}main{{max-width:1120px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,50px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
section{{margin:16px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}.status{{display:inline-block;border-radius:6px;padding:2px 8px;font-weight:700}}.present{{background:#dff3e4;color:#176136}}.partial,.warn{{background:#fff0c2;color:#744a00}}.missing,.fail{{background:#ffd9d9;color:#8a1f1f}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(str(report['generated_at']))}</div><h1>Model Stack Inventory</h1><p>Local artifact inventory for the GPT-5.5 Pro finance-workstation model stack and safe smoke-eval routing.</p></header>
<main>
<div class="metrics">
<div class="metric"><b>Severity</b><br>{escape(report['severity'])}</div>
<div class="metric"><b>Missing Targets</b><br>{len(report['missing_targets'])}</div>
<div class="metric"><b>Smoke Safe</b><br>{'yes' if report['smoke_eval_plan']['safe_to_run'] else 'no'}</div>
<div class="metric"><b>Candidates</b><br>{len(report['smoke_eval_plan']['candidates'])}</div>
</div>
<section><h2>Targets</h2><table><thead><tr><th>Model</th><th>Status</th><th>Role</th><th>Evidence</th></tr></thead><tbody>{target_rows}</tbody></table></section>
<section><h2>Smoke Eval Plan</h2><p>{escape(report['smoke_eval_plan']['recommended_scope'])}</p><table><thead><tr><th>Candidate</th><th>Model ID</th><th>Artifact</th><th>Notes</th></tr></thead><tbody>{candidate_rows or '<tr><td colspan="4">None</td></tr>'}</tbody></table><h3>Blockers</h3><ul>{blocker_rows}</ul></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output-json", type=Path, default=Path("reports/model-stack-inventory-2026-06-01.json"))
    parser.add_argument("--output-html", type=Path, default=Path("reports/model-stack-inventory-2026-06-01.html"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_inventory(args.root)
    write_json(args.output_json, report)
    write_html(args.output_html, report)
    print(
        json.dumps(
            {
                "severity": report["severity"],
                "missing_targets": report["missing_targets"],
                "smoke_safe": report["smoke_eval_plan"]["safe_to_run"],
                "candidates": list(report["smoke_eval_plan"]["candidates"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
