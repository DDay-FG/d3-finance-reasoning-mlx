#!/usr/bin/env python3
"""Plan and optionally execute a stratified local canary for the workstation smoke suite."""

from __future__ import annotations

import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path
import time
from typing import Any

try:
    from scripts import hard_prompt_generate
except ImportError:  # pragma: no cover - direct script execution fallback
    import hard_prompt_generate  # type: ignore


DEFAULT_SYSTEM_PROMPT = (
    "You are a local finance workstation model under evaluation. Answer the task directly, "
    "state validation evidence, and do not claim to create artifacts unless the tool output proves it."
)


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no} is not a JSON object")
        rows.append(row)
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def ensure_distinct_suite_and_output_prompts(suite_path: Path, output_prompts: Path) -> None:
    if suite_path.resolve() == output_prompts.resolve():
        raise ValueError("suite and output-prompts must be different paths")


def build_live_system_audit(cpu_threshold: float, samples: int = 3, interval_sec: float = 0.5) -> dict[str, Any]:
    try:
        from scripts import training_orchestration
    except ImportError:  # pragma: no cover - direct script execution fallback
        import training_orchestration  # type: ignore

    sample_count = max(1, samples)
    sample_audits: list[dict[str, Any]] = []
    for sample_index in range(sample_count):
        if sample_index and interval_sec > 0:
            time.sleep(interval_sec)
        audit = training_orchestration.build_system_audit(
            training_orchestration.current_ps_output(),
            cpu_threshold=cpu_threshold,
        )
        sample_audits.append(audit)

    high_cpu: list[dict[str, Any]] = []
    training: list[dict[str, Any]] = []
    for sample_index, audit in enumerate(sample_audits, start=1):
        for process in audit.get("high_cpu_processes", []):
            if isinstance(process, dict):
                high_cpu.append({**process, "sample_index": sample_index})
        for process in audit.get("training_processes", []):
            if isinstance(process, dict):
                training.append({**process, "sample_index": sample_index})

    latest = sample_audits[-1]
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "severity": "warn" if high_cpu or training else "pass",
        "cpu_threshold": cpu_threshold,
        "sample_count": len(sample_audits),
        "sample_interval_sec": interval_sec,
        "process_count": latest.get("process_count", 0),
        "high_cpu_processes": high_cpu,
        "training_processes": training,
        "top_processes": latest.get("top_processes", []),
        "sample_summaries": [
            {
                "sample_index": index,
                "severity": audit.get("severity"),
                "high_cpu_count": len(audit.get("high_cpu_processes", [])),
                "training_count": len(audit.get("training_processes", [])),
                "top_cpu": (audit.get("top_processes") or [{}])[0].get("cpu"),
                "top_command": (audit.get("top_processes") or [{}])[0].get("command"),
            }
            for index, audit in enumerate(sample_audits, start=1)
        ],
    }


def select_canary_tasks(tasks: list[dict[str, Any]], per_family: int = 1) -> list[dict[str, Any]]:
    counts: Counter[str] = Counter()
    selected: list[dict[str, Any]] = []
    for task in tasks:
        family = str(task.get("family") or "")
        if not family:
            continue
        if counts[family] >= per_family:
            continue
        selected.append(task)
        counts[family] += 1
    return selected


def to_generation_prompt_row(task: dict[str, Any]) -> dict[str, Any]:
    tools = ", ".join(str(item) for item in task.get("required_tools", []))
    validators = ", ".join(str(item) for item in task.get("required_validators", []))
    rubric = "\n".join(f"- {item}" for item in task.get("rubric_checks", []))
    prompt = (
        f"{task['prompt']}\n\n"
        f"Required tools: {tools}.\n"
        f"Required validators: {validators}.\n"
        f"Rubric checks:\n{rubric}\n\n"
        "For this canary, return a concise final answer plus a validation checklist. "
        "If an artifact is required but no artifact tool has run, state the artifact is not produced in this text-only canary."
    )
    return {
        "id": str(task["id"]),
        "pillar": f"workstation:{task['family']}",
        "family": str(task["family"]),
        "label": str(task.get("label") or task["family"]),
        "prompt": prompt,
        "source_task": task,
    }


def inventory_candidate_model_ids(root: Path) -> set[str]:
    inventory = load_json(root / "reports/model-stack-inventory-2026-06-01.json")
    candidates = inventory.get("smoke_eval_plan", {}).get("candidates", {})
    model_ids = {
        str(candidate.get("model_id"))
        for candidate in candidates.values()
        if isinstance(candidate, dict) and candidate.get("model_id")
    }
    return model_ids


def available_model_specs(root: Path, requested_model_ids: list[str] | None = None) -> list[dict[str, Any]]:
    inventory_ids = inventory_candidate_model_ids(root)
    specs = hard_prompt_generate.default_model_specs()
    if inventory_ids:
        specs = [spec for spec in specs if spec["id"] in inventory_ids]
    if requested_model_ids:
        wanted = set(requested_model_ids)
        specs = [spec for spec in specs if spec["id"] in wanted]
        missing = sorted(wanted - {spec["id"] for spec in specs})
        if missing:
            raise ValueError("requested model id(s) unavailable in inventory: " + ", ".join(missing))
    return specs


def load_system_audit(root: Path, explicit: Path | None = None) -> dict[str, Any]:
    candidates = []
    if explicit:
        candidates.append(explicit)
    candidates.extend(
        [
            root / "reports/system-activity-audit-2026-06-01-pre-canary-runner.json",
            root / "reports/system-activity-audit-2026-06-01-post-workstation-smoke-suite.json",
            root / "reports/system-activity-audit-2026-06-01-post-alignment-claude-attempt.json",
        ]
    )
    for path in candidates:
        if path.exists():
            payload = load_json(path)
            payload["path"] = str(path)
            return payload
    return {"severity": "missing", "training_processes": ["unknown"], "high_cpu_processes": ["unknown"], "path": None}


def build_plan(
    root: Path,
    suite_path: Path,
    output_prompts: Path,
    output_generations: Path,
    report_json: Path,
    report_html: Path,
    model_ids: list[str] | None,
    per_family: int,
    limit: int | None,
    system_audit_path: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    tasks = read_jsonl(suite_path)
    selected_tasks = select_canary_tasks(tasks, per_family=per_family)
    prompt_rows = [to_generation_prompt_row(task) for task in selected_tasks]
    specs = available_model_specs(root, model_ids)
    system_audit = load_system_audit(root, system_audit_path)
    completed = hard_prompt_generate.completed_pairs(output_generations)
    jobs = hard_prompt_generate.plan_jobs(prompt_rows, specs, completed=completed, limit=limit)
    blockers: list[str] = []
    if not prompt_rows:
        blockers.append("no canary tasks selected")
    if not specs:
        blockers.append("no available model candidates")
    if system_audit.get("severity") != "pass":
        blockers.append("system audit is not pass")
    if system_audit.get("training_processes"):
        blockers.append("active training processes present")
    if system_audit.get("high_cpu_processes"):
        blockers.append("high CPU processes present")
    family_counts = dict(Counter(row["family"] for row in prompt_rows))
    plan = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": "planned",
        "root": str(root),
        "suite": str(suite_path),
        "output_prompts": str(output_prompts),
        "output_generations": str(output_generations),
        "report_json": str(report_json),
        "report_html": str(report_html),
        "models": [spec["id"] for spec in specs],
        "planned_tasks": len(prompt_rows),
        "planned_jobs": len(jobs),
        "completed_before": len(completed),
        "family_counts": family_counts,
        "safe_to_run": not blockers,
        "blockers": blockers,
        "system_audit": {
            "path": system_audit.get("path"),
            "severity": system_audit.get("severity"),
            "sample_count": system_audit.get("sample_count"),
            "sample_interval_sec": system_audit.get("sample_interval_sec"),
            "training_processes": system_audit.get("training_processes", []),
            "high_cpu_processes": system_audit.get("high_cpu_processes", []),
            "sample_summaries": system_audit.get("sample_summaries", []),
        },
        "boundary": "Local generation canary only. No API judging, no training merge, no fusion decision.",
    }
    return plan, prompt_rows, specs, jobs


def write_html(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    family_rows = "".join(
        "<tr>"
        f"<td>{escape(family)}</td>"
        f"<td>{count}</td>"
        "</tr>"
        for family, count in report["family_counts"].items()
    )
    blocker_rows = "".join(f"<li>{escape(blocker)}</li>" for blocker in report["blockers"]) or "<li>None</li>"
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Workstation Smoke Canary Plan</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1120px)/2))}}main{{max-width:1120px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,50px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
section{{margin:16px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}code{{background:#eef2f7;border:1px solid #dbe3ed;border-radius:5px;padding:1px 4px;font:12px/1.45 ui-monospace,Menlo,Consolas,monospace;overflow-wrap:anywhere}}.pass{{color:#176136;font-weight:800}}.warn{{color:#744a00;font-weight:800}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(str(report['generated_at']))}</div><h1>Workstation Smoke Canary Plan</h1><p>{escape(report['boundary'])}</p></header>
<main>
<div class="metrics">
<div class="metric"><b>Status</b><br>{escape(report['status'])}</div>
<div class="metric"><b>Safe To Run</b><br><span class="{'pass' if report['safe_to_run'] else 'warn'}">{'yes' if report['safe_to_run'] else 'no'}</span></div>
<div class="metric"><b>Tasks</b><br>{report['planned_tasks']}</div>
<div class="metric"><b>Jobs</b><br>{report['planned_jobs']}</div>
</div>
<section><h2>Models</h2><p>{escape(', '.join(report['models']) or 'none')}</p><p>Output: <code>{escape(report['output_generations'])}</code></p></section>
<section><h2>Family Coverage</h2><table><thead><tr><th>Family</th><th>Selected Tasks</th></tr></thead><tbody>{family_rows}</tbody></table></section>
<section><h2>Blockers</h2><ul>{blocker_rows}</ul></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--suite", type=Path, default=Path("eval/workstation_smoke_suite.jsonl"))
    parser.add_argument("--output-prompts", type=Path, default=Path("eval/workstation_smoke_canary_10.jsonl"))
    parser.add_argument("--output-generations", type=Path, default=Path("reports/workstation-smoke-canary-generations-2026-06-01.jsonl"))
    parser.add_argument("--report-json", type=Path, default=Path("reports/workstation-smoke-canary-plan-2026-06-01.json"))
    parser.add_argument("--report-html", type=Path, default=Path("reports/workstation-smoke-canary-plan-2026-06-01.html"))
    parser.add_argument("--system-audit", type=Path)
    parser.add_argument("--live-system-audit", action="store_true")
    parser.add_argument("--live-system-audit-output", type=Path)
    parser.add_argument("--cpu-threshold", type=float, default=35.0)
    parser.add_argument("--model-id", action="append")
    parser.add_argument("--per-family", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-tokens", type=int, default=700)
    parser.add_argument("--temp", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--allow-during-training", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = args.root.resolve()
    if args.execute and args.dry_run:
        raise ValueError("choose either --dry-run or --execute, not both")
    ensure_distinct_suite_and_output_prompts(args.suite, args.output_prompts)
    system_audit_path = args.system_audit
    if args.live_system_audit:
        system_audit_path = args.live_system_audit_output or args.system_audit or root / "reports/system-activity-audit-live-canary-preflight.json"
        live_audit = build_live_system_audit(args.cpu_threshold)
        write_json(system_audit_path, live_audit)
    plan, prompt_rows, specs, jobs = build_plan(
        root=root,
        suite_path=args.suite,
        output_prompts=args.output_prompts,
        output_generations=args.output_generations,
        report_json=args.report_json,
        report_html=args.report_html,
        model_ids=args.model_id,
        per_family=args.per_family,
        limit=args.limit,
        system_audit_path=system_audit_path,
    )
    write_jsonl(args.output_prompts, prompt_rows)

    if args.dry_run or not args.execute:
        plan["status"] = "dry_run"
        write_json(args.report_json, plan)
        write_html(args.report_html, plan)
        print(json.dumps(plan, indent=2))
        return 0 if plan["safe_to_run"] else 1

    if not plan["safe_to_run"] and not args.allow_during_training:
        plan["status"] = "blocked"
        write_json(args.report_json, plan)
        write_html(args.report_html, plan)
        print(json.dumps(plan, indent=2))
        return 2

    hard_prompt_generate.ensure_no_active_training(specs, allow_during_training=args.allow_during_training)
    materialized = [
        hard_prompt_generate.materialize_adapter(spec, root / "reports/workstation-smoke-canary-adapter-cache")
        for spec in specs
    ]
    completed = hard_prompt_generate.completed_pairs(args.output_generations)
    jobs = hard_prompt_generate.plan_jobs(prompt_rows, materialized, completed=completed, limit=args.limit)
    failures = 0
    for job in jobs:
        record = hard_prompt_generate.run_job(
            job,
            args.output_generations,
            max_tokens=args.max_tokens,
            temp=args.temp,
            seed=args.seed,
            system_prompt=DEFAULT_SYSTEM_PROMPT,
        )
        if record["returncode"] != 0:
            failures += 1
            break
    plan["status"] = "fail" if failures else "pass"
    plan["failures"] = failures
    plan["completed_after"] = len(hard_prompt_generate.completed_pairs(args.output_generations))
    write_json(args.report_json, plan)
    write_html(args.report_html, plan)
    print(json.dumps(plan, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
