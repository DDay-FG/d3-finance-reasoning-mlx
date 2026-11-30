#!/usr/bin/env python3
"""Decision-only gate after a bounded v2.8 smoke run creates early checkpoints."""

from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path
import time
from typing import Any

try:
    from scripts import eval_v2_checkpoints
except ModuleNotFoundError:  # pragma: no cover - direct script execution fallback
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts import eval_v2_checkpoints


DEFAULT_REQUIRED_CHECKPOINTS = ["0000020_adapters.safetensors", "0000040_adapters.safetensors"]
DEFAULT_EVAL_DATA = Path("data/mlx_v2_clean_valid_as_test")
DEFAULT_MODEL = "mlx-community/Qwen3.6-27B-8bit"
DEFAULT_MODEL_SPEC_ID = "v2_8_best"


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for line_no, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no} is not a JSON object")
        rows.append(row)
    return rows


def checkpoint_sort_key(name: str) -> tuple[int, str]:
    try:
        return int(name.split("_", 1)[0]), name
    except ValueError:
        return 10**12, name


def validation_by_checkpoint(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        checkpoint = row.get("checkpoint")
        if checkpoint:
            latest[str(checkpoint)] = row
    return latest


def build_validation_command(
    *,
    adapter_dir: Path,
    validation_output: Path,
    eval_data: Path,
    model: str,
) -> list[str]:
    return [
        "python3",
        "scripts/eval_v2_checkpoints.py",
        "--adapter-dir",
        str(adapter_dir),
        "--eval-data",
        str(eval_data),
        "--model",
        model,
        "--output",
        str(validation_output),
    ]


def build_model_spec(*, adapter_dir: Path, checkpoint: str, model: str) -> dict[str, Any]:
    checkpoint_path = adapter_dir / checkpoint
    return {
        "id": DEFAULT_MODEL_SPEC_ID,
        "label": "v2.8 best local checkpoint",
        "model": model,
        "adapter_path": str(adapter_dir),
        "adapter_checkpoint": str(checkpoint_path),
    }


def build_hard_prompt_command(*, model_spec_output: Path | None) -> list[str] | None:
    if model_spec_output is None:
        return None
    return [
        "python3",
        "scripts/hard_prompt_generate.py",
        "--prompts",
        "eval/hard_prompts.jsonl",
        "--model-spec-json",
        str(model_spec_output),
        "--model-id",
        DEFAULT_MODEL_SPEC_ID,
        "--report-json",
        "reports/local-hard-prompt-generations-v2-8-report.json",
        "--output",
        "reports/local-hard-prompt-generations-v2-8.jsonl",
        "--dry-run",
    ]


def build_report(
    *,
    adapter_dir: Path,
    config_path: Path,
    validation_output: Path,
    eval_data: Path,
    model: str,
    required_checkpoints: list[str],
    model_spec_output: Path | None,
    ps_output: str | None = None,
) -> dict[str, Any]:
    ps_text = ps_output if ps_output is not None else eval_v2_checkpoints.current_ps_output()
    active = eval_v2_checkpoints.active_training_processes(ps_text, adapter_dir)
    validation_command = build_validation_command(
        adapter_dir=adapter_dir,
        validation_output=validation_output,
        eval_data=eval_data,
        model=model,
    )

    artifacts = {
        "adapter_dir_exists": adapter_dir.is_dir(),
        "adapter_config_exists": (adapter_dir / "adapter_config.json").is_file(),
        "required_checkpoints": {
            checkpoint: (adapter_dir / checkpoint).is_file()
            for checkpoint in required_checkpoints
        },
        "validation_output_exists": validation_output.is_file(),
    }
    blockers: list[str] = []

    if active:
        blockers.append("active training process detected for adapter dir: " + ", ".join(str(item["pid"]) for item in active))
        decision = "hold_for_training_process"
        actions = {
            "local_validation_allowed": False,
            "local_generation_allowed": False,
            "fusion_allowed": False,
            "api_judging_allowed": False,
        }
        next_steps = ["wait for the smoke process to finish before loading this adapter for validation"]
        selected: dict[str, Any] = {}
    else:
        if not artifacts["adapter_dir_exists"]:
            blockers.append("adapter dir missing")
        if not artifacts["adapter_config_exists"]:
            blockers.append("adapter_config.json missing")
        for checkpoint, exists in artifacts["required_checkpoints"].items():
            if not exists:
                blockers.append(f"{checkpoint} missing")

        if blockers:
            decision = "hold_for_smoke_completion"
            actions = {
                "local_validation_allowed": False,
                "local_generation_allowed": False,
                "fusion_allowed": False,
                "api_judging_allowed": False,
            }
            next_steps = ["rerun after the bounded smoke creates adapter_config.json and the required early checkpoints"]
            selected = {}
        else:
            rows = load_jsonl(validation_output)
            by_checkpoint = validation_by_checkpoint(rows)
            missing_validation = [checkpoint for checkpoint in required_checkpoints if checkpoint not in by_checkpoint]
            failed_validation = [
                checkpoint
                for checkpoint in required_checkpoints
                if checkpoint in by_checkpoint
                and (by_checkpoint[checkpoint].get("returncode") != 0 or by_checkpoint[checkpoint].get("test_loss") is None)
            ]
            if failed_validation:
                decision = "hold_for_validation_failure"
                blockers.extend(f"{checkpoint} validation failed or has no test_loss" for checkpoint in failed_validation)
                actions = {
                    "local_validation_allowed": False,
                    "local_generation_allowed": False,
                    "fusion_allowed": False,
                    "api_judging_allowed": False,
                }
                next_steps = ["inspect validation stderr before any local generation, API judging, fusion, or serving"]
                selected = {}
            elif missing_validation:
                decision = "run_local_validation"
                actions = {
                    "local_validation_allowed": True,
                    "local_generation_allowed": False,
                    "fusion_allowed": False,
                    "api_judging_allowed": False,
                }
                next_steps = ["run the validation command, then rerun this gate to select the clean checkpoint"]
                selected = {}
            else:
                clean_rows = [by_checkpoint[checkpoint] for checkpoint in required_checkpoints]
                best = min(
                    clean_rows,
                    key=lambda row: (float(row["test_loss"]), checkpoint_sort_key(str(row["checkpoint"]))),
                )
                model_spec = build_model_spec(adapter_dir=adapter_dir, checkpoint=str(best["checkpoint"]), model=model)
                decision = "run_local_hard_prompts"
                actions = {
                    "local_validation_allowed": False,
                    "local_generation_allowed": True,
                    "fusion_allowed": False,
                    "api_judging_allowed": False,
                }
                next_steps = [
                    "write the selected model spec and run local hard-prompt generation only",
                    "hold API judging, fusion, and serving until local generation analysis identifies finalists",
                ]
                selected = {
                    "selected_checkpoint": model_spec["adapter_checkpoint"],
                    "selected_loss": float(best["test_loss"]),
                    "model_spec": model_spec,
                }

    report: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "decision": decision,
        "actions": actions,
        "blockers": blockers,
        "artifacts": artifacts,
        "active_training_processes": active,
        "adapter_dir": str(adapter_dir),
        "config_path": str(config_path),
        "validation_output": str(validation_output),
        "eval_data": str(eval_data),
        "model": model,
        "required_checkpoints": required_checkpoints,
        "next_validation_command": validation_command,
        "next_hard_prompt_command": build_hard_prompt_command(model_spec_output=model_spec_output),
        "model_spec_output": str(model_spec_output) if model_spec_output else None,
        "next_steps": next_steps,
        "boundary": "Decision-only post-smoke gate. It never runs MLX, local generation, API judging, fusion, serving, or training.",
    }
    report.update(selected)
    return report


def write_html(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    blockers = "".join(f"<li>{escape(item)}</li>" for item in report["blockers"]) or "<li>None</li>"
    next_steps = "".join(f"<li>{escape(item)}</li>" for item in report["next_steps"])
    validation_command = escape(" ".join(report["next_validation_command"]))
    hard_prompt_command = escape(" ".join(report["next_hard_prompt_command"] or []) or "None")
    artifact_rows = "".join(
        f"<tr><td>{escape(str(key))}</td><td>{escape(json.dumps(value))}</td></tr>"
        for key, value in report["artifacts"].items()
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Post-Smoke Eval Gate</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1120px)/2))}}main{{max-width:1120px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,50px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
section{{margin:16px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}code{{background:#eef2f7;border:1px solid #dbe3ed;border-radius:5px;padding:1px 4px;font:12px/1.45 ui-monospace,Menlo,Consolas,monospace;overflow-wrap:anywhere}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(str(report['generated_at']))}</div><h1>Post-Smoke Eval Gate</h1><p>{escape(report['boundary'])}</p></header>
<main>
<div class="metrics">
<div class="metric"><b>Decision</b><br>{escape(report['decision'])}</div>
<div class="metric"><b>Validation</b><br>{escape(str(report['actions']['local_validation_allowed']))}</div>
<div class="metric"><b>Local Generation</b><br>{escape(str(report['actions']['local_generation_allowed']))}</div>
<div class="metric"><b>API Judging</b><br>{escape(str(report['actions']['api_judging_allowed']))}</div>
</div>
<section><h2>Blockers</h2><ul>{blockers}</ul></section>
<section><h2>Artifacts</h2><table><thead><tr><th>Check</th><th>Value</th></tr></thead><tbody>{artifact_rows}</tbody></table></section>
<section><h2>Validation Command</h2><code>{validation_command}</code></section>
<section><h2>Hard Prompt Command</h2><code>{hard_prompt_command}</code></section>
<section><h2>Next Steps</h2><ol>{next_steps}</ol></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--config-path", type=Path, required=True)
    parser.add_argument("--validation-output", type=Path, required=True)
    parser.add_argument("--eval-data", type=Path, default=DEFAULT_EVAL_DATA)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--required-checkpoint", action="append", dest="required_checkpoints")
    parser.add_argument("--model-spec-output", type=Path)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-html", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    required_checkpoints = args.required_checkpoints or DEFAULT_REQUIRED_CHECKPOINTS
    report = build_report(
        adapter_dir=args.adapter_dir,
        config_path=args.config_path,
        validation_output=args.validation_output,
        eval_data=args.eval_data,
        model=args.model,
        required_checkpoints=required_checkpoints,
        model_spec_output=args.model_spec_output,
    )
    write_json(args.output_json, report)
    if args.output_html:
        write_html(args.output_html, report)
    if report.get("model_spec") and args.model_spec_output:
        write_json(args.model_spec_output, report["model_spec"])
    print(
        json.dumps(
            {
                "decision": report["decision"],
                "local_validation_allowed": report["actions"]["local_validation_allowed"],
                "local_generation_allowed": report["actions"]["local_generation_allowed"],
                "api_judging_allowed": report["actions"]["api_judging_allowed"],
                "blockers": report["blockers"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if not report["blockers"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
