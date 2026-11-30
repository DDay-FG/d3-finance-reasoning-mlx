#!/usr/bin/env python3
"""Resumable local hard-prompt generation for base/v1/v2 model comparison."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

try:
    from scripts import eval_v2_checkpoints
except ImportError:  # pragma: no cover - direct script execution fallback
    import eval_v2_checkpoints  # type: ignore


DEFAULT_SYSTEM_PROMPT = "You are a finance and data visualization tutor. Reason carefully and answer directly."
DEFAULT_CHAT_TEMPLATE_CONFIG = {"enable_thinking": False}


def default_model_specs() -> list[dict[str, Any]]:
    return [
        {
            "id": "base",
            "label": "Qwen3.6 27B base",
            "model": "mlx-community/Qwen3.6-27B-8bit",
            "adapter_path": None,
            "adapter_checkpoint": None,
        },
        {
            "id": "v1",
            "label": "shipped v1 fused model",
            "model": "qwen3.6-opus48-d3-mlx-8bit",
            "adapter_path": None,
            "adapter_checkpoint": None,
        },
        {
            "id": "v2_best",
            "label": "current best v2 checkpoint",
            "model": "mlx-community/Qwen3.6-27B-8bit",
            "adapter_path": "adapters_v2_clean_continue_from_0100",
            "adapter_checkpoint": "adapters_v2_clean_continue_from_0100/0000200_adapters.safetensors",
        },
        {
            "id": "v2_2_iter40",
            "label": "v2.2 workstation iter40 smoke checkpoint",
            "model": "mlx-community/Qwen3.6-27B-8bit",
            "adapter_path": "adapters_v2_2_workstation_smoke_from_0200",
            "adapter_checkpoint": "adapters_v2_2_workstation_smoke_from_0200/0000040_adapters.safetensors",
        },
    ]


def load_model_spec_json(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text())
    records = payload if isinstance(payload, list) else [payload]
    specs: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"{path}: model spec {index} is not a JSON object")
        for key in ["id", "label", "model"]:
            if not record.get(key):
                raise ValueError(f"{path}: model spec {index} is missing {key}")
        spec = {
            "id": str(record["id"]),
            "label": str(record["label"]),
            "model": str(record["model"]),
            "adapter_path": str(record["adapter_path"]) if record.get("adapter_path") else None,
            "adapter_checkpoint": str(record["adapter_checkpoint"]) if record.get("adapter_checkpoint") else None,
        }
        specs.append(spec)
    return specs


def merge_model_specs(defaults: list[dict[str, Any]], custom: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged = defaults + custom
    seen: set[str] = set()
    duplicates: set[str] = set()
    for spec in merged:
        model_id = str(spec["id"])
        if model_id in seen:
            duplicates.add(model_id)
        seen.add(model_id)
    if duplicates:
        raise ValueError("duplicate model id(s): " + ", ".join(sorted(duplicates)))
    return merged


def load_prompts(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text().splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no} is not a JSON object")
        for key in ["id", "pillar", "prompt"]:
            if not row.get(key):
                raise ValueError(f"{path}:{line_no} is missing {key}")
        rows.append(row)
    return rows


def load_context_packs(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    packs: dict[str, dict[str, Any]] = {}
    for line_no, line in enumerate(path.read_text().splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no} is not a JSON object")
        prompt_id = row.get("prompt_id")
        if not prompt_id:
            raise ValueError(f"{path}:{line_no} is missing prompt_id")
        packs[str(prompt_id)] = row
    return packs


def apply_context_packs(prompts: list[dict[str, Any]], packs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    augmented: list[dict[str, Any]] = []
    for prompt in prompts:
        updated = dict(prompt)
        pack = packs.get(str(prompt["id"]))
        context_count = int(pack.get("context_count") or 0) if pack else 0
        if pack and context_count > 0 and pack.get("augmented_prompt"):
            updated["generation_prompt"] = str(pack["augmented_prompt"])
            updated["retrieval_context"] = str(pack.get("retrieval_context") or "")
            contexts = pack.get("contexts") if isinstance(pack.get("contexts"), list) else []
            updated["retrieval_context_ids"] = [
                str(context.get("context_id"))
                for context in contexts
                if isinstance(context, dict) and context.get("context_id")
            ]
        else:
            updated["generation_prompt"] = str(prompt["prompt"])
            updated["retrieval_context"] = ""
            updated["retrieval_context_ids"] = []
        updated["retrieval_context_count"] = context_count
        augmented.append(updated)
    return augmented


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()


def completed_pairs(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    completed: set[tuple[str, str]] = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("returncode") == 0 and row.get("model_id") and row.get("prompt_id"):
            completed.add((str(row["model_id"]), str(row["prompt_id"])))
    return completed


def filter_specs(specs: list[dict[str, Any]], model_ids: list[str] | None) -> list[dict[str, Any]]:
    if not model_ids:
        return specs
    wanted = set(model_ids)
    selected = [spec for spec in specs if spec["id"] in wanted]
    missing = sorted(wanted - {spec["id"] for spec in selected})
    if missing:
        raise ValueError("unknown model id(s): " + ", ".join(missing))
    return selected


def filter_prompts(prompts: list[dict[str, Any]], prompt_ids: list[str] | None) -> list[dict[str, Any]]:
    if not prompt_ids:
        return prompts
    wanted = set(prompt_ids)
    selected = [prompt for prompt in prompts if str(prompt["id"]) in wanted]
    missing = sorted(wanted - {str(prompt["id"]) for prompt in selected})
    if missing:
        raise ValueError("unknown prompt id(s): " + ", ".join(missing))
    return selected


def plan_jobs(
    prompts: list[dict[str, Any]],
    specs: list[dict[str, Any]],
    completed: set[tuple[str, str]],
    limit: int | None,
) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for prompt in prompts:
        for spec in specs:
            if (str(spec["id"]), str(prompt["id"])) in completed:
                continue
            jobs.append({"model": spec, "prompt": prompt})
            if limit is not None and len(jobs) >= limit:
                return jobs
    return jobs


def materialize_adapter(spec: dict[str, Any], cache_dir: Path) -> dict[str, Any]:
    checkpoint = spec.get("adapter_checkpoint")
    if not checkpoint:
        return dict(spec)
    checkpoint_path = Path(str(checkpoint))
    source_dir = Path(str(spec["adapter_path"]))
    staged = cache_dir / str(spec["id"])
    staged.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_dir / "adapter_config.json", staged / "adapter_config.json")
    shutil.copy2(checkpoint_path, staged / "adapters.safetensors")
    updated = dict(spec)
    updated["adapter_path"] = str(staged)
    updated["materialized_from_checkpoint"] = str(checkpoint_path)
    return updated


def ensure_no_active_training(specs: list[dict[str, Any]], allow_during_training: bool = False) -> None:
    if allow_during_training:
        return
    ps_output = eval_v2_checkpoints.current_ps_output()
    active: list[dict[str, Any]] = []
    for spec in specs:
        adapter_path = spec.get("adapter_path")
        if not adapter_path:
            continue
        active.extend(eval_v2_checkpoints.active_training_processes(ps_output, Path(str(adapter_path))))
    if active:
        pids = ", ".join(str(record["pid"]) for record in active)
        raise RuntimeError(f"active training process detected for requested adapter path(s): {pids}")


def build_generate_command(
    spec: dict[str, Any],
    prompt: str,
    max_tokens: int,
    temp: float,
    seed: int,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    chat_template_config: dict[str, Any] | None = DEFAULT_CHAT_TEMPLATE_CONFIG,
) -> list[str]:
    cmd = [
        "/opt/homebrew/bin/mlx_lm.generate",
        "--model",
        str(spec["model"]),
    ]
    if spec.get("adapter_path"):
        cmd.extend(["--adapter-path", str(spec["adapter_path"])])
    cmd.extend(
        [
            "--system-prompt",
            system_prompt,
            "--prompt",
            prompt,
            "--max-tokens",
            str(max_tokens),
            "--temp",
            str(temp),
            "--seed",
            str(seed),
            "--verbose",
            "False",
        ]
    )
    if chat_template_config is not None:
        cmd.extend(["--chat-template-config", json.dumps(chat_template_config)])
    return cmd


def run_job(
    job: dict[str, Any],
    output: Path,
    max_tokens: int,
    temp: float,
    seed: int,
    system_prompt: str,
    chat_template_config: dict[str, Any] | None = DEFAULT_CHAT_TEMPLATE_CONFIG,
) -> dict[str, Any]:
    spec = job["model"]
    prompt = job["prompt"]
    cmd = build_generate_command(
        spec,
        str(prompt.get("generation_prompt") or prompt["prompt"]),
        max_tokens=max_tokens,
        temp=temp,
        seed=seed,
        system_prompt=system_prompt,
        chat_template_config=chat_template_config,
    )
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "MTL_SHADER_VALIDATION": "0", "MLX_METAL_DEBUG": "0"}
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    started_monotonic = time.time()
    proc = subprocess.run(cmd, text=True, capture_output=True, env=env)
    duration_sec = round(time.time() - started_monotonic, 3)
    response = proc.stdout.strip()
    record = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "started_at": started_at,
        "duration_sec": duration_sec,
        "model_id": spec["id"],
        "model_label": spec.get("label", spec["id"]),
        "model": spec["model"],
        "adapter_path": spec.get("adapter_path"),
        "materialized_from_checkpoint": spec.get("materialized_from_checkpoint"),
        "prompt_id": prompt["id"],
        "pillar": prompt["pillar"],
        "prompt": prompt["prompt"],
        "generation_prompt": prompt.get("generation_prompt", prompt["prompt"]),
        "retrieval_context": prompt.get("retrieval_context", ""),
        "retrieval_context_count": int(prompt.get("retrieval_context_count") or 0),
        "retrieval_context_ids": prompt.get("retrieval_context_ids", []),
        "response": response,
        "response_word_count": len(response.split()),
        "stderr_tail": proc.stderr[-4000:],
        "returncode": proc.returncode,
        "max_tokens": max_tokens,
        "temp": temp,
        "seed": seed,
        "chat_template_config": chat_template_config,
    }
    append_jsonl(output, record)
    return record


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=Path("eval/hard_prompts.jsonl"))
    parser.add_argument("--context-jsonl", type=Path, help="Optional retrieval context packs from scripts/retrieval_router.py.")
    parser.add_argument("--output", type=Path, default=Path("reports/local-hard-prompt-generations.jsonl"))
    parser.add_argument("--report-json", type=Path, default=Path("reports/local-hard-prompt-generations-report.json"))
    parser.add_argument("--adapter-cache-dir", type=Path, default=Path("reports/hard-prompt-adapter-cache"))
    parser.add_argument(
        "--model-spec-json",
        type=Path,
        action="append",
        help="Additional model spec JSON object or list for custom local checkpoints.",
    )
    parser.add_argument("--model-id", action="append", help="Restrict to one or more default model ids.")
    parser.add_argument("--prompt-id", action="append", help="Restrict to one or more hard prompt ids.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-tokens", type=int, default=900)
    parser.add_argument("--temp", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--chat-template-config", default=json.dumps(DEFAULT_CHAT_TEMPLATE_CONFIG))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-during-training", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    prompts = filter_prompts(load_prompts(args.prompts), args.prompt_id)
    context_packs = load_context_packs(args.context_jsonl)
    prompts = apply_context_packs(prompts, context_packs)
    custom_specs: list[dict[str, Any]] = []
    for spec_path in args.model_spec_json or []:
        custom_specs.extend(load_model_spec_json(spec_path))
    specs = filter_specs(merge_model_specs(default_model_specs(), custom_specs), args.model_id)
    ensure_no_active_training(specs, allow_during_training=args.allow_during_training)
    materialized_specs = [materialize_adapter(spec, args.adapter_cache_dir) for spec in specs]
    chat_template_config = json.loads(args.chat_template_config) if args.chat_template_config else None
    completed = completed_pairs(args.output)
    jobs = plan_jobs(prompts, materialized_specs, completed=completed, limit=args.limit)
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": "dry_run" if args.dry_run else "running",
        "prompts": str(args.prompts),
        "output": str(args.output),
        "models": [spec["id"] for spec in materialized_specs],
        "context_jsonl": str(args.context_jsonl) if args.context_jsonl else None,
        "context_pack_count": len(context_packs),
        "prompts_with_context": sum(1 for prompt in prompts if int(prompt.get("retrieval_context_count") or 0) > 0),
        "planned_context_jobs": sum(1 for job in jobs if int(job["prompt"].get("retrieval_context_count") or 0) > 0),
        "completed_before": len(completed),
        "planned_jobs": len(jobs),
        "max_tokens": args.max_tokens,
        "temp": args.temp,
        "seed": args.seed,
        "chat_template_config": chat_template_config,
    }
    if args.dry_run:
        write_json(args.report_json, report)
        print(json.dumps(report, indent=2))
        return 0

    failures = 0
    for job in jobs:
        record = run_job(job, args.output, args.max_tokens, args.temp, args.seed, args.system_prompt, chat_template_config)
        if record["returncode"] != 0:
            failures += 1
            break
    report["status"] = "fail" if failures else "pass"
    report["failures"] = failures
    report["completed_after"] = len(completed_pairs(args.output))
    write_json(args.report_json, report)
    print(json.dumps(report, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
