#!/usr/bin/env python3
"""Build a dry-run API judge plan for local hard-prompt generations."""

from __future__ import annotations

import argparse
import hashlib
from html import escape
import json
import math
import os
from pathlib import Path
import time
from typing import Any
import urllib.error
import urllib.request


DEFAULT_GENERATIONS = Path("reports/local-hard-prompt-generations-triad-modelspecific-2026-06-01.jsonl")
DEFAULT_OUTPUT_JSONL = Path("reports/api-judge-hard-prompts-v2-vs-baselines-2026-06-01.jsonl")
DEFAULT_REPORT_JSON = Path("reports/api-judge-hard-prompts-v2-vs-baselines-2026-06-01.json")
DEFAULT_REPORT_HTML = Path("reports/api-judge-hard-prompts-v2-vs-baselines-2026-06-01.html")
DEFAULT_EVAL_LEDGER = Path("cost_ledger_eval.jsonl")
DEFAULT_PRICING = Path("config/pricing.json")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text().splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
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


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()


def load_pricing(path: Path, model: str) -> dict[str, float]:
    if path.exists():
        payload = json.loads(path.read_text())
        models = payload.get("models", {}) if isinstance(payload, dict) else {}
        price = models.get(model) or models.get("default") or {}
        if price:
            return {
                "input": float(price.get("input", 5.0)),
                "output": float(price.get("output", 25.0)),
                "cache_write": float(price.get("cache_write", 6.25)),
                "cache_read": float(price.get("cache_read", 0.5)),
            }
    return {"input": 5.0, "output": 25.0, "cache_write": 6.25, "cache_read": 0.5}


def approx_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


def completed_generation_rows(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    complete: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        model_id = str(row.get("model_id") or "")
        prompt_id = str(row.get("prompt_id") or "")
        if not model_id or not prompt_id:
            continue
        if row.get("returncode") not in (0, None):
            continue
        response = str(row.get("response") or "")
        if not response.strip():
            continue
        complete[(model_id, prompt_id)] = row
    return complete


def blind_order(prompt_id: str, candidate_model: str, baseline_model: str) -> bool:
    seed = f"{prompt_id}|{candidate_model}|{baseline_model}".encode()
    return int(hashlib.sha256(seed).hexdigest(), 16) % 2 == 0


def build_judge_prompt(
    *,
    prompt_id: str,
    pillar: str,
    user_prompt: str,
    response_a: str,
    response_b: str,
) -> str:
    return f"""You are an expert blind judge for a local finance and data visualization tutor model.

Evaluate the two anonymous responses to the same hard prompt. Judge only answer quality, not style preferences.

Criteria:
- Financial correctness, including equations, units, sign conventions, and impossible-premise handling.
- Data-visualization judgment, including chart choice, perceptual accuracy, interaction design, and finance-domain fit.
- Completeness and specificity without exposing hidden chain-of-thought.
- Practical usefulness for an analyst, PM, treasurer, or risk committee.

Return strict JSON only:
{{"winner":"A|B|tie","confidence":0.0-1.0,"scores":{{"A":0-10,"B":0-10}},"failure_modes":["..."],"rationale":"concise evidence-grounded explanation"}}

Prompt id: {prompt_id}
Pillar: {pillar}
Hard prompt:
{user_prompt}

Response A:
{response_a}

Response B:
{response_b}
"""


def estimate_job_cost(judge_prompt: str, pricing: dict[str, float], max_output_tokens: int) -> dict[str, Any]:
    input_tokens = approx_tokens(judge_prompt)
    output_tokens = int(max_output_tokens)
    cost = (input_tokens * pricing["input"] + output_tokens * pricing["output"]) / 1_000_000
    return {
        "estimated_input_tokens": input_tokens,
        "estimated_output_tokens": output_tokens,
        "estimated_cost_usd": round(cost, 6),
    }


def resolve_api_key(env_name: str) -> str:
    api_key = os.environ.get(env_name)
    if not api_key:
        raise RuntimeError(f"{env_name} is not set; refusing to execute paid API judging")
    return api_key


def usage_cost(usage: dict[str, Any], pricing: dict[str, float]) -> float:
    input_tokens = int(usage.get("input_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or 0)
    cache_write = int(usage.get("cache_creation_input_tokens") or 0)
    cache_read = int(usage.get("cache_read_input_tokens") or 0)
    cost = (
        input_tokens * pricing["input"]
        + output_tokens * pricing["output"]
        + cache_write * pricing.get("cache_write", pricing["input"])
        + cache_read * pricing.get("cache_read", 0.0)
    ) / 1_000_000
    return round(cost, 6)


def ledger_total(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0.0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            total += float(json.loads(line).get("cost_usd", 0.0))
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return round(total, 6)


class AnthropicMessagesClient:
    def __init__(self, api_key: str, *, base_url: str = "https://api.anthropic.com/v1/messages", api_version: str = "2023-06-01"):
        self.api_key = api_key
        self.base_url = base_url
        self.api_version = api_version

    def create_message(self, *, model: str, prompt: str, max_tokens: int) -> dict[str, Any]:
        payload = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        req = urllib.request.Request(
            self.base_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "content-type": "application/json",
                "anthropic-version": self.api_version,
                "x-api-key": self.api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Anthropic API HTTP {exc.code}: {body[:1000]}") from exc


def response_text(message: dict[str, Any]) -> str:
    chunks: list[str] = []
    content = message.get("content") or []
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                chunks.append(str(block.get("text") or ""))
    elif isinstance(content, str):
        chunks.append(content)
    return "\n".join(chunks).strip()


def parse_judge_result(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        if stripped.lower().startswith("json"):
            stripped = stripped[4:].strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("judge response did not contain a JSON object")
    parsed = json.loads(stripped[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("judge response JSON is not an object")
    winner = parsed.get("winner")
    if winner not in {"A", "B", "tie"}:
        raise ValueError("judge response winner must be A, B, or tie")
    return parsed


def execute_judge_tasks(
    *,
    jobs: list[dict[str, Any]],
    client: Any,
    output_jsonl: Path,
    eval_ledger: Path,
    pricing: dict[str, float],
    budget_cap_usd: float,
    max_output_tokens: int,
) -> dict[str, Any]:
    estimated_remaining = round(sum(float(job.get("estimated_cost_usd") or 0.0) for job in jobs), 6)
    current_spend = ledger_total(eval_ledger)
    if current_spend + estimated_remaining > float(budget_cap_usd):
        raise RuntimeError(
            f"budget cap would be exceeded before execution: ledger ${current_spend:.6f} + estimate "
            f"${estimated_remaining:.6f} > cap ${float(budget_cap_usd):.6f}"
        )

    executed = 0
    failed = 0
    total_actual_cost = 0.0
    for job in jobs:
        if job.get("status") == "judged":
            continue
        message = client.create_message(
            model=str(job["judge_model"]),
            prompt=str(job["judge_prompt"]),
            max_tokens=max_output_tokens,
        )
        text = response_text(message)
        try:
            judge_result = parse_judge_result(text)
            status = "judged"
        except (json.JSONDecodeError, ValueError) as exc:
            judge_result = {"parse_error": str(exc), "raw_text": text[:4000]}
            status = "failed_parse"
            failed += 1
        usage = message.get("usage") if isinstance(message.get("usage"), dict) else {}
        cost_usd = usage_cost(usage, pricing)
        total_actual_cost = round(total_actual_cost + cost_usd, 6)
        ledger_row = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "model": message.get("model") or job["judge_model"],
            "message_id": message.get("id"),
            "input_tokens": int(usage.get("input_tokens") or 0),
            "output_tokens": int(usage.get("output_tokens") or 0),
            "cache_creation_input_tokens": int(usage.get("cache_creation_input_tokens") or 0),
            "cache_read_input_tokens": int(usage.get("cache_read_input_tokens") or 0),
            "cost_usd": cost_usd,
            "note": f"api_judge:{job.get('prompt_id')}:{job.get('candidate_model')}_vs_{job.get('baseline_model')}",
        }
        append_jsonl(eval_ledger, ledger_row)
        winner = judge_result.get("winner")
        candidate_won = winner == job.get("candidate_slot")
        if winner == "tie":
            candidate_won = None
        result_row = {
            **job,
            "status": status,
            "judged_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "message_id": message.get("id"),
            "judge_result": judge_result,
            "candidate_won": candidate_won,
            "actual_cost_usd": cost_usd,
            "usage": usage,
        }
        append_jsonl(output_jsonl, result_row)
        executed += 1
        if ledger_total(eval_ledger) >= float(budget_cap_usd):
            break
    return {
        "executed_jobs": executed,
        "failed_jobs": failed,
        "actual_cost_usd": round(total_actual_cost, 6),
        "ledger_total_usd": ledger_total(eval_ledger),
    }


def build_dry_run_plan(
    *,
    generation_rows: list[dict[str, Any]],
    candidate_model: str,
    baseline_models: list[str],
    judge_model: str,
    budget_cap_usd: float,
    max_output_tokens: int,
    pricing_path: Path = DEFAULT_PRICING,
    prompt_ids: list[str] | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    completed = completed_generation_rows(generation_rows)
    all_prompt_ids = sorted({prompt_id for _, prompt_id in completed})
    if prompt_ids:
        wanted_prompt_ids = [prompt_id for prompt_id in prompt_ids if prompt_id in all_prompt_ids]
    else:
        wanted_prompt_ids = all_prompt_ids

    pricing = load_pricing(pricing_path, judge_model)
    jobs: list[dict[str, Any]] = []
    missing_pairs: list[dict[str, str]] = []

    for prompt_id in wanted_prompt_ids:
        candidate_row = completed.get((candidate_model, prompt_id))
        if candidate_row is None:
            missing_pairs.append({"model_id": candidate_model, "prompt_id": prompt_id})
            continue
        for baseline_model in baseline_models:
            baseline_row = completed.get((baseline_model, prompt_id))
            if baseline_row is None:
                missing_pairs.append({"model_id": baseline_model, "prompt_id": prompt_id})
                continue
            candidate_is_a = blind_order(prompt_id, candidate_model, baseline_model)
            row_a = candidate_row if candidate_is_a else baseline_row
            row_b = baseline_row if candidate_is_a else candidate_row
            judge_prompt = build_judge_prompt(
                prompt_id=prompt_id,
                pillar=str(candidate_row.get("pillar") or baseline_row.get("pillar") or "unknown"),
                user_prompt=str(candidate_row.get("prompt") or baseline_row.get("prompt") or ""),
                response_a=str(row_a.get("response") or ""),
                response_b=str(row_b.get("response") or ""),
            )
            estimates = estimate_job_cost(judge_prompt, pricing, max_output_tokens)
            job = {
                "status": "planned",
                "judge_model": judge_model,
                "prompt_id": prompt_id,
                "pillar": str(candidate_row.get("pillar") or baseline_row.get("pillar") or "unknown"),
                "candidate_model": candidate_model,
                "baseline_model": baseline_model,
                "response_a_model": str(row_a["model_id"]),
                "response_b_model": str(row_b["model_id"]),
                "candidate_slot": "A" if candidate_is_a else "B",
                "baseline_slot": "B" if candidate_is_a else "A",
                "judge_prompt": judge_prompt,
                **estimates,
            }
            jobs.append(job)
            if limit is not None and len(jobs) >= limit:
                break
        if limit is not None and len(jobs) >= limit:
            break

    total_input = sum(int(job["estimated_input_tokens"]) for job in jobs)
    total_output = sum(int(job["estimated_output_tokens"]) for job in jobs)
    total_cost = round(sum(float(job["estimated_cost_usd"]) for job in jobs), 6)
    blocked = total_cost > float(budget_cap_usd)
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": "dry_run",
        "severity": "fail" if blocked else ("warn" if missing_pairs else "pass"),
        "dry_run": True,
        "execute_supported": True,
        "blocked_by_budget": blocked,
        "candidate_model": candidate_model,
        "baseline_models": baseline_models,
        "judge_model": judge_model,
        "pricing": {"path": str(pricing_path), "input_per_million": pricing["input"], "output_per_million": pricing["output"]},
        "budget_cap_usd": float(budget_cap_usd),
        "planned_jobs": len(jobs),
        "missing_pairs": missing_pairs,
        "estimated_input_tokens": total_input,
        "estimated_output_tokens": total_output,
        "estimated_total_cost_usd": total_cost,
        "max_output_tokens": int(max_output_tokens),
        "jobs": jobs,
    }


def write_html(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    rows = "".join(
        "<tr>"
        f"<td>{escape(str(job['prompt_id']))}</td>"
        f"<td>{escape(str(job['pillar']))}</td>"
        f"<td>{escape(str(job['candidate_model']))} vs {escape(str(job['baseline_model']))}</td>"
        f"<td>{escape(str(job['candidate_slot']))}</td>"
        f"<td>{job['estimated_input_tokens']}</td>"
        f"<td>{job['estimated_output_tokens']}</td>"
        f"<td>${job['estimated_cost_usd']:.6f}</td>"
        "</tr>"
        for job in report.get("jobs", [])
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dry-Run API Judge Plan</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1120px)/2))}}main{{max-width:1120px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,48px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
section{{margin:16px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(str(report.get('generated_at', '')))}</div><h1>Dry-Run API Judge Plan</h1><p>Blind pairwise semantic judging plan for local hard-prompt finalists. This report records estimates only; no API calls are executed.</p></header>
<main>
<div class="metrics">
<div class="metric"><b>Severity</b><br>{escape(str(report.get('severity')))}</div>
<div class="metric"><b>Status</b><br>{escape(str(report.get('status')))}</div>
<div class="metric"><b>Planned Jobs</b><br>{report.get('planned_jobs')}</div>
<div class="metric"><b>Estimate</b><br>${report.get('estimated_total_cost_usd')}</div>
<div class="metric"><b>Budget Cap</b><br>${report.get('budget_cap_usd')}</div>
<div class="metric"><b>Blocked</b><br>{escape(str(report.get('blocked_by_budget')))}</div>
</div>
<section><h2>Judge Tasks</h2><table><thead><tr><th>Prompt</th><th>Pillar</th><th>Pair</th><th>Candidate Slot</th><th>Input Tok</th><th>Output Tok</th><th>Est. Cost</th></tr></thead><tbody>{rows or '<tr><td colspan="7">No planned jobs</td></tr>'}</tbody></table></section>
<section><h2>Boundary</h2><p>Dry-run output is intentionally separate from the generation ledger. Actual judging requires an explicit execution implementation and a fresh budget check.</p></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generations", type=Path, default=DEFAULT_GENERATIONS)
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_OUTPUT_JSONL)
    parser.add_argument("--report-json", type=Path, default=DEFAULT_REPORT_JSON)
    parser.add_argument("--report-html", type=Path, default=DEFAULT_REPORT_HTML)
    parser.add_argument("--eval-ledger", type=Path, default=DEFAULT_EVAL_LEDGER)
    parser.add_argument("--pricing", type=Path, default=DEFAULT_PRICING)
    parser.add_argument("--candidate-model", default="v2_best")
    parser.add_argument("--baseline-model", action="append")
    parser.add_argument("--judge-model", default="claude-opus-4-8")
    parser.add_argument("--budget-cap-usd", type=float, default=25.0)
    parser.add_argument("--max-output-tokens", type=int, default=700)
    parser.add_argument("--prompt-id", action="append")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--execute", action="store_true", help="Execute planned judge tasks with the Anthropic Messages API.")
    parser.add_argument("--api-key-env", default="ANTHROPIC_API_KEY")
    parser.add_argument("--api-base-url", default="https://api.anthropic.com/v1/messages")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    baseline_models = args.baseline_model or ["base", "v1"]
    plan = build_dry_run_plan(
        generation_rows=load_jsonl(args.generations),
        candidate_model=args.candidate_model,
        baseline_models=baseline_models,
        judge_model=args.judge_model,
        budget_cap_usd=args.budget_cap_usd,
        max_output_tokens=args.max_output_tokens,
        pricing_path=args.pricing,
        prompt_ids=args.prompt_id,
        limit=args.limit,
    )
    plan["generations"] = str(args.generations)
    plan["output_jsonl"] = str(args.output_jsonl)
    plan["eval_ledger"] = str(args.eval_ledger)
    if args.execute:
        if plan["blocked_by_budget"]:
            write_jsonl(args.output_jsonl, plan["jobs"])
            write_json(args.report_json, plan)
            write_html(plan, args.report_html)
            return 2
        try:
            api_key = resolve_api_key(args.api_key_env)
        except RuntimeError as exc:
            print(json.dumps({"severity": "fail", "status": "missing_api_key", "error": str(exc)}, indent=2))
            return 3
        client = AnthropicMessagesClient(api_key, base_url=args.api_base_url)
        write_jsonl(args.output_jsonl, plan["jobs"])
        execution = execute_judge_tasks(
            jobs=plan["jobs"],
            client=client,
            output_jsonl=args.output_jsonl,
            eval_ledger=args.eval_ledger,
            pricing=load_pricing(args.pricing, args.judge_model),
            budget_cap_usd=args.budget_cap_usd,
            max_output_tokens=args.max_output_tokens,
        )
        plan["status"] = "executed"
        plan["dry_run"] = False
        plan["execution"] = execution
        plan["severity"] = "warn" if execution["failed_jobs"] else "pass"
        write_json(args.report_json, plan)
        write_html(plan, args.report_html)
        print(
            json.dumps(
                {
                    "severity": plan["severity"],
                    "status": plan["status"],
                    "planned_jobs": plan["planned_jobs"],
                    "executed_jobs": execution["executed_jobs"],
                    "actual_cost_usd": execution["actual_cost_usd"],
                    "ledger_total_usd": execution["ledger_total_usd"],
                    "eval_ledger": str(args.eval_ledger),
                },
                indent=2,
            )
        )
        return 0 if not execution["failed_jobs"] else 1
    write_jsonl(args.output_jsonl, plan["jobs"])
    write_json(args.report_json, plan)
    write_html(plan, args.report_html)
    args.eval_ledger.parent.mkdir(parents=True, exist_ok=True)
    args.eval_ledger.touch(exist_ok=True)
    print(
        json.dumps(
            {
                "severity": plan["severity"],
                "status": plan["status"],
                "planned_jobs": plan["planned_jobs"],
                "estimated_total_cost_usd": plan["estimated_total_cost_usd"],
                "blocked_by_budget": plan["blocked_by_budget"],
                "eval_ledger": str(args.eval_ledger),
            },
            indent=2,
        )
    )
    return 2 if plan["blocked_by_budget"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
