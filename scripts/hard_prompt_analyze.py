#!/usr/bin/env python3
"""Analyze local hard-prompt generations for completeness and basic quality flags."""

from __future__ import annotations

import argparse
from html import escape
import json
import re
import time
from pathlib import Path
from typing import Any

try:
    from scripts import hard_prompt_generate
except ImportError:  # pragma: no cover - direct script execution fallback
    import hard_prompt_generate  # type: ignore


MIN_RESPONSE_WORDS = 40
CHAIN_OF_THOUGHT_PATTERNS = [
    re.compile(r"\bthinking process\b", re.IGNORECASE),
    re.compile(r"\bchain[- ]of[- ]thought\b", re.IGNORECASE),
    re.compile(r"\blet'?s think step by step\b", re.IGNORECASE),
    re.compile(r"\binternal reasoning\b", re.IGNORECASE),
]
THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)
TERMINAL_ENDING_RE = re.compile(r"[\.\?!\)\]\}\"'`]$")
CHECKLIST_TERMINAL_RE = re.compile(r"^\s*[-*+]\s+\[[ xX]\]\s+\S+")
UNRESOLVED_PLACEHOLDER_RE = re.compile(r"(?<!\[)\[[A-Za-z][A-Za-z0-9 ._/\-]{0,40}\](?!\])")
UNVERIFIED_VALIDATOR_PASS_RE = re.compile(
    r"\b(?:[a-z][a-z0-9_]*(?:validator|check))\s*:\s*PASS\b",
    re.IGNORECASE,
)
ARTIFACT_NOT_PRODUCED_RE = re.compile(r"\bartifact\s+not\s+produced\b", re.IGNORECASE)
UNVERIFIED_ARTIFACT_SUCCESS_RE = re.compile(r"(?::\s*yes\b|\bwould\s+pass\b|\bpasses\b|:\s*PASS\b)", re.IGNORECASE)
ERROR_ARTIFACT_PATTERNS = [
    re.compile(r"\btraceback\b", re.IGNORECASE),
    re.compile(r"\b(runtime|value|type|memory|os|file)?error\s*:", re.IGNORECASE),
    re.compile(r"\bexception\s*:", re.IGNORECASE),
]
CONCRETE_FINANCIAL_VALUE_RE = re.compile(
    r"(?:[$€£]\s?\d+(?:\.\d+)?\s?(?:[KMBTkmbt]|mm|bn|m|b)?\b|\b(?:Aaa|Aa[123]|A[123]|Baa[123]|Ba[123]|B[123]|Caa[123]|Ca|C)\b)"
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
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


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def has_terminal_ending(text: str) -> bool:
    stripped = text.strip()
    terminal_candidate = stripped.rstrip("*_~")
    if TERMINAL_ENDING_RE.search(terminal_candidate):
        return True
    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    return bool(lines and CHECKLIST_TERMINAL_RE.match(lines[-1]))


def quality_flags(row: dict[str, Any]) -> list[str]:
    response = str(row.get("response") or "")
    prompt = str(row.get("prompt") or "")
    pillar = str(row.get("pillar") or "")
    flags: list[str] = []
    if not response.strip():
        flags.append("empty_response")
    elif word_count(response) < MIN_RESPONSE_WORDS:
        flags.append("too_short")
    if any(pattern.search(response) for pattern in CHAIN_OF_THOUGHT_PATTERNS):
        flags.append("chain_of_thought_leak")
    if THINK_TAG_RE.search(response):
        flags.append("think_tag_leak")
    if UNRESOLVED_PLACEHOLDER_RE.search(response):
        flags.append("unresolved_placeholder")
    if UNVERIFIED_VALIDATOR_PASS_RE.search(response):
        flags.append("unverified_validator_pass_claim")
    if ARTIFACT_NOT_PRODUCED_RE.search(response) and UNVERIFIED_ARTIFACT_SUCCESS_RE.search(response):
        flags.append("unverified_artifact_success_claim")
    stripped = response.strip()
    if stripped and word_count(stripped) >= MIN_RESPONSE_WORDS and not has_terminal_ending(stripped):
        flags.append("nonterminal_ending")
    if any(pattern.search(response) for pattern in ERROR_ARTIFACT_PATTERNS):
        flags.append("error_text")
    if (
        pillar.startswith("workstation:")
        and CONCRETE_FINANCIAL_VALUE_RE.search(response)
        and not CONCRETE_FINANCIAL_VALUE_RE.search(prompt)
    ):
        flags.append("unsupported_concrete_financial_value")
    if row.get("returncode") not in (0, None):
        flags.append("nonzero_returncode")
    return flags


def expected_pairs(prompts: list[dict[str, Any]], specs: list[dict[str, Any]]) -> set[tuple[str, str]]:
    return {(str(spec["id"]), str(prompt["id"])) for prompt in prompts for spec in specs}


def init_model_summary(specs: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    return {str(spec["id"]): {"expected": 0, "completed": 0, "failed": 0, "missing": 0, "flagged": 0} for spec in specs}


def analyze_rows(prompts: list[dict[str, Any]], specs: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    expected = expected_pairs(prompts, specs)
    row_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    duplicate_rows = 0
    for row in rows:
        pair = (str(row.get("model_id")), str(row.get("prompt_id")))
        if pair in row_by_pair:
            duplicate_rows += 1
        row_by_pair[pair] = row

    prompt_by_id = {str(prompt["id"]): prompt for prompt in prompts}
    models = init_model_summary(specs)
    pillars: dict[str, dict[str, int]] = {}
    flags: list[dict[str, Any]] = []
    completed_jobs = 0
    failed_jobs = 0
    missing_jobs = 0

    for model_id, prompt_id in sorted(expected):
        prompt = prompt_by_id[prompt_id]
        pillar = str(prompt.get("pillar", "unknown"))
        pillars.setdefault(pillar, {"expected": 0, "completed": 0, "failed": 0, "missing": 0, "flagged": 0})
        models[model_id]["expected"] += 1
        pillars[pillar]["expected"] += 1
        row = row_by_pair.get((model_id, prompt_id))
        if row is None:
            missing_jobs += 1
            models[model_id]["missing"] += 1
            pillars[pillar]["missing"] += 1
            continue
        row_flags = quality_flags(row)
        if row.get("returncode") == 0:
            completed_jobs += 1
            models[model_id]["completed"] += 1
            pillars[pillar]["completed"] += 1
        else:
            failed_jobs += 1
            models[model_id]["failed"] += 1
            pillars[pillar]["failed"] += 1
        for reason in row_flags:
            flags.append(
                {
                    "model_id": model_id,
                    "prompt_id": prompt_id,
                    "pillar": pillar,
                    "reason": reason,
                    "word_count": word_count(str(row.get("response") or "")),
                }
            )
        if row_flags:
            models[model_id]["flagged"] += 1
            pillars[pillar]["flagged"] += 1

    status = "complete"
    if completed_jobs == 0 and failed_jobs == 0:
        status = "not_started"
    elif missing_jobs or failed_jobs:
        status = "incomplete"
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": status,
        "expected_jobs": len(expected),
        "completed_jobs": completed_jobs,
        "failed_jobs": failed_jobs,
        "missing_jobs": missing_jobs,
        "observed_rows": len(rows),
        "duplicate_rows": duplicate_rows,
        "models": models,
        "pillars": pillars,
        "quality": {
            "flagged_jobs": len({(flag["model_id"], flag["prompt_id"]) for flag in flags}),
            "flags": flags,
        },
    }


def write_html(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    model_rows = "".join(
        "<tr>"
        f"<td>{escape(model_id)}</td>"
        f"<td>{summary['expected']}</td>"
        f"<td>{summary['completed']}</td>"
        f"<td>{summary['failed']}</td>"
        f"<td>{summary['missing']}</td>"
        f"<td>{summary['flagged']}</td>"
        "</tr>"
        for model_id, summary in report.get("models", {}).items()
    )
    pillar_rows = "".join(
        "<tr>"
        f"<td>{escape(pillar)}</td>"
        f"<td>{summary['expected']}</td>"
        f"<td>{summary['completed']}</td>"
        f"<td>{summary['failed']}</td>"
        f"<td>{summary['missing']}</td>"
        f"<td>{summary['flagged']}</td>"
        "</tr>"
        for pillar, summary in report.get("pillars", {}).items()
    )
    flag_rows = "".join(
        "<tr>"
        f"<td>{escape(str(flag['model_id']))}</td>"
        f"<td>{escape(str(flag['prompt_id']))}</td>"
        f"<td>{escape(str(flag['pillar']))}</td>"
        f"<td>{escape(str(flag['reason']))}</td>"
        f"<td>{flag['word_count']}</td>"
        "</tr>"
        for flag in report.get("quality", {}).get("flags", [])
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hard Prompt Generation Analysis</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1120px)/2))}}main{{max-width:1120px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,50px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
section{{margin:16px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(str(report.get('generated_at', '')))}</div><h1>Hard Prompt Generation Analysis</h1><p>Completeness and basic quality checks for local base/v1/v2 hard-prompt generations.</p></header>
<main>
<div class="metrics">
<div class="metric"><b>Status</b><br>{escape(str(report.get('status')))}</div>
<div class="metric"><b>Expected</b><br>{report.get('expected_jobs')}</div>
<div class="metric"><b>Completed</b><br>{report.get('completed_jobs')}</div>
<div class="metric"><b>Missing</b><br>{report.get('missing_jobs')}</div>
<div class="metric"><b>Flagged</b><br>{report.get('quality', {}).get('flagged_jobs')}</div>
</div>
<section><h2>Models</h2><table><thead><tr><th>Model</th><th>Expected</th><th>Completed</th><th>Failed</th><th>Missing</th><th>Flagged</th></tr></thead><tbody>{model_rows}</tbody></table></section>
<section><h2>Pillars</h2><table><thead><tr><th>Pillar</th><th>Expected</th><th>Completed</th><th>Failed</th><th>Missing</th><th>Flagged</th></tr></thead><tbody>{pillar_rows}</tbody></table></section>
<section><h2>Quality Flags</h2><table><thead><tr><th>Model</th><th>Prompt</th><th>Pillar</th><th>Reason</th><th>Words</th></tr></thead><tbody>{flag_rows or '<tr><td colspan="5">None</td></tr>'}</tbody></table></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=Path("eval/hard_prompts.jsonl"))
    parser.add_argument("--generations", type=Path, default=Path("reports/local-hard-prompt-generations-2026-06-01.jsonl"))
    parser.add_argument("--model-id", action="append")
    parser.add_argument("--output-json", type=Path, default=Path("reports/local-hard-prompt-analysis-2026-06-01.json"))
    parser.add_argument("--output-html", type=Path, default=Path("reports/local-hard-prompt-analysis-2026-06-01.html"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    prompts = hard_prompt_generate.load_prompts(args.prompts)
    specs = hard_prompt_generate.filter_specs(hard_prompt_generate.default_model_specs(), args.model_id)
    rows = load_jsonl(args.generations)
    report = analyze_rows(prompts, specs, rows)
    report["prompts"] = str(args.prompts)
    report["generations"] = str(args.generations)
    report["models_requested"] = [spec["id"] for spec in specs]
    write_json(args.output_json, report)
    write_html(report, args.output_html)
    print(json.dumps({"status": report["status"], "expected_jobs": report["expected_jobs"], "completed_jobs": report["completed_jobs"], "missing_jobs": report["missing_jobs"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
