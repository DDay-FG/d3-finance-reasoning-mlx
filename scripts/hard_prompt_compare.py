#!/usr/bin/env python3
"""Compare two local hard-prompt generation sets prompt by prompt."""

from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path
import time
from typing import Any

try:
    from scripts import hard_prompt_analyze
except ImportError:  # pragma: no cover - direct script execution fallback
    import hard_prompt_analyze  # type: ignore


DEFAULT_PROMPTS = Path("eval/hard_prompts.jsonl")
DEFAULT_GENERATIONS = [
    Path("reports/local-hard-prompt-generations-triad-modelspecific-2026-06-01.jsonl"),
    Path("reports/local-hard-prompt-generations-v2-2-iter40-2026-06-01.jsonl"),
]
DEFAULT_OUTPUT_JSON = Path("reports/local-hard-prompt-comparison-v2-2-iter40-vs-v2-best-2026-06-01.json")
DEFAULT_OUTPUT_HTML = Path("reports/local-hard-prompt-comparison-v2-2-iter40-vs-v2-best-2026-06-01.html")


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


def row_word_count(row: dict[str, Any] | None) -> int:
    if row is None:
        return 0
    value = row.get("response_word_count")
    if isinstance(value, int):
        return value
    try:
        return int(value)
    except (TypeError, ValueError):
        return hard_prompt_analyze.word_count(str(row.get("response") or ""))


def row_status(row: dict[str, Any] | None) -> str:
    if row is None:
        return "missing"
    if row.get("returncode") not in (0, None):
        return "failed"
    if not str(row.get("response") or "").strip():
        return "empty"
    return "complete"


def response_excerpt(text: str, limit: int = 600) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 1].rstrip() + "…"


def index_rows(rows: list[dict[str, Any]]) -> tuple[dict[tuple[str, str], dict[str, Any]], int]:
    by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    duplicates = 0
    for row in rows:
        model_id = str(row.get("model_id") or "")
        prompt_id = str(row.get("prompt_id") or "")
        if not model_id or not prompt_id:
            continue
        pair = (model_id, prompt_id)
        if pair in by_pair:
            duplicates += 1
        by_pair[pair] = row
    return by_pair, duplicates


def review_score_and_reasons(
    *,
    baseline_status: str,
    candidate_status: str,
    baseline_flags: list[str],
    candidate_flags: list[str],
    word_delta: int,
    baseline_words: int,
    candidate_words: int,
) -> tuple[int, list[str]]:
    score = 0
    reasons: list[str] = []
    if candidate_status != "complete":
        score += 100
        reasons.append(f"candidate_{candidate_status}")
    if baseline_status != "complete":
        score += 40
        reasons.append(f"baseline_{baseline_status}")

    baseline_set = set(baseline_flags)
    candidate_set = set(candidate_flags)
    new_flags = sorted(candidate_set - baseline_set)
    resolved_flags = sorted(baseline_set - candidate_set)
    if new_flags:
        score += 50
        reasons.append("candidate_new_flags")
    if resolved_flags:
        score += 10
        reasons.append("candidate_resolved_flags")
    if baseline_set and candidate_set and baseline_set != candidate_set:
        score += 20
        reasons.append("flag_profile_changed")

    abs_delta = abs(word_delta)
    if abs_delta >= 150:
        score += 8
        reasons.append("large_length_delta")
    elif abs_delta >= 75:
        score += 4
        reasons.append("medium_length_delta")
    if baseline_words and candidate_words < baseline_words * 0.6:
        score += 6
        reasons.append("candidate_much_shorter")
    if baseline_words and candidate_words > baseline_words * 1.6:
        score += 4
        reasons.append("candidate_much_longer")
    return score, reasons


def verdict_for(baseline_status: str, candidate_status: str, baseline_flags: list[str], candidate_flags: list[str]) -> str:
    if baseline_status != "complete" or candidate_status != "complete":
        return "incomplete_pair"
    baseline_set = set(baseline_flags)
    candidate_set = set(candidate_flags)
    if not baseline_set and not candidate_set:
        return "both_clean"
    if candidate_set - baseline_set:
        return "candidate_new_flags"
    if baseline_set - candidate_set and not candidate_set:
        return "candidate_resolved_baseline_flags"
    if baseline_set == candidate_set:
        return "both_flagged_same"
    return "flag_profile_changed"


def compare_models(
    *,
    prompts: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    baseline_model: str,
    candidate_model: str,
    generation_files: list[str] | None = None,
) -> dict[str, Any]:
    by_pair, duplicate_rows = index_rows(rows)
    comparisons: list[dict[str, Any]] = []

    for prompt in prompts:
        prompt_id = str(prompt["id"])
        pillar = str(prompt.get("pillar") or "unknown")
        baseline_row = by_pair.get((baseline_model, prompt_id))
        candidate_row = by_pair.get((candidate_model, prompt_id))
        baseline_status = row_status(baseline_row)
        candidate_status = row_status(candidate_row)
        baseline_flags = hard_prompt_analyze.quality_flags(baseline_row) if baseline_row else []
        candidate_flags = hard_prompt_analyze.quality_flags(candidate_row) if candidate_row else []
        baseline_words = row_word_count(baseline_row)
        candidate_words = row_word_count(candidate_row)
        word_delta = candidate_words - baseline_words
        review_score, review_reasons = review_score_and_reasons(
            baseline_status=baseline_status,
            candidate_status=candidate_status,
            baseline_flags=baseline_flags,
            candidate_flags=candidate_flags,
            word_delta=word_delta,
            baseline_words=baseline_words,
            candidate_words=candidate_words,
        )
        baseline_response = str((baseline_row or {}).get("response") or "")
        candidate_response = str((candidate_row or {}).get("response") or "")
        comparisons.append(
            {
                "prompt_id": prompt_id,
                "pillar": pillar,
                "prompt": str(prompt.get("prompt") or ""),
                "baseline": {
                    "model_id": baseline_model,
                    "status": baseline_status,
                    "word_count": baseline_words,
                    "flags": baseline_flags,
                    "response": baseline_response,
                    "excerpt": response_excerpt(baseline_response),
                },
                "candidate": {
                    "model_id": candidate_model,
                    "status": candidate_status,
                    "word_count": candidate_words,
                    "flags": candidate_flags,
                    "response": candidate_response,
                    "excerpt": response_excerpt(candidate_response),
                },
                "word_delta": word_delta,
                "length_ratio": round(candidate_words / baseline_words, 3) if baseline_words else None,
                "baseline_only_flags": sorted(set(baseline_flags) - set(candidate_flags)),
                "candidate_only_flags": sorted(set(candidate_flags) - set(baseline_flags)),
                "shared_flags": sorted(set(baseline_flags) & set(candidate_flags)),
                "verdict": verdict_for(baseline_status, candidate_status, baseline_flags, candidate_flags),
                "review_priority_score": review_score,
                "review_reasons": review_reasons,
            }
        )

    compared = [
        row
        for row in comparisons
        if row["baseline"]["status"] == "complete" and row["candidate"]["status"] == "complete"
    ]
    missing_pairs = [
        {
            "prompt_id": row["prompt_id"],
            "baseline_status": row["baseline"]["status"],
            "candidate_status": row["candidate"]["status"],
        }
        for row in comparisons
        if row["baseline"]["status"] != "complete" or row["candidate"]["status"] != "complete"
    ]
    review_queue = [
        {
            "prompt_id": row["prompt_id"],
            "pillar": row["pillar"],
            "verdict": row["verdict"],
            "review_priority_score": row["review_priority_score"],
            "review_reasons": row["review_reasons"],
            "word_delta": row["word_delta"],
            "baseline_flags": row["baseline"]["flags"],
            "candidate_flags": row["candidate"]["flags"],
        }
        for row in sorted(comparisons, key=lambda item: (-item["review_priority_score"], item["prompt_id"]))
        if row["review_priority_score"] > 0
    ]
    summary = {
        "expected_prompts": len(prompts),
        "compared_prompts": len(compared),
        "missing_or_failed_pairs": len(missing_pairs),
        "baseline_flagged_prompts": sum(1 for row in comparisons if row["baseline"]["flags"]),
        "candidate_flagged_prompts": sum(1 for row in comparisons if row["candidate"]["flags"]),
        "candidate_new_flag_prompts": sum(1 for row in comparisons if row["candidate_only_flags"]),
        "candidate_resolved_flag_prompts": sum(1 for row in comparisons if row["baseline_only_flags"]),
        "both_clean_prompts": sum(1 for row in comparisons if row["verdict"] == "both_clean"),
        "large_length_delta_prompts": sum(1 for row in comparisons if abs(row["word_delta"]) >= 150),
    }
    status = "complete" if not missing_pairs else "incomplete"
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": status,
        "baseline_model": baseline_model,
        "candidate_model": candidate_model,
        "prompts": str(DEFAULT_PROMPTS),
        "generation_files": generation_files or [],
        "duplicate_generation_rows": duplicate_rows,
        "summary": summary,
        "missing_pairs": missing_pairs,
        "review_queue": review_queue,
        "comparisons": comparisons,
    }


def write_html(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    summary = report["summary"]
    review_rows = "".join(
        "<tr>"
        f"<td>{escape(item['prompt_id'])}</td>"
        f"<td>{escape(item['pillar'])}</td>"
        f"<td>{item['review_priority_score']}</td>"
        f"<td>{escape(item['verdict'])}</td>"
        f"<td>{escape(', '.join(item['review_reasons']))}</td>"
        f"<td>{item['word_delta']}</td>"
        f"<td>{escape(', '.join(item['baseline_flags']))}</td>"
        f"<td>{escape(', '.join(item['candidate_flags']))}</td>"
        "</tr>"
        for item in report["review_queue"]
    )
    comparison_rows = "".join(
        "<tr>"
        f"<td>{escape(row['prompt_id'])}</td>"
        f"<td>{escape(row['pillar'])}</td>"
        f"<td>{escape(row['verdict'])}</td>"
        f"<td>{row['baseline']['word_count']}</td>"
        f"<td>{row['candidate']['word_count']}</td>"
        f"<td>{row['word_delta']}</td>"
        f"<td>{escape(', '.join(row['baseline']['flags']))}</td>"
        f"<td>{escape(', '.join(row['candidate']['flags']))}</td>"
        "</tr>"
        for row in report["comparisons"]
    )
    detail_blocks = "".join(
        "<details>"
        f"<summary>{escape(row['prompt_id'])} · {escape(row['pillar'])} · {escape(row['verdict'])}</summary>"
        f"<p><b>Prompt:</b> {escape(row['prompt'])}</p>"
        f"<h3>{escape(report['baseline_model'])}</h3><p>{escape(row['baseline']['excerpt'])}</p>"
        f"<h3>{escape(report['candidate_model'])}</h3><p>{escape(row['candidate']['excerpt'])}</p>"
        "</details>"
        for row in report["comparisons"]
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hard Prompt Model Comparison</title>
<style>
body{{margin:0;background:#f6f3ed;color:#17212b;font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(20px,calc((100vw - 1180px)/2))}}main{{max-width:1180px;margin:auto;padding:20px}}
h1{{font-size:clamp(30px,5vw,52px);margin:8px 0;letter-spacing:0}}section,.metric,details{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 8px 24px rgba(23,33,43,.05)}}
section,details{{margin:14px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5d6877;background:#f8fafc}}code{{background:#eef2f7;padding:1px 4px;border-radius:4px}}summary{{cursor:pointer;font-weight:700}}@media(max-width:820px){{table{{display:block;overflow-x:auto;white-space:nowrap}}}}@media print{{section,.metric,details{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(str(report['generated_at']))}</div><h1>Hard Prompt Model Comparison</h1><p>{escape(report['candidate_model'])} versus {escape(report['baseline_model'])}, local generations only, no API judging.</p></header>
<main>
<div class="metrics">
<div class="metric"><b>Status</b><br>{escape(report['status'])}</div>
<div class="metric"><b>Compared</b><br>{summary['compared_prompts']}/{summary['expected_prompts']}</div>
<div class="metric"><b>Candidate Flags</b><br>{summary['candidate_flagged_prompts']}</div>
<div class="metric"><b>Baseline Flags</b><br>{summary['baseline_flagged_prompts']}</div>
<div class="metric"><b>New Candidate Flags</b><br>{summary['candidate_new_flag_prompts']}</div>
<div class="metric"><b>Resolved Baseline Flags</b><br>{summary['candidate_resolved_flag_prompts']}</div>
</div>
<section><h2>Review Queue</h2><table><thead><tr><th>Prompt</th><th>Pillar</th><th>Score</th><th>Verdict</th><th>Reasons</th><th>Word Delta</th><th>Baseline Flags</th><th>Candidate Flags</th></tr></thead><tbody>{review_rows}</tbody></table></section>
<section><h2>All Prompt Deltas</h2><table><thead><tr><th>Prompt</th><th>Pillar</th><th>Verdict</th><th>Baseline Words</th><th>Candidate Words</th><th>Delta</th><th>Baseline Flags</th><th>Candidate Flags</th></tr></thead><tbody>{comparison_rows}</tbody></table></section>
<section><h2>Response Excerpts</h2>{detail_blocks}</section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--generations", type=Path, nargs="+", default=DEFAULT_GENERATIONS)
    parser.add_argument("--baseline-model", default="v2_best")
    parser.add_argument("--candidate-model", default="v2_2_iter40")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-html", type=Path, default=DEFAULT_OUTPUT_HTML)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    prompts = load_jsonl(args.prompts)
    rows: list[dict[str, Any]] = []
    for path in args.generations:
        rows.extend(load_jsonl(path))
    report = compare_models(
        prompts=prompts,
        rows=rows,
        baseline_model=args.baseline_model,
        candidate_model=args.candidate_model,
        generation_files=[str(path) for path in args.generations],
    )
    report["prompts"] = str(args.prompts)
    write_json(args.output_json, report)
    write_html(args.output_html, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "compared_prompts": report["summary"]["compared_prompts"],
                "candidate_flagged_prompts": report["summary"]["candidate_flagged_prompts"],
                "baseline_flagged_prompts": report["summary"]["baseline_flagged_prompts"],
                "review_queue": len(report["review_queue"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
