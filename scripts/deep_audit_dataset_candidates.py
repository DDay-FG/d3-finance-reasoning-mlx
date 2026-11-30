#!/usr/bin/env python3
"""Bounded row-sample audit for shortlisted external dataset candidates."""

from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from html import escape
from pathlib import Path
from typing import Any


SAMPLE_PLAN: dict[str, list[dict[str, Any]]] = {
    "vidore/vidore_v3_finance_en": [
        {"config": "queries", "split": "test", "length": 24},
        {"config": "corpus", "split": "test", "length": 12},
        {"config": "qrels", "split": "test", "length": 24},
    ],
    "macrolens/MacroLens": [
        {"config": "scenarios_daily", "split": "train", "length": 20},
        {"config": "valuation_inputs_daily", "split": "train", "length": 20},
        {"config": "generation_inputs_daily", "split": "train", "length": 20},
        {"config": "generation_ground_truth_daily", "split": "train", "length": 20},
    ],
    "AgenticFinLab/PortBench-QA": [
        {"config": "default", "split": "train", "length": 24},
        {"config": "default", "split": "validation", "length": 24},
        {"config": "default", "split": "test", "length": 24},
    ],
    "AgenticFinLab/PortBench-Market": [
        {"config": "default", "split": "train", "length": 20},
    ],
    "FinWorkBench/Finch": [
        {"config": "Finch_Dataset_All", "split": "test", "length": 24},
    ],
    "mteb/Vidore3FinanceFrOCRRetrieval": [
        {"config": "english-queries", "split": "test", "length": 24},
        {"config": "english-corpus", "split": "test", "length": 12},
        {"config": "english-qrels", "split": "test", "length": 24},
    ],
    "yifishbossman/financial-analyst-data-lite": [
        {"config": "default", "split": "train", "length": 20},
    ],
    "tradecatlabs/binance-futures-ohlcv-2018-2026": [
        {"config": "default", "split": "train", "length": 20},
    ],
}


QUESTION_KEYS = {"question", "query", "instruction", "instruction_en", "prompt", "attacker_problem"}
ANSWER_KEYS = {"answer", "raw_answers", "reference_outputs", "output", "assistant", "explanation"}
MARKDOWN_KEYS = {"markdown", "text", "context_summary"}
VISUAL_KEYS = {"image", "images", "bounding_boxes", "source_files", "reference_files"}
NUMERIC_HINTS = {
    "open",
    "high",
    "low",
    "close",
    "volume",
    "return",
    "value",
    "marketcap",
    "revenue",
    "income",
    "eps",
    "pe",
    "ebit",
    "price",
}


def fetch_rows(repo_id: str, config: str, split: str, length: int, cache_dir: Path, refresh: bool = False) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{repo_id.replace('/', '__')}__{config}__{split}__{length}.json"
    if cache_path.exists() and not refresh:
        return json.loads(cache_path.read_text())
    params = urllib.parse.urlencode(
        {"dataset": repo_id, "config": config, "split": split, "offset": 0, "length": length}
    )
    url = f"https://datasets-server.huggingface.co/rows?{params}"
    request = urllib.request.Request(url, headers={"User-Agent": "distill-tutor-deep-audit/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001 - captured as audit evidence.
        payload = {"error": repr(exc), "url": url}
    cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    time.sleep(0.1)
    return payload


def flatten_keys(value: Any, prefix: str = "") -> list[str]:
    if isinstance(value, dict):
        keys: list[str] = []
        for key, child in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            keys.append(name)
            keys.extend(flatten_keys(child, name))
        return keys
    if isinstance(value, list):
        keys: list[str] = []
        for child in value[:3]:
            keys.extend(flatten_keys(child, prefix))
        return keys
    return []


def text_len(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, str):
        return len(value)
    if isinstance(value, (int, float, bool)):
        return len(str(value))
    if isinstance(value, list):
        return sum(text_len(v) for v in value[:10])
    if isinstance(value, dict):
        return sum(text_len(v) for v in list(value.values())[:20])
    return len(str(value))


def row_has_key(row: dict[str, Any], keys: set[str]) -> bool:
    lowered = {str(k).lower() for k in row}
    return bool(lowered & keys)


def row_has_numeric_fields(row: dict[str, Any]) -> bool:
    for key, value in row.items():
        key_l = str(key).lower()
        if any(hint in key_l for hint in NUMERIC_HINTS) and isinstance(value, (int, float)):
            return True
    return False


def analyze_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    actual_rows = [item.get("row", item) for item in rows if isinstance(item, dict)]
    field_counts: dict[str, int] = {}
    lengths: list[int] = []
    question_like = answer_like = markdown_rows = visual_rows = numeric_rows = 0
    long_text_rows = 0
    for row in actual_rows:
        if not isinstance(row, dict):
            continue
        for key in row:
            field_counts[str(key)] = field_counts.get(str(key), 0) + 1
        lengths.append(text_len(row))
        long_text_rows += int(text_len(row) > 4500)
        question_like += int(row_has_key(row, QUESTION_KEYS))
        answer_like += int(row_has_key(row, ANSWER_KEYS))
        markdown_rows += int(row_has_key(row, MARKDOWN_KEYS))
        visual_rows += int(row_has_key(row, VISUAL_KEYS))
        numeric_rows += int(row_has_numeric_fields(row))
    sorted_lengths = sorted(lengths)
    p90 = sorted_lengths[int(0.9 * (len(sorted_lengths) - 1))] if sorted_lengths else 0
    return {
        "rows": len(actual_rows),
        "fields": sorted(field_counts, key=lambda k: (-field_counts[k], k))[:30],
        "question_like_rows": question_like,
        "answer_like_rows": answer_like,
        "markdown_rows": markdown_rows,
        "visual_field_rows": visual_rows,
        "numeric_field_rows": numeric_rows,
        "long_text_rows": long_text_rows,
        "avg_text_chars": round(sum(lengths) / len(lengths), 1) if lengths else 0,
        "p90_text_chars": p90,
    }


def preview_rows(rows: list[dict[str, Any]], limit: int = 2) -> list[dict[str, Any]]:
    previews: list[dict[str, Any]] = []
    for item in rows[:limit]:
        row = item.get("row", item) if isinstance(item, dict) else item
        if not isinstance(row, dict):
            continue
        previews.append({str(k): compact_value(v) for k, v in list(row.items())[:12]})
    return previews


def compact_value(value: Any, max_chars: int = 420) -> Any:
    if isinstance(value, str):
        return value[:max_chars] + ("..." if len(value) > max_chars else "")
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, list):
        return [compact_value(v, max_chars=160) for v in value[:4]]
    if isinstance(value, dict):
        return {str(k): compact_value(v, max_chars=160) for k, v in list(value.items())[:6]}
    return str(value)[:max_chars]


def decide_candidate(repo_id: str, sample_reports: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = [report.get("metrics", {}) for report in sample_reports]
    rows = sum(int(m.get("rows", 0)) for m in metrics)
    qa_rows = sum(int(m.get("question_like_rows", 0) and m.get("answer_like_rows", 0)) for m in metrics)
    markdown_rows = sum(int(m.get("markdown_rows", 0)) for m in metrics)
    visual_rows = sum(int(m.get("visual_field_rows", 0)) for m in metrics)
    numeric_rows = sum(int(m.get("numeric_field_rows", 0)) for m in metrics)
    avg_chars = max((float(m.get("avg_text_chars", 0)) for m in metrics), default=0)

    if repo_id == "AgenticFinLab/PortBench-QA":
        return {
            "decision": "eval_and_adjacent_repair_seed",
            "rationale": "Direct question/answer/explanation schema, but benchmark-shaped. Hold out native rows; generate adjacent variants for SFT.",
            "next_action": "Create local eval subset plus adjacent non-overlapping chart/portfolio repair prompts.",
        }
    if repo_id in {"FinWorkBench/Finch", "mteb/Vidore3FinanceFrOCRRetrieval"}:
        return {
            "decision": "eval_and_adjacent_repair_seed",
            "rationale": "Professional or OCR/retrieval benchmark shape. Useful to expose failures, then synthesize adjacent repair rows.",
            "next_action": "Keep native rows out of SFT; convert small evidence-grounded variants only after file/text extraction audit.",
        }
    if repo_id == "vidore/vidore_v3_finance_en":
        return {
            "decision": "text_document_repair_candidate",
            "rationale": "Queries, answers, qrels, and page markdown support finance-document/table reasoning once joined, deduped, and context-trimmed.",
            "next_action": "Build a small joined query-page-answer shard with bounded markdown context and evidence citation.",
        }
    if repo_id == "macrolens/MacroLens":
        return {
            "decision": "derive_checked_tasks_only",
            "rationale": "High finance signal but largely raw/tabular. Use deterministic transformations, not row copying.",
            "next_action": "Generate checked valuation, scenario, metric-comparison, and chart-selection prompts from compact windows.",
        }
    if repo_id in {
        "AgenticFinLab/PortBench-Market",
        "tradecatlabs/binance-futures-ohlcv-2018-2026",
    }:
        return {
            "decision": "derive_checked_tasks_only",
            "rationale": "Raw market/tabular data has numeric signal but no native instruction target.",
            "next_action": "Compute answers locally and train only generated prompt/answer rows with deterministic arithmetic.",
        }
    if repo_id == "yifishbossman/financial-analyst-data-lite":
        if avg_chars <= 50:
            return {
                "decision": "defer_file_level_audit_required",
                "rationale": "Viewer rows expose very short text values, so the useful finance tables likely live in repository files rather than train rows.",
                "next_action": "Inspect repository file layout and sample actual data files before treating this as a repair source.",
            }
        return {
            "decision": "derive_checked_tasks_only",
            "rationale": "Raw finance data has signal but no native instruction target.",
            "next_action": "Compute answers locally and train only generated prompt/answer rows with deterministic arithmetic.",
        }
    if qa_rows and rows:
        return {
            "decision": "sample_more_before_use",
            "rationale": "Sample contains QA-like rows, but repo-specific contamination and license rules are not yet resolved.",
            "next_action": "Inspect split intent, dedupe prompts, and quarantine benchmark rows.",
        }
    if markdown_rows or visual_rows or numeric_rows:
        return {
            "decision": "derive_checked_tasks_only",
            "rationale": "Sample has useful evidence fields but not direct SFT answers.",
            "next_action": "Convert to deterministic tasks only.",
        }
    return {
        "decision": "defer",
        "rationale": "Bounded sample did not prove a clean path to high-quality SFT or eval rows.",
        "next_action": "Do not ingest before stronger evidence.",
    }


def audit_candidates(source_report: Path, cache_dir: Path, refresh: bool = False) -> dict[str, Any]:
    source = json.loads(source_report.read_text())
    candidates = [record for record in source["records"] if record["repo_id"] in SAMPLE_PLAN]
    records: list[dict[str, Any]] = []
    for candidate in candidates:
        repo_id = candidate["repo_id"]
        samples: list[dict[str, Any]] = []
        for plan in SAMPLE_PLAN[repo_id]:
            payload = fetch_rows(
                repo_id,
                config=str(plan["config"]),
                split=str(plan["split"]),
                length=int(plan.get("length", 20)),
                cache_dir=cache_dir,
                refresh=refresh,
            )
            rows = payload.get("rows") if isinstance(payload.get("rows"), list) else []
            samples.append(
                {
                    "config": plan["config"],
                    "split": plan["split"],
                    "requested_rows": plan.get("length", 20),
                    "error": payload.get("error"),
                    "metrics": analyze_rows(rows),
                    "previews": preview_rows(rows),
                }
            )
        records.append(
            {
                "repo_id": repo_id,
                "source_rank": source["records"].index(candidate) + 1,
                "source_score": candidate["score"],
                "license": candidate.get("license"),
                "row_estimate": candidate.get("row_estimate"),
                "samples": samples,
                "decision": decide_candidate(repo_id, samples),
            }
        )
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source_report": str(source_report),
        "sample_policy": "Only datasets-server /rows JSON windows were fetched; no full dataset clone/download was attempted.",
        "candidate_count": len(records),
        "records": records,
    }


def write_html(report: dict[str, Any], path: Path) -> None:
    rows_html: list[str] = []
    details: list[str] = []
    for idx, record in enumerate(report["records"], 1):
        decision = record["decision"]["decision"]
        samples = record["samples"]
        total_rows = sum(s["metrics"]["rows"] for s in samples)
        qa = sum(min(s["metrics"]["question_like_rows"], s["metrics"]["answer_like_rows"]) for s in samples)
        markdown = sum(s["metrics"]["markdown_rows"] for s in samples)
        visual = sum(s["metrics"]["visual_field_rows"] for s in samples)
        numeric = sum(s["metrics"]["numeric_field_rows"] for s in samples)
        long_rows = sum(s["metrics"].get("long_text_rows", 0) for s in samples)
        rows_html.append(
            f"<tr><td>{idx}</td><td>{escape(record['repo_id'])}</td><td>{escape(decision)}</td>"
            f"<td>{total_rows}</td><td>{qa}</td><td>{markdown}</td><td>{visual}</td><td>{numeric}</td>"
            f"<td>{long_rows}</td><td>{escape(record['decision']['rationale'])}</td></tr>"
        )
        sample_blocks = []
        for sample in samples:
            sample_blocks.append(
                f"<h4>{escape(str(sample['config']))}/{escape(str(sample['split']))}</h4>"
                f"<p>Rows {sample['metrics']['rows']} · fields {escape(', '.join(sample['metrics']['fields'][:12]))}</p>"
                f"<pre>{escape(json.dumps(sample['previews'], indent=2, ensure_ascii=False))}</pre>"
            )
        details.append(
            f"<details><summary>{escape(record['repo_id'])} · {escape(decision)}</summary>"
            f"<p><b>Next action:</b> {escape(record['decision']['next_action'])}</p>"
            + "".join(sample_blocks)
            + "</details>"
        )
    data = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Distill Tutor Candidate Deep Audit</title>
<style>
body{{margin:0;background:#f6f3ec;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#182638;color:#f8fafc;padding:30px max(24px,calc((100vw - 1160px)/2))}}main{{max-width:1160px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,54px);margin:8px 0;letter-spacing:0}}section,details{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;margin:0 0 18px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
nav{{position:sticky;top:0;background:#fff;border-bottom:1px solid #d8dee7;padding:10px max(24px,calc((100vw - 1160px)/2));z-index:2}}a{{color:#2457a6}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;vertical-align:top;text-align:left}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}pre{{white-space:pre-wrap;overflow:auto;max-height:320px;background:#101923;color:#dce7f4;border-radius:8px;padding:12px}}.muted{{color:#5e6b7d}}@media(max-width:800px){{table{{font-size:12px}}}}@media(prefers-reduced-motion:reduce){{html{{scroll-behavior:auto}}}}@media print{{nav{{display:none}}section,details{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>Distill Tutor Deep Audit · {escape(report['generated_at'])}</div><h1>Candidate Row-Sample Audit</h1><p class="muted">{escape(report['sample_policy'])}</p></header>
<nav><a href="#verdict">Verdict</a> · <a href="#samples">Samples</a></nav>
<main><section id="verdict"><h2>Verdict</h2><p>The strongest next build path is not direct bulk ingestion. Use ViDoRe finance for joined evidence-grounded document/table repair rows, use MacroLens and raw market feeds only through deterministic task generation, and keep PortBench/Finch/MTEB-style benchmark rows out of SFT except as adjacent repair seeds.</p>
<table><thead><tr><th>#</th><th>Dataset</th><th>Decision</th><th>Sample Rows</th><th>QA Rows</th><th>Markdown</th><th>Visual</th><th>Numeric</th><th>Long Rows</th><th>Rationale</th></tr></thead><tbody>{''.join(rows_html)}</tbody></table></section>
<section id="samples"><h2>Sample Evidence</h2>{''.join(details)}</section></main>
<script id="report-data" type="application/json">{data}</script>
</body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("reports/dataset-candidate-row-cache"))
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-html", type=Path, required=True)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args(argv)
    report = audit_candidates(args.source_report, args.cache_dir, refresh=args.refresh)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    write_html(report, args.output_html)
    print(json.dumps({"candidates": report["candidate_count"], "json": str(args.output_json), "html": str(args.output_html)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
