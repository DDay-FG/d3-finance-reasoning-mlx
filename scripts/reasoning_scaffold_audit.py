#!/usr/bin/env python3
"""Audit reasoning scaffold coverage in chat training rows."""

from __future__ import annotations

import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path
import time
from typing import Any

try:
    from scripts.data_quality_audit import assistant_content, post_think_answer
except ModuleNotFoundError:  # pragma: no cover - direct execution fallback
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.data_quality_audit import assistant_content, post_think_answer


DEFAULT_MIN_REASONING_WORDS = 8
DEFAULT_MIN_ANSWER_WORDS = 8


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


def row_source(row: dict[str, Any]) -> str:
    return str(row.get("source") or "unknown")


def has_think_scaffold(text: str) -> bool:
    return "<think>" in text and "</think>" in text


def reasoning_text(text: str) -> str:
    if not has_think_scaffold(text):
        return ""
    return text.split("<think>", 1)[1].split("</think>", 1)[0].strip()


def sample_item(row: dict[str, Any], text: str, **extra: Any) -> dict[str, Any]:
    item = {
        "id": row.get("id"),
        "source": row_source(row),
        "assistant_preview": " ".join(text.split())[:220],
    }
    item.update(extra)
    return item


def build_report(
    *,
    path: Path,
    min_reasoning_words: int = DEFAULT_MIN_REASONING_WORDS,
    min_answer_words: int = DEFAULT_MIN_ANSWER_WORDS,
    sample_limit: int = 25,
    approved_missing_think_sources: set[str] | None = None,
) -> dict[str, Any]:
    rows = load_jsonl(path)
    missing_think: list[dict[str, Any]] = []
    approved_missing_think: list[dict[str, Any]] = []
    short_reasoning: list[dict[str, Any]] = []
    short_answer: list[dict[str, Any]] = []
    think_rows = 0
    answer_lengths: list[int] = []
    reasoning_lengths: list[int] = []
    missing_sources: Counter[str] = Counter()
    approved_sources = approved_missing_think_sources or set()

    for row in rows:
        text = assistant_content(row)
        answer = post_think_answer(text)
        answer_words = len(answer.split())
        answer_lengths.append(answer_words)
        if has_think_scaffold(text):
            think_rows += 1
            reasoning_words = len(reasoning_text(text).split())
            reasoning_lengths.append(reasoning_words)
            if reasoning_words < min_reasoning_words:
                short_reasoning.append(
                    sample_item(row, text, reasoning_words=reasoning_words, min_reasoning_words=min_reasoning_words)
                )
        else:
            item = sample_item(row, text, answer_words=answer_words)
            source = row_source(row)
            if source in approved_sources:
                approved_missing_think.append(item)
            else:
                missing_think.append(item)
                missing_sources[source] += 1
        if 0 < answer_words < min_answer_words:
            short_answer.append(sample_item(row, text, answer_words=answer_words, min_answer_words=min_answer_words))

    severity = "warn" if missing_think or short_reasoning or short_answer else "pass"
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "severity": severity,
        "path": str(path),
        "thresholds": {
            "min_reasoning_words": min_reasoning_words,
            "min_answer_words": min_answer_words,
        },
        "metrics": {
            "rows": len(rows),
            "with_think_rows": think_rows,
            "missing_think_rows": len(missing_think),
            "approved_missing_think_rows": len(approved_missing_think),
            "missing_think_sources": dict(sorted(missing_sources.items())),
            "short_reasoning_rows": len(short_reasoning),
            "short_answer_rows": len(short_answer),
            "min_reasoning_words_observed": min(reasoning_lengths) if reasoning_lengths else None,
            "min_answer_words_observed": min(answer_lengths) if answer_lengths else None,
        },
        "missing_think_rows": missing_think[:sample_limit],
        "approved_missing_think_rows": approved_missing_think[:sample_limit],
        "short_reasoning_rows": short_reasoning[:sample_limit],
        "short_answer_rows": short_answer[:sample_limit],
        "boundary": "Audit only. It does not mutate data, run MLX, fuse, serve, or spend API budget.",
    }


def write_html(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    metric_cards = "".join(
        f"<div class=\"metric\"><b>{escape(str(key))}</b><br>{escape(str(value))}</div>"
        for key, value in report["metrics"].items()
    )

    def rows(items: list[dict[str, Any]]) -> str:
        return "".join(
            "<tr>"
            f"<td>{escape(str(item.get('id')))}</td>"
            f"<td>{escape(str(item.get('source')))}</td>"
            f"<td>{escape(str(item.get('assistant_preview')))}</td>"
            "</tr>"
            for item in items
        ) or '<tr><td colspan="3">None</td></tr>'

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reasoning Scaffold Audit</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1120px)/2))}}main{{max-width:1120px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,50px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
section{{margin:16px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}code{{background:#eef2f7;border:1px solid #dbe3ed;border-radius:5px;padding:1px 4px;font:12px/1.45 ui-monospace,Menlo,Consolas,monospace;overflow-wrap:anywhere}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(str(report['generated_at']))}</div><h1>Reasoning Scaffold Audit</h1><p>{escape(report['boundary'])}</p></header>
<main>
<div class="metrics"><div class="metric"><b>Severity</b><br>{escape(report['severity'])}</div>{metric_cards}</div>
<section><h2>Missing Think Scaffolds</h2><table><thead><tr><th>ID</th><th>Source</th><th>Assistant Preview</th></tr></thead><tbody>{rows(report['missing_think_rows'])}</tbody></table></section>
<section><h2>Approved Direct Answers</h2><table><thead><tr><th>ID</th><th>Source</th><th>Assistant Preview</th></tr></thead><tbody>{rows(report.get('approved_missing_think_rows', []))}</tbody></table></section>
<section><h2>Short Reasoning</h2><table><thead><tr><th>ID</th><th>Source</th><th>Assistant Preview</th></tr></thead><tbody>{rows(report['short_reasoning_rows'])}</tbody></table></section>
<section><h2>Short Answers</h2><table><thead><tr><th>ID</th><th>Source</th><th>Assistant Preview</th></tr></thead><tbody>{rows(report['short_answer_rows'])}</tbody></table></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--min-reasoning-words", type=int, default=DEFAULT_MIN_REASONING_WORDS)
    parser.add_argument("--min-answer-words", type=int, default=DEFAULT_MIN_ANSWER_WORDS)
    parser.add_argument("--sample-limit", type=int, default=25)
    parser.add_argument("--approved-missing-think-source", action="append", default=[])
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-html", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_report(
        path=args.path,
        min_reasoning_words=args.min_reasoning_words,
        min_answer_words=args.min_answer_words,
        sample_limit=args.sample_limit,
        approved_missing_think_sources=set(args.approved_missing_think_source),
    )
    write_json(args.output_json, report)
    if args.output_html:
        write_html(args.output_html, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["severity"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
