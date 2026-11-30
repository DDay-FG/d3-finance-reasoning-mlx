#!/usr/bin/env python3
"""Audit whether chat rows fit the verified MLX sequence budget."""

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
except ModuleNotFoundError:  # pragma: no cover - direct script execution fallback
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.data_quality_audit import assistant_content, post_think_answer


DEFAULT_MODEL = "mlx-community/Qwen3.6-27B-8bit"
DEFAULT_MAX_SEQ = 1152


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def token_count(tokenizer: Any, messages: list[dict[str, Any]]) -> int:
    return len(tokenizer.apply_chat_template(messages, tools=None, return_dict=False))


def answer_token_count(tokenizer: Any, row: dict[str, Any]) -> int:
    answer = post_think_answer(assistant_content(row))
    return len(tokenizer.encode(answer, add_special_tokens=False)) if answer else 0


def row_source(row: dict[str, Any]) -> str:
    return str(row.get("source") or "unknown")


def row_audit(row: dict[str, Any], tokenizer: Any, max_seq_length: int) -> dict[str, Any]:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return {
            "id": row.get("id"),
            "source": row_source(row),
            "token_length": 0,
            "overflow_tokens": 0,
            "answer_tokens": 0,
            "answer_tail_dropped_tokens": 0,
            "over_max_seq": False,
            "answer_tail_risk": False,
            "malformed_for_token_audit": True,
        }
    length = token_count(tokenizer, messages)
    overflow = max(0, length - max_seq_length)
    answer_tokens = answer_token_count(tokenizer, row)
    answer_tail_dropped = min(overflow, answer_tokens)
    return {
        "id": row.get("id"),
        "source": row_source(row),
        "token_length": length,
        "overflow_tokens": overflow,
        "answer_tokens": answer_tokens,
        "answer_tail_dropped_tokens": answer_tail_dropped,
        "over_max_seq": overflow > 0,
        "answer_tail_risk": answer_tail_dropped > 0,
        "malformed_for_token_audit": False,
    }


def percentile(values: list[int], pct: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * pct)))
    return ordered[index]


def build_report(
    *,
    path: Path,
    tokenizer: Any,
    max_seq_length: int = DEFAULT_MAX_SEQ,
    sample_limit: int = 20,
) -> dict[str, Any]:
    rows = load_jsonl(path)
    row_reports = [row_audit(row, tokenizer, max_seq_length) for row in rows]
    lengths = [int(item["token_length"]) for item in row_reports if not item["malformed_for_token_audit"]]
    risk_rows = [item for item in row_reports if item["answer_tail_risk"]]
    over_rows = [item for item in row_reports if item["over_max_seq"]]
    source_counts = Counter(item["source"] for item in risk_rows)
    top_risks = sorted(risk_rows, key=lambda item: (int(item["answer_tail_dropped_tokens"]), int(item["overflow_tokens"])), reverse=True)[
        :sample_limit
    ]
    severity = "fail" if risk_rows else ("warn" if over_rows else "pass")
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "severity": severity,
        "path": str(path),
        "max_seq_length": max_seq_length,
        "metrics": {
            "rows": len(rows),
            "auditable_rows": len(lengths),
            "malformed_for_token_audit": sum(1 for item in row_reports if item["malformed_for_token_audit"]),
            "max_token_length": max(lengths) if lengths else None,
            "p95_token_length": percentile(lengths, 0.95),
            "over_max_seq_rows": len(over_rows),
            "answer_tail_risk_rows": len(risk_rows),
            "answer_tail_dropped_tokens": sum(int(item["answer_tail_dropped_tokens"]) for item in risk_rows),
            "risk_sources": dict(sorted(source_counts.items())),
        },
        "risk_rows": top_risks,
        "boundary": "Audit only. It does not mutate data, run MLX, fuse, serve, or spend API budget.",
    }


def write_html(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    cards = "".join(
        f"<div class=\"metric\"><b>{escape(str(key))}</b><br>{escape(str(value))}</div>"
        for key, value in report["metrics"].items()
    )
    rows = "".join(
        "<tr>"
        f"<td>{escape(str(item.get('id')))}</td>"
        f"<td>{escape(str(item.get('source')))}</td>"
        f"<td>{escape(str(item.get('token_length')))}</td>"
        f"<td>{escape(str(item.get('overflow_tokens')))}</td>"
        f"<td>{escape(str(item.get('answer_tail_dropped_tokens')))}</td>"
        "</tr>"
        for item in report["risk_rows"]
    ) or '<tr><td colspan="5">None</td></tr>'
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tail Budget Audit</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1120px)/2))}}main{{max-width:1120px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,50px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
section{{margin:16px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}code{{background:#eef2f7;border:1px solid #dbe3ed;border-radius:5px;padding:1px 4px;font:12px/1.45 ui-monospace,Menlo,Consolas,monospace;overflow-wrap:anywhere}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(str(report['generated_at']))}</div><h1>Tail Budget Audit</h1><p>{escape(report['boundary'])}</p></header>
<main>
<div class="metrics"><div class="metric"><b>Severity</b><br>{escape(report['severity'])}</div>{cards}</div>
<section><h2>Top Answer Tail Risks</h2><table><thead><tr><th>ID</th><th>Source</th><th>Tokens</th><th>Overflow</th><th>Answer Tail Dropped</th></tr></thead><tbody>{rows}</tbody></table></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-seq-length", type=int, default=DEFAULT_MAX_SEQ)
    parser.add_argument("--sample-limit", type=int, default=20)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-html", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    report = build_report(
        path=args.path,
        tokenizer=tokenizer,
        max_seq_length=args.max_seq_length,
        sample_limit=args.sample_limit,
    )
    write_json(args.output_json, report)
    if args.output_html:
        write_html(args.output_html, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["severity"] == "pass" else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
