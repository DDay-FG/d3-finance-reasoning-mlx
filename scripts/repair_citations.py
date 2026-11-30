#!/usr/bin/env python3
"""Append missing gold span citations to governed evidence-bearing repair rows."""

from __future__ import annotations

import argparse
import copy
import json
import re
import time
from pathlib import Path
from typing import Any

try:
    from scripts import retrieval_manifest
except ImportError:  # pragma: no cover - direct script execution fallback
    import retrieval_manifest  # type: ignore


SPAN_REF_RE = re.compile(r"\[\[span:([A-Za-z0-9_.:-]+)\]\]")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def assistant_message(row: dict[str, Any]) -> dict[str, Any] | None:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return None
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "assistant":
            return message
    return None


def row_id(row: dict[str, Any], index: int = 0) -> str:
    return str(row.get("id") or row.get("row_id") or f"row-{index:06d}")


def cited_span_ids(text: str) -> set[str]:
    return set(SPAN_REF_RE.findall(text))


def first_gold_span_id(row: dict[str, Any]) -> str | None:
    spans = retrieval_manifest.evidence_spans(row)
    if not spans:
        return None
    return str(spans[0]["span_id"])


def repair_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    repaired: list[dict[str, Any]] = []
    changed: list[str] = []
    already_cited = 0
    skipped_no_span = 0
    skipped_no_assistant = 0
    for index, row in enumerate(rows, start=1):
        new_row = copy.deepcopy(row)
        rid = row_id(new_row, index)
        span_id = first_gold_span_id(new_row)
        if span_id is None:
            skipped_no_span += 1
            repaired.append(new_row)
            continue
        assistant = assistant_message(new_row)
        if assistant is None or not isinstance(assistant.get("content"), str):
            skipped_no_assistant += 1
            repaired.append(new_row)
            continue
        content = assistant["content"].rstrip()
        if span_id in cited_span_ids(content):
            already_cited += 1
            repaired.append(new_row)
            continue
        assistant["content"] = f"{content} [[span:{span_id}]]"
        metadata = new_row.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
            new_row["metadata"] = metadata
        metadata["citation_repair"] = {
            "method": "append_missing_gold_span_citation",
            "span_id": span_id,
            "repaired_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        changed.append(rid)
        repaired.append(new_row)
    return repaired, {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "rows": len(rows),
        "changed_rows": len(changed),
        "changed_row_ids": changed,
        "already_cited_rows": already_cited,
        "skipped_no_span_rows": skipped_no_span,
        "skipped_no_assistant_rows": skipped_no_assistant,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report-json", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows = retrieval_manifest.load_jsonl(args.input)
    repaired, report = repair_rows(rows)
    report["input"] = str(args.input)
    report["output"] = str(args.output)
    write_jsonl(args.output, repaired)
    write_json(args.report_json, report)
    print(
        json.dumps(
            {
                "rows": report["rows"],
                "changed_rows": report["changed_rows"],
                "already_cited_rows": report["already_cited_rows"],
                "skipped_no_span_rows": report["skipped_no_span_rows"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
