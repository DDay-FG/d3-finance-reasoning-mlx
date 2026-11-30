#!/usr/bin/env python3
"""Build a train candidate by excluding audited thin-reasoning rows."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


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


def row_id(row: dict[str, Any]) -> str:
    return str(row.get("id") or "").strip()


def row_source(row: dict[str, Any]) -> str:
    return str(row.get("source") or "unknown")


def build_manifest(
    *,
    input_train: Path,
    output_train: Path,
    audit_path: Path,
    audit: dict[str, Any],
    input_rows: list[dict[str, Any]] | None = None,
    output_rows: list[dict[str, Any]] | None = None,
    removed_rows: list[dict[str, Any]] | None = None,
    approved_missing_think_rows: list[dict[str, Any]] | None = None,
    severity: str = "pass",
    reason: str = "short_reasoning_rows_removed",
) -> dict[str, Any]:
    input_rows = input_rows or []
    output_rows = output_rows or []
    removed_rows = removed_rows or []
    approved_missing_think_rows = approved_missing_think_rows or []
    removed_sources = Counter(row_source(row) for row in removed_rows)
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "severity": severity,
        "reason": reason,
        "input_train": str(input_train),
        "output_train": str(output_train),
        "input_rows": len(input_rows),
        "removed_rows": len(removed_rows),
        "output_rows": len(output_rows),
        "removed_ids": [row_id(row) for row in removed_rows],
        "removed_sources": dict(sorted(removed_sources.items())),
        "approved_missing_think_ids": [str(row.get("id")) for row in approved_missing_think_rows],
        "approved_missing_think_rows": approved_missing_think_rows,
        "reasoning_audit": {
            "path": str(audit_path),
            "candidate_path": audit.get("path"),
            "severity": audit.get("severity"),
            "thresholds": audit.get("thresholds", {}),
            "metrics": audit.get("metrics", {}),
        },
        "boundary": "Data filtering only. It does not run MLX, fuse, serve, or spend API budget.",
    }


def require_full_sample(audit: dict[str, Any], key: str, reason: str) -> tuple[bool, dict[str, Any]]:
    metric_count = int(audit.get("metrics", {}).get(key, len(audit.get(key, []))) or 0)
    sample_rows = [row for row in audit.get(key, []) if isinstance(row, dict)]
    return metric_count == len(sample_rows), {"reason": reason, "metric_count": metric_count, "sample_count": len(sample_rows)}


def filter_candidate(
    *,
    input_train: Path,
    reasoning_audit: Path,
    output_train: Path,
    manifest_path: Path,
    approved_missing_think_sources: set[str] | None = None,
) -> tuple[int, dict[str, Any]]:
    audit = load_json(reasoning_audit)
    approved_sources = approved_missing_think_sources or set()

    if input_train.resolve() == output_train.resolve():
        manifest = build_manifest(
            input_train=input_train,
            output_train=output_train,
            audit_path=reasoning_audit,
            audit=audit,
            severity="fail",
            reason="refuses_to_overwrite_input_train",
        )
        write_json(manifest_path, manifest)
        return 1, manifest

    full_short, short_detail = require_full_sample(audit, "short_reasoning_rows", "reasoning_audit_short_rows_truncated")
    if not full_short:
        manifest = build_manifest(
            input_train=input_train,
            output_train=output_train,
            audit_path=reasoning_audit,
            audit=audit,
            severity="fail",
            reason=short_detail["reason"],
        )
        manifest.update(short_detail)
        write_json(manifest_path, manifest)
        return 1, manifest

    full_missing, missing_detail = require_full_sample(
        audit,
        "missing_think_rows",
        "reasoning_audit_missing_think_rows_truncated",
    )
    if not full_missing:
        manifest = build_manifest(
            input_train=input_train,
            output_train=output_train,
            audit_path=reasoning_audit,
            audit=audit,
            severity="fail",
            reason=missing_detail["reason"],
        )
        manifest.update(missing_detail)
        write_json(manifest_path, manifest)
        return 1, manifest

    missing_think_rows = [row for row in audit.get("missing_think_rows", []) if isinstance(row, dict)]
    unapproved_missing = [row for row in missing_think_rows if str(row.get("source") or "unknown") not in approved_sources]
    if unapproved_missing:
        manifest = build_manifest(
            input_train=input_train,
            output_train=output_train,
            audit_path=reasoning_audit,
            audit=audit,
            severity="fail",
            reason="unapproved_missing_think_rows",
        )
        manifest["unapproved_missing_think_ids"] = [str(row.get("id")) for row in unapproved_missing]
        manifest["unapproved_missing_think_rows"] = unapproved_missing
        write_json(manifest_path, manifest)
        return 1, manifest

    short_rows = [row for row in audit.get("short_reasoning_rows", []) if isinstance(row, dict)]
    short_ids = {str(row.get("id")) for row in short_rows if str(row.get("id") or "").strip()}
    if len(short_ids) != len(short_rows):
        manifest = build_manifest(
            input_train=input_train,
            output_train=output_train,
            audit_path=reasoning_audit,
            audit=audit,
            severity="fail",
            reason="short_reasoning_row_missing_id",
        )
        write_json(manifest_path, manifest)
        return 1, manifest

    input_rows = load_jsonl(input_train)
    output_rows = [row for row in input_rows if row_id(row) not in short_ids]
    removed_rows = [row for row in input_rows if row_id(row) in short_ids]
    missing_short_ids = sorted(short_ids - {row_id(row) for row in removed_rows})
    severity = "pass"
    reason = "short_reasoning_rows_removed" if removed_rows else "no_short_reasoning_rows"
    if missing_short_ids:
        severity = "fail"
        reason = "short_reasoning_ids_missing_from_train"

    manifest = build_manifest(
        input_train=input_train,
        output_train=output_train,
        audit_path=reasoning_audit,
        audit=audit,
        input_rows=input_rows,
        output_rows=output_rows,
        removed_rows=removed_rows,
        approved_missing_think_rows=missing_think_rows,
        severity=severity,
        reason=reason,
    )
    manifest["missing_short_reasoning_ids"] = missing_short_ids
    write_json(manifest_path, manifest)
    if severity != "pass":
        return 1, manifest
    write_jsonl(output_train, output_rows)
    return 0, manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-train", type=Path, required=True)
    parser.add_argument("--reasoning-audit", type=Path, required=True)
    parser.add_argument("--approved-missing-think-source", action="append", default=[])
    parser.add_argument("--output-train", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rc, manifest = filter_candidate(
        input_train=args.input_train,
        reasoning_audit=args.reasoning_audit,
        output_train=args.output_train,
        manifest_path=args.manifest,
        approved_missing_think_sources=set(args.approved_missing_think_source),
    )
    print(
        json.dumps(
            {
                "severity": manifest["severity"],
                "reason": manifest["reason"],
                "input_rows": manifest["input_rows"],
                "removed_rows": manifest["removed_rows"],
                "output_rows": manifest["output_rows"],
                "train": str(args.output_train),
                "manifest": str(args.manifest),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
