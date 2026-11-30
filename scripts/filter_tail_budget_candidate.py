#!/usr/bin/env python3
"""Build a train candidate by excluding rows with audited answer-tail truncation risk."""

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


def risky_rows_from_audit(audit: dict[str, Any]) -> list[dict[str, Any]]:
    return [row for row in audit.get("risk_rows", []) if row.get("answer_tail_risk")]


def build_manifest(
    *,
    input_train: Path,
    output_train: Path,
    audit_path: Path,
    audit: dict[str, Any],
    input_rows: list[dict[str, Any]] | None = None,
    output_rows: list[dict[str, Any]] | None = None,
    removed_rows: list[dict[str, Any]] | None = None,
    removed_audit_rows: list[dict[str, Any]] | None = None,
    severity: str = "pass",
    reason: str = "answer_tail_risk_rows_removed",
) -> dict[str, Any]:
    input_rows = input_rows or []
    output_rows = output_rows or []
    removed_rows = removed_rows or []
    removed_audit_rows = removed_audit_rows or []
    removed_sources = Counter(str(row.get("source") or "unknown") for row in removed_rows)
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "severity": severity,
        "reason": reason,
        "input_train": str(input_train),
        "output_train": str(output_train),
        "input_rows": len(input_rows),
        "removed_rows": len(removed_rows),
        "output_rows": len(output_rows),
        "removed_ids": [str(row.get("id")) for row in removed_rows],
        "removed_sources": dict(sorted(removed_sources.items())),
        "removed_tail_budget_rows": removed_audit_rows,
        "tail_budget_audit": {
            "path": str(audit_path),
            "candidate_path": audit.get("path"),
            "severity": audit.get("severity"),
            "max_seq_length": audit.get("max_seq_length"),
            "metrics": audit.get("metrics", {}),
        },
        "boundary": "Data filtering only. It does not run MLX, fuse, serve, or spend API budget.",
    }


def filter_candidate(
    *,
    input_train: Path,
    tail_budget_audit: Path,
    output_train: Path,
    manifest_path: Path,
) -> tuple[int, dict[str, Any]]:
    audit = load_json(tail_budget_audit)

    if input_train.resolve() == output_train.resolve():
        manifest = build_manifest(
            input_train=input_train,
            output_train=output_train,
            audit_path=tail_budget_audit,
            audit=audit,
            severity="fail",
            reason="refuses_to_overwrite_input_train",
        )
        write_json(manifest_path, manifest)
        return 1, manifest

    risk_rows = risky_rows_from_audit(audit)
    reported_risk_count = int(audit.get("metrics", {}).get("answer_tail_risk_rows", len(risk_rows)))
    if reported_risk_count != len(risk_rows):
        manifest = build_manifest(
            input_train=input_train,
            output_train=output_train,
            audit_path=tail_budget_audit,
            audit=audit,
            severity="fail",
            reason="tail_audit_risk_rows_truncated",
        )
        manifest["reported_answer_tail_risk_rows"] = reported_risk_count
        manifest["provided_answer_tail_risk_rows"] = len(risk_rows)
        write_json(manifest_path, manifest)
        return 1, manifest

    missing_ids = [row for row in risk_rows if not str(row.get("id", "")).strip()]
    if missing_ids:
        manifest = build_manifest(
            input_train=input_train,
            output_train=output_train,
            audit_path=tail_budget_audit,
            audit=audit,
            severity="fail",
            reason="tail_audit_risk_row_missing_id",
        )
        manifest["missing_id_risk_rows"] = missing_ids
        write_json(manifest_path, manifest)
        return 1, manifest

    input_rows = load_jsonl(input_train)
    risk_ids = {str(row["id"]) for row in risk_rows}
    output_rows = [row for row in input_rows if str(row.get("id")) not in risk_ids]
    removed_rows = [row for row in input_rows if str(row.get("id")) in risk_ids]
    missing_in_train = sorted(risk_ids - {str(row.get("id")) for row in removed_rows})
    severity = "pass"
    reason = "answer_tail_risk_rows_removed" if removed_rows else "no_answer_tail_risk_rows"
    if missing_in_train:
        severity = "fail"
        reason = "tail_audit_risk_ids_missing_from_train"
    manifest = build_manifest(
        input_train=input_train,
        output_train=output_train,
        audit_path=tail_budget_audit,
        audit=audit,
        input_rows=input_rows,
        output_rows=output_rows,
        removed_rows=removed_rows,
        removed_audit_rows=risk_rows,
        severity=severity,
        reason=reason,
    )
    manifest["missing_risk_ids"] = missing_in_train
    write_json(manifest_path, manifest)
    if severity != "pass":
        return 1, manifest
    write_jsonl(output_train, output_rows)
    return 0, manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-train", type=Path, required=True)
    parser.add_argument("--tail-budget-audit", type=Path, required=True)
    parser.add_argument("--output-train", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rc, manifest = filter_candidate(
        input_train=args.input_train,
        tail_budget_audit=args.tail_budget_audit,
        output_train=args.output_train,
        manifest_path=args.manifest,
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
