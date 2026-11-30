#!/usr/bin/env python3
"""Admission-controlled merge of governed repair rows into a train candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

try:
    from scripts import data_quality_audit
    from scripts import semantic_gate_audit
except ImportError:  # pragma: no cover - direct script execution fallback
    import data_quality_audit  # type: ignore
    import semantic_gate_audit  # type: ignore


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


def prompt_hash(row: dict[str, Any]) -> str:
    prompt = dedupe_prompt(data_quality_audit.user_prompt(row))
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def dedupe_prompt(prompt: str) -> str:
    text = prompt.strip()
    if "Question:" in text:
        text = text.split("Question:", 1)[1].strip()
    if "\nEvidence span" in text:
        text = text.split("\nEvidence span", 1)[0].strip()
    if "\nEvidence:" in text:
        text = text.split("\nEvidence:", 1)[0].strip()
    return " ".join(text.split()).lower()


def enforce_merge_required_gates(gate: dict[str, Any], required_gates: list[str]) -> dict[str, Any]:
    violations = list(gate.get("violations", []))
    for result in gate.get("row_results", []):
        passed = set(result.get("passed_gates", []))
        missing = [gate_name for gate_name in required_gates if gate_name not in passed]
        if missing:
            violations.append(
                {
                    "row_id": result.get("id"),
                    "source_id": result.get("source_id"),
                    "mode": result.get("mode"),
                    "reason": "missing merge-required gates: " + ", ".join(missing),
                    "missing_gates": missing,
                }
            )
    if violations:
        gate = dict(gate)
        gate["severity"] = "fail"
        gate["violations"] = violations
    return gate


def merge_rows(
    base_rows: list[dict[str, Any]],
    repair_rows: list[dict[str, Any]],
    registry: dict[str, Any],
    mode: str,
    max_seq_length: int = 1152,
    required_gates: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    required_gates = required_gates or ["deterministic_answer_validation"]
    gate = semantic_gate_audit.audit_rows(repair_rows, registry, default_mode=mode, max_seq_length=max_seq_length)
    gate = enforce_merge_required_gates(gate, required_gates)
    manifest: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "base_rows": len(base_rows),
        "input_repair_rows": len(repair_rows),
        "accepted_repair_rows": 0,
        "dropped_prompt_duplicates": 0,
        "mode": mode,
        "max_seq_length": max_seq_length,
        "merge_required_gates": required_gates,
        "semantic_gate": gate,
    }
    if gate["severity"] != "pass":
        return [], manifest

    seen = {prompt_hash(row) for row in base_rows}
    accepted: list[dict[str, Any]] = []
    for row in repair_rows:
        key = prompt_hash(row)
        if key in seen:
            manifest["dropped_prompt_duplicates"] += 1
            continue
        seen.add(key)
        accepted.append(row)
    manifest["accepted_repair_rows"] = len(accepted)
    manifest["output_rows"] = len(base_rows) + len(accepted)
    return base_rows + accepted, manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-train", type=Path, required=True)
    parser.add_argument("--repair-shard", type=Path, action="append", required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--mode", default="derived_task")
    parser.add_argument("--max-seq-length", type=int, default=1152)
    parser.add_argument("--required-gate", action="append", default=["deterministic_answer_validation"])
    parser.add_argument("--output-train", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repair_rows: list[dict[str, Any]] = []
    for repair_shard in args.repair_shard:
        repair_rows.extend(load_jsonl(repair_shard))
    merged, manifest = merge_rows(
        load_jsonl(args.base_train),
        repair_rows,
        load_json(args.registry),
        mode=args.mode,
        max_seq_length=args.max_seq_length,
        required_gates=args.required_gate,
    )
    manifest["inputs"] = {
        "base_train": str(args.base_train),
        "repair_shard": str(args.repair_shard[0]),
        "repair_shards": [str(path) for path in args.repair_shard],
        "registry": str(args.registry),
    }
    manifest["outputs"] = {"train": str(args.output_train), "manifest": str(args.manifest)}
    write_json(args.manifest, manifest)
    if manifest["semantic_gate"]["severity"] != "pass":
        print(json.dumps({"severity": "fail", "reason": "semantic_gate_failed", "manifest": str(args.manifest)}, indent=2))
        return 1
    write_jsonl(args.output_train, merged)
    print(
        json.dumps(
            {
                "severity": "pass",
                "output_rows": manifest["output_rows"],
                "accepted_repair_rows": manifest["accepted_repair_rows"],
                "dropped_prompt_duplicates": manifest["dropped_prompt_duplicates"],
                "train": str(args.output_train),
                "manifest": str(args.manifest),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
