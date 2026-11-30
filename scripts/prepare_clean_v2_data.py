#!/usr/bin/env python3
"""Build stricter v2 MLX splits from packaged data with quarantine manifest."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

from scripts.data_quality_audit import assistant_content, has_unbalanced_code_fence, is_placeholder_answer


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def static_reject_reason(row: dict[str, Any], keep_chart_facts: bool) -> str | None:
    if row.get("source") == "chart-facts" and not keep_chart_facts:
        return "chart_facts_quarantined"
    text = assistant_content(row)
    if is_placeholder_answer(text):
        return "placeholder_answer"
    if has_unbalanced_code_fence(text):
        return "unbalanced_code_fence_pretrim"
    return None


def clean_rows(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    max_seq_length: int,
    keep_chart_facts: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Counter]:
    from scripts.tail_preserve_mlx import trim_reasoning

    clean: list[dict[str, Any]] = []
    quarantine: list[dict[str, Any]] = []
    reasons: Counter = Counter()

    for row in rows:
        reason = static_reject_reason(row, keep_chart_facts=keep_chart_facts)
        if reason is None:
            trimmed, stats = trim_reasoning(row, tokenizer, max_seq_length)
            if stats.get("answer_trimmed"):
                reason = "answer_would_trim"
            elif has_unbalanced_code_fence(assistant_content(trimmed)):
                reason = "unbalanced_code_fence_posttrim"
            else:
                clean.append(trimmed)
                continue

        reasons[reason] += 1
        quarantine.append(
            {
                "reason": reason,
                "id": row.get("id"),
                "source": row.get("source"),
                "pillar": row.get("pillar"),
                "messages": row.get("messages", []),
            }
        )

    return clean, quarantine, reasons


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--package", default="datasets/fg-finance-dataviz-distill/v1.0.0")
    parser.add_argument("--out-train-dir", default="data/mlx_v2_clean_trainonly", type=Path)
    parser.add_argument("--out-eval-dir", default="data/mlx_v2_clean_valid_as_test", type=Path)
    parser.add_argument("--quarantine", default="data/quarantine_v2_clean.jsonl", type=Path)
    parser.add_argument("--manifest", default="data/mlx_v2_clean_manifest.json", type=Path)
    parser.add_argument("--model", default="mlx-community/Qwen3.6-27B-8bit")
    parser.add_argument("--max-seq-length", type=int, default=1152)
    parser.add_argument("--keep-chart-facts", action="store_true")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    root = args.root
    pkg = root / args.package
    train_rows = load_jsonl(pkg / "data/train.jsonl")
    valid_rows = load_jsonl(pkg / "data/validation.jsonl")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    clean_train, quarantine_train, reasons_train = clean_rows(
        train_rows,
        tokenizer,
        args.max_seq_length,
        keep_chart_facts=args.keep_chart_facts,
    )
    clean_valid, quarantine_valid, reasons_valid = clean_rows(
        valid_rows,
        tokenizer,
        args.max_seq_length,
        keep_chart_facts=args.keep_chart_facts,
    )

    out_train = root / args.out_train_dir
    out_eval = root / args.out_eval_dir
    write_jsonl(out_train / "train.jsonl", clean_train)
    for stale in (out_train / "valid.jsonl", out_train / "test.jsonl"):
        if stale.exists():
            stale.unlink()
    write_jsonl(out_eval / "test.jsonl", clean_valid)
    for stale in (out_eval / "train.jsonl", out_eval / "valid.jsonl"):
        if stale.exists():
            stale.unlink()

    quarantine = quarantine_train + quarantine_valid
    write_jsonl(root / args.quarantine, quarantine)

    manifest = {
        "source_package": str(pkg),
        "max_seq_length": args.max_seq_length,
        "keep_chart_facts": args.keep_chart_facts,
        "train": {
            "input_rows": len(train_rows),
            "clean_rows": len(clean_train),
            "quarantine_rows": len(quarantine_train),
            "quarantine_reasons": dict(reasons_train),
        },
        "validation": {
            "input_rows": len(valid_rows),
            "clean_rows": len(clean_valid),
            "quarantine_rows": len(quarantine_valid),
            "quarantine_reasons": dict(reasons_valid),
        },
        "outputs": {
            "train_dir": str(out_train),
            "eval_dir": str(out_eval),
            "quarantine": str(root / args.quarantine),
        },
    }
    (root / args.manifest).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
