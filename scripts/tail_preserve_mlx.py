#!/usr/bin/env python3
"""Trim MLX chat rows so target answers survive max_seq_length truncation.

The Qwen3.6/GatedDeltaNet training envelope is capped at 1152 tokens. mlx-lm
otherwise truncates long rows from the tail, which drops final answers from
many reasoning examples. This script keeps each row under the cap by trimming
the assistant thinking block first, and only trims the answer itself when even
an empty thinking block cannot fit.
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer


DEFAULT_MODEL = "mlx-community/Qwen3.6-27B-8bit"
DEFAULT_MAX_SEQ = 1152
REASONING_HEAD_TOKENS = 96
ANSWER_HEAD_FRACTION = 0.72


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def render_len(tokenizer: Any, messages: list[dict[str, str]]) -> int:
    return len(tokenizer.apply_chat_template(messages, tools=None, return_dict=False))


def with_assistant(row: dict[str, Any], content: str) -> list[dict[str, str]]:
    messages = list(row["messages"])
    messages[-1] = {**messages[-1], "content": content}
    return messages


def decode(tokenizer: Any, tokens: list[int]) -> str:
    return tokenizer.decode(tokens, skip_special_tokens=False).strip()


def head_tail_text(
    tokenizer: Any,
    text: str,
    total_tokens: int,
    head_fraction: float,
) -> str:
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) <= total_tokens:
        return text.strip()
    if total_tokens <= 0:
        return ""

    head_n = max(1, min(total_tokens, round(total_tokens * head_fraction)))
    tail_n = max(0, total_tokens - head_n)
    head = decode(tokenizer, tokens[:head_n])
    tail = decode(tokenizer, tokens[-tail_n:]) if tail_n else ""
    return (head + ("\n\n" + tail if tail else "")).strip()


def trim_reasoning(
    row: dict[str, Any],
    tokenizer: Any,
    max_seq: int,
) -> tuple[dict[str, Any], dict[str, int]]:
    messages = row["messages"]
    content = messages[-1]["content"]
    original_len = render_len(tokenizer, messages)
    stats = {
        "original_len": original_len,
        "trimmed_len": original_len,
        "reasoning_trimmed": 0,
        "answer_trimmed": 0,
        "unchanged": 1,
    }

    if original_len <= max_seq or "</think>" not in content or "<think>" not in content:
        return row, stats

    start = content.find("<think>")
    body_start = start + len("<think>")
    close = content.find("</think>", body_start)
    if close == -1:
        return row, stats

    prefix = content[:body_start]
    reasoning = content[body_start:close].strip()
    suffix = content[close:]
    empty_reasoning = f"{prefix}\n{suffix.lstrip()}"
    empty_len = render_len(tokenizer, with_assistant(row, empty_reasoning))

    reasoning_tokens = tokenizer.encode(reasoning, add_special_tokens=False)

    if empty_len <= max_seq:
        head_n = min(REASONING_HEAD_TOKENS, len(reasoning_tokens))

        def candidate(tail_n: int, head_tokens: int = head_n) -> str:
            if len(reasoning_tokens) <= head_tokens + tail_n:
                kept = reasoning
            else:
                head = decode(tokenizer, reasoning_tokens[:head_tokens])
                tail = decode(tokenizer, reasoning_tokens[-tail_n:]) if tail_n else ""
                kept = (head + ("\n\n" + tail if tail else "")).strip()
            return f"{prefix}\n{kept}\n{suffix.lstrip()}"

        if render_len(tokenizer, with_assistant(row, candidate(0))) > max_seq:
            head_n = 0

        lo, hi = 0, max(0, len(reasoning_tokens) - head_n)
        best = candidate(0, head_n)
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = candidate(mid, head_n)
            cand_len = render_len(tokenizer, with_assistant(row, cand))
            if cand_len <= max_seq:
                best = cand
                lo = mid + 1
            else:
                hi = mid - 1

        new_row = {**row, "messages": with_assistant(row, best)}
        stats.update(
            trimmed_len=render_len(tokenizer, new_row["messages"]),
            reasoning_trimmed=1,
            unchanged=0,
        )
        return new_row, stats

    # Rare case: the final answer itself is too long for the sequence budget.
    # Preserve the answer head and tail rather than letting mlx-lm drop the tail.
    answer = content[close + len("</think>") :].strip()

    def answer_candidate(total_answer_tokens: int) -> str:
        kept_answer = head_tail_text(
            tokenizer,
            answer,
            total_answer_tokens,
            ANSWER_HEAD_FRACTION,
        )
        return f"{prefix}\n</think>\n\n{kept_answer}".strip()

    answer_token_count = len(tokenizer.encode(answer, add_special_tokens=False))
    lo, hi = 1, answer_token_count
    best = answer_candidate(1)
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = answer_candidate(mid)
        cand_len = render_len(tokenizer, with_assistant(row, cand))
        if cand_len <= max_seq:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1

    new_row = {**row, "messages": with_assistant(row, best)}
    stats.update(
        trimmed_len=render_len(tokenizer, new_row["messages"]),
        reasoning_trimmed=1,
        answer_trimmed=1,
        unchanged=0,
    )
    return new_row, stats


def process_split(
    split_path: Path,
    tokenizer: Any,
    max_seq: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = load_jsonl(split_path)
    new_rows: list[dict[str, Any]] = []
    split_stats: dict[str, Any] = {
        "rows": len(rows),
        "over_before": 0,
        "over_after": 0,
        "reasoning_trimmed": 0,
        "answer_trimmed": 0,
        "unchanged": 0,
        "max_len_before": 0,
        "max_len_after": 0,
    }

    for row in rows:
        new_row, stats = trim_reasoning(row, tokenizer, max_seq)
        new_len = render_len(tokenizer, new_row["messages"])
        split_stats["over_before"] += int(stats["original_len"] > max_seq)
        split_stats["over_after"] += int(new_len > max_seq)
        split_stats["reasoning_trimmed"] += stats["reasoning_trimmed"]
        split_stats["answer_trimmed"] += stats["answer_trimmed"]
        split_stats["unchanged"] += stats["unchanged"]
        split_stats["max_len_before"] = max(split_stats["max_len_before"], stats["original_len"])
        split_stats["max_len_after"] = max(split_stats["max_len_after"], new_len)
        new_rows.append(new_row)

    return new_rows, split_stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/mlx", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-seq-length", default=DEFAULT_MAX_SEQ, type=int)
    parser.add_argument("--backup", action="store_true")
    args = parser.parse_args()

    data_dir = args.data_dir
    if args.backup:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir = data_dir.parent / f"{data_dir.name}.pre_tailtrim_{stamp}"
        shutil.copytree(data_dir, backup_dir)
    else:
        backup_dir = None

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    manifest: dict[str, Any] = {
        "model": args.model,
        "max_seq_length": args.max_seq_length,
        "backup_dir": str(backup_dir) if backup_dir else None,
        "splits": {},
    }

    for split in ("train", "valid"):
        path = data_dir / f"{split}.jsonl"
        rows, stats = process_split(path, tokenizer, args.max_seq_length)
        write_jsonl(path, rows)
        manifest["splits"][split] = stats

    manifest_path = data_dir / "tail_preserve_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
