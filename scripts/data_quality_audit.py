#!/usr/bin/env python3
"""Severe JSONL data-quality checks for distill-tutor training/eval data."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def stable_hash(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(data).hexdigest()


def load_rows(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    with path.open() as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{path}:{lineno}: invalid json: {exc}")
                continue
            if not isinstance(row, dict):
                errors.append(f"{path}:{lineno}: row is not an object")
                continue
            rows.append(row)
    return rows, errors


def user_prompt(row: dict[str, Any]) -> str:
    if "prompt" in row and "messages" not in row:
        return str(row.get("prompt", "")).strip()
    messages = row.get("messages")
    if not isinstance(messages, list):
        return ""
    users = [m.get("content", "") for m in messages if isinstance(m, dict) and m.get("role") == "user"]
    return "\n".join(str(x) for x in users).strip()


def assistant_content(row: dict[str, Any]) -> str:
    if "prompt" in row and "messages" not in row:
        return ""
    messages = row.get("messages")
    if not isinstance(messages, list):
        return ""
    assistants = [m.get("content", "") for m in messages if isinstance(m, dict) and m.get("role") == "assistant"]
    return str(assistants[-1]).strip() if assistants else ""


def post_think_answer(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def is_placeholder_answer(text: str) -> bool:
    answer = post_think_answer(text).strip().lower()
    return answer in {"see above", "as above", "same as above", "n/a", "todo", "tbd"}


def has_unbalanced_code_fence(text: str) -> bool:
    return text.count("```") % 2 == 1


def is_malformed_chat(row: dict[str, Any]) -> bool:
    if "prompt" in row and "messages" not in row:
        return not str(row.get("id", "")).strip() or not str(row.get("prompt", "")).strip()
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return True
    if messages[-1].get("role") != "assistant" or not assistant_content(row):
        return True
    if not any(isinstance(m, dict) and m.get("role") == "user" and str(m.get("content", "")).strip() for m in messages):
        return True
    return False


def audit_split(path: Path, trim_backup_path: Path | None = None) -> dict[str, Any]:
    rows, errors = load_rows(path)
    full_hashes = [stable_hash(r) for r in rows]
    prompt_hashes = [stable_hash(user_prompt(r)) for r in rows]
    assistant_texts = [assistant_content(r) for r in rows]
    malformed = sum(is_malformed_chat(r) for r in rows)
    with_think = sum("<think>" in a and "</think>" in a for a in assistant_texts)
    missing_think_close = sum("<think>" in a and "</think>" not in a for a in assistant_texts)
    prompt_only = sum("prompt" in r and "messages" not in r for r in rows)
    empty_assistant = sum(not a for r, a in zip(rows, assistant_texts) if not ("prompt" in r and "messages" not in r))
    placeholder_answers = sum(is_placeholder_answer(a) for a in assistant_texts if a)
    unbalanced_code_fences = sum(has_unbalanced_code_fence(a) for a in assistant_texts if a)
    short_post_think_answers = sum(
        0 < len(post_think_answer(a).split()) < 3
        for a in assistant_texts
        if a and "</think>" in a
    )
    tail_trim_answer_changed = 0
    if trim_backup_path and trim_backup_path.exists():
        before_rows, _ = load_rows(trim_backup_path)
        before_by_prompt = {stable_hash(user_prompt(r)): post_think_answer(assistant_content(r)) for r in before_rows}
        for row, after_text in zip(rows, assistant_texts):
            key = stable_hash(user_prompt(row))
            before_answer = before_by_prompt.get(key)
            if before_answer is not None and before_answer != post_think_answer(after_text):
                tail_trim_answer_changed += 1
    duplicate_ids = 0
    ids = [str(r.get("id", "")).strip() for r in rows if "id" in r]
    if ids:
        duplicate_ids = len(ids) - len(set(ids))
    duplicate_full = len(full_hashes) - len(set(full_hashes))
    duplicate_prompts = len(prompt_hashes) - len(set(prompt_hashes))

    return {
        "path": str(path),
        "rows": len(rows),
        "json_errors": len(errors),
        "json_error_samples": errors[:5],
        "malformed_rows": malformed,
        "empty_assistant": empty_assistant,
        "prompt_only_rows": prompt_only,
        "duplicate_ids": duplicate_ids,
        "placeholder_answers": placeholder_answers,
        "short_post_think_answers": short_post_think_answers,
        "unbalanced_code_fences": unbalanced_code_fences,
        "tail_trim_answer_changed": tail_trim_answer_changed,
        "with_think": with_think,
        "missing_think_close": missing_think_close,
        "duplicate_full_rows": duplicate_full,
        "duplicate_prompts": duplicate_prompts,
        "_full_hashes": full_hashes,
        "_prompt_hashes": prompt_hashes,
    }


def audit_paths(paths: dict[str, Path], trim_backup_paths: dict[str, Path] | None = None) -> dict[str, Any]:
    trim_backup_paths = trim_backup_paths or {}
    splits = {name: audit_split(path, trim_backup_paths.get(name)) for name, path in paths.items()}
    overlaps: dict[str, Any] = {}

    names = list(splits)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            l_full = set(splits[left]["_full_hashes"])
            r_full = set(splits[right]["_full_hashes"])
            l_prompt = set(splits[left]["_prompt_hashes"])
            r_prompt = set(splits[right]["_prompt_hashes"])
            overlaps[f"{left}__{right}"] = {
                "full_overlap": len(l_full & r_full),
                "prompt_overlap": len(l_prompt & r_prompt),
            }

    public_splits = {}
    fail = False
    warn = False
    for name, stats in splits.items():
        public = {k: v for k, v in stats.items() if not k.startswith("_")}
        public_splits[name] = public
        if (
            public["json_errors"]
            or public["malformed_rows"]
            or public["empty_assistant"]
            or public["missing_think_close"]
            or public["duplicate_ids"]
            or public["placeholder_answers"]
            or public["unbalanced_code_fences"]
            or public["tail_trim_answer_changed"]
        ):
            fail = True
        if public["duplicate_full_rows"] or public["duplicate_prompts"]:
            fail = True
    for pair in overlaps.values():
        if pair["full_overlap"] or pair["prompt_overlap"]:
            fail = True

    return {
        "severity": "fail" if fail else ("warn" if warn else "pass"),
        "splits": public_splits,
        "overlaps": overlaps,
    }


def default_paths(root: Path) -> dict[str, Path]:
    return {
        "train": root / "data/mlx_trainonly/train.jsonl",
        "valid_as_test": root / "data/mlx_valid_as_test/test.jsonl",
        "hard_prompts": root / "eval/hard_prompts.jsonl",
        "heldout_test": root / "datasets/fg-finance-dataviz-distill/v1.0.0/data/test.jsonl",
    }


def root_relative(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else root / path


def build_paths(
    root: Path,
    train_path: Path | None = None,
    valid_as_test_path: Path | None = None,
    hard_prompts_path: Path | None = None,
    heldout_test_path: Path | None = None,
) -> dict[str, Path]:
    defaults = default_paths(root)
    overrides = {
        "train": train_path,
        "valid_as_test": valid_as_test_path,
        "hard_prompts": hard_prompts_path,
        "heldout_test": heldout_test_path,
    }
    paths: dict[str, Path] = {}
    for name, default in defaults.items():
        override = overrides[name]
        path = root_relative(root, override) if override else default
        if override or path.exists():
            paths[name] = path
    return paths


def build_backup_paths(
    root: Path,
    train_backup_path: Path | None = None,
    valid_as_test_backup_path: Path | None = None,
) -> dict[str, Path]:
    defaults = {
        "train": root / "data/mlx.pre_tailtrim_20260601_023303/train.jsonl",
        "valid_as_test": root / "data/mlx.pre_tailtrim_20260601_023303/valid.jsonl",
    }
    overrides = {
        "train": train_backup_path,
        "valid_as_test": valid_as_test_backup_path,
    }
    paths: dict[str, Path] = {}
    for name, default in defaults.items():
        override = overrides[name]
        path = root_relative(root, override) if override else default
        if override or path.exists():
            paths[name] = path
    return paths


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--train-path", type=Path)
    parser.add_argument("--valid-as-test-path", type=Path)
    parser.add_argument("--hard-prompts-path", type=Path)
    parser.add_argument("--heldout-test-path", type=Path)
    parser.add_argument("--train-backup-path", type=Path)
    parser.add_argument("--valid-as-test-backup-path", type=Path)
    args = parser.parse_args()

    paths = build_paths(
        args.root,
        train_path=args.train_path,
        valid_as_test_path=args.valid_as_test_path,
        hard_prompts_path=args.hard_prompts_path,
        heldout_test_path=args.heldout_test_path,
    )
    backup_paths = build_backup_paths(
        args.root,
        train_backup_path=args.train_backup_path,
        valid_as_test_backup_path=args.valid_as_test_backup_path,
    )
    report = audit_paths(paths, trim_backup_paths=backup_paths)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print(text)
    return 1 if report["severity"] == "fail" else 0


if __name__ == "__main__":
    raise SystemExit(main())
