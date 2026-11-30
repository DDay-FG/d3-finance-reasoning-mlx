#!/usr/bin/env python3
"""Audit training prompts for leakage against held-out eval prompt sets."""

from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path
import re
import time
from typing import Any

try:
    from scripts import data_quality_audit
except ModuleNotFoundError:  # pragma: no cover - direct script execution fallback
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts import data_quality_audit


WORD_RE = re.compile(r"[a-z0-9]+")


def normalize_prompt(text: str) -> str:
    return " ".join(WORD_RE.findall(text.lower()))


def prompt_tokens(text: str) -> set[str]:
    return set(WORD_RE.findall(text.lower()))


def token_overlap_score(left: str, right: str) -> float:
    left_tokens = prompt_tokens(left)
    right_tokens = prompt_tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    intersection = left_tokens & right_tokens
    jaccard = len(intersection) / len(left_tokens | right_tokens)
    containment = len(intersection) / min(len(left_tokens), len(right_tokens))
    return round(max(jaccard, containment), 6)


def load_prompt_rows(path: Path, split: str) -> list[dict[str, Any]]:
    rows, errors = data_quality_audit.load_rows(path)
    output: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        prompt = data_quality_audit.user_prompt(row)
        output.append(
            {
                "id": str(row.get("id") or row.get("row_id") or f"{split}-{index}"),
                "path": str(path),
                "split": split,
                "prompt": prompt,
                "normalized_prompt": normalize_prompt(prompt),
                "token_count": len(prompt_tokens(prompt)),
            }
        )
    for index, error in enumerate(errors, start=1):
        output.append(
            {
                "id": f"{split}-json-error-{index}",
                "path": str(path),
                "split": split,
                "prompt": "",
                "normalized_prompt": "",
                "token_count": 0,
                "error": error,
            }
        )
    return output


def exact_match(train: dict[str, Any], eval_row: dict[str, Any]) -> bool:
    return bool(train["normalized_prompt"]) and train["normalized_prompt"] == eval_row["normalized_prompt"]


def comparison_record(
    train: dict[str, Any],
    eval_row: dict[str, Any],
    *,
    score: float,
) -> dict[str, Any]:
    return {
        "train_id": train["id"],
        "train_path": train["path"],
        "eval_id": eval_row["id"],
        "eval_path": eval_row["path"],
        "eval_split": eval_row["split"],
        "score": score,
        "train_prompt_preview": str(train["prompt"])[:220],
        "eval_prompt_preview": str(eval_row["prompt"])[:220],
    }


def build_report(
    *,
    train_path: Path,
    eval_paths: list[Path],
    near_threshold: float = 0.86,
    min_tokens: int = 8,
    sample_limit: int = 25,
) -> dict[str, Any]:
    train_rows = load_prompt_rows(train_path, "train")
    eval_rows: list[dict[str, Any]] = []
    for path in eval_paths:
        eval_rows.extend(load_prompt_rows(path, path.stem))

    exact_overlaps: list[dict[str, Any]] = []
    near_overlaps: list[dict[str, Any]] = []
    nearest_scores: list[dict[str, Any]] = []
    for train in train_rows:
        best: dict[str, Any] | None = None
        for eval_row in eval_rows:
            if exact_match(train, eval_row):
                exact_overlaps.append(comparison_record(train, eval_row, score=1.0))
                continue
            if min(int(train["token_count"]), int(eval_row["token_count"])) < min_tokens:
                continue
            score = token_overlap_score(str(train["prompt"]), str(eval_row["prompt"]))
            if best is None or score > float(best["score"]):
                best = comparison_record(train, eval_row, score=score)
            if score >= near_threshold:
                near_overlaps.append(comparison_record(train, eval_row, score=score))
        if best is not None:
            nearest_scores.append(best)

    exact_overlaps = exact_overlaps[:sample_limit]
    near_overlaps = sorted(near_overlaps, key=lambda item: (-float(item["score"]), item["train_id"]))[:sample_limit]
    nearest_scores = sorted(nearest_scores, key=lambda item: (-float(item["score"]), item["train_id"]))[:sample_limit]

    severity = "fail" if exact_overlaps else ("warn" if near_overlaps else "pass")
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "severity": severity,
        "train_path": str(train_path),
        "eval_paths": [str(path) for path in eval_paths],
        "near_threshold": near_threshold,
        "min_tokens": min_tokens,
        "metrics": {
            "train_rows": len(train_rows),
            "eval_rows": len(eval_rows),
            "exact_overlaps": len(exact_overlaps),
            "near_overlaps": len(near_overlaps),
        },
        "exact_overlaps": exact_overlaps,
        "near_overlaps": near_overlaps,
        "nearest_scores": nearest_scores,
        "next_steps": [
            "quarantine any exact eval-prompt overlaps before training",
            "review near-overlap rows before using them as training material",
            "rerun after adding new hard-prompt or workstation eval files",
        ],
        "boundary": "Decision-only leakage audit. It does not mutate data, run MLX, generate outputs, or spend API budget.",
    }


def write_json(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


def write_html(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    exact_rows = "".join(
        "<tr>"
        f"<td>{escape(item['train_id'])}</td>"
        f"<td>{escape(item['eval_id'])}</td>"
        f"<td>{escape(item['eval_split'])}</td>"
        f"<td>{escape(str(item['score']))}</td>"
        f"<td>{escape(item['train_prompt_preview'])}</td>"
        "</tr>"
        for item in report["exact_overlaps"]
    ) or '<tr><td colspan="5">None</td></tr>'
    near_rows = "".join(
        "<tr>"
        f"<td>{escape(item['train_id'])}</td>"
        f"<td>{escape(item['eval_id'])}</td>"
        f"<td>{escape(item['eval_split'])}</td>"
        f"<td>{escape(str(item['score']))}</td>"
        f"<td>{escape(item['train_prompt_preview'])}</td>"
        "</tr>"
        for item in report["near_overlaps"]
    ) or '<tr><td colspan="5">None</td></tr>'
    nearest_rows = "".join(
        "<tr>"
        f"<td>{escape(item['train_id'])}</td>"
        f"<td>{escape(item['eval_id'])}</td>"
        f"<td>{escape(item['eval_split'])}</td>"
        f"<td>{escape(str(item['score']))}</td>"
        "</tr>"
        for item in report["nearest_scores"][:12]
    ) or '<tr><td colspan="4">None</td></tr>'
    next_steps = "".join(f"<li>{escape(step)}</li>" for step in report["next_steps"])
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Eval Prompt Leakage Audit</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1120px)/2))}}main{{max-width:1120px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,50px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
section{{margin:16px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}code{{background:#eef2f7;border:1px solid #dbe3ed;border-radius:5px;padding:1px 4px;font:12px/1.45 ui-monospace,Menlo,Consolas,monospace;overflow-wrap:anywhere}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(str(report['generated_at']))}</div><h1>Eval Prompt Leakage Audit</h1><p>{escape(report['boundary'])}</p></header>
<main>
<div class="metrics">
<div class="metric"><b>Severity</b><br>{escape(report['severity'])}</div>
<div class="metric"><b>Train Rows</b><br>{escape(str(report['metrics']['train_rows']))}</div>
<div class="metric"><b>Eval Rows</b><br>{escape(str(report['metrics']['eval_rows']))}</div>
<div class="metric"><b>Near Threshold</b><br>{escape(str(report['near_threshold']))}</div>
</div>
<section><h2>Exact Overlaps</h2><table><thead><tr><th>Train</th><th>Eval</th><th>Eval Split</th><th>Score</th><th>Train Prompt</th></tr></thead><tbody>{exact_rows}</tbody></table></section>
<section><h2>Near Overlaps</h2><table><thead><tr><th>Train</th><th>Eval</th><th>Eval Split</th><th>Score</th><th>Train Prompt</th></tr></thead><tbody>{near_rows}</tbody></table></section>
<section><h2>Nearest Samples</h2><table><thead><tr><th>Train</th><th>Eval</th><th>Eval Split</th><th>Score</th></tr></thead><tbody>{nearest_rows}</tbody></table></section>
<section><h2>Next Steps</h2><ol>{next_steps}</ol></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-path", type=Path, required=True)
    parser.add_argument("--eval-path", type=Path, action="append", required=True)
    parser.add_argument("--near-threshold", type=float, default=0.86)
    parser.add_argument("--min-tokens", type=int, default=8)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-html", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_report(
        train_path=args.train_path,
        eval_paths=args.eval_path,
        near_threshold=args.near_threshold,
        min_tokens=args.min_tokens,
    )
    write_json(args.output_json, report)
    if args.output_html:
        write_html(args.output_html, report)
    print(
        json.dumps(
            {
                "severity": report["severity"],
                "exact_overlaps": report["metrics"]["exact_overlaps"],
                "near_overlaps": report["metrics"]["near_overlaps"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 1 if report["severity"] == "fail" else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
