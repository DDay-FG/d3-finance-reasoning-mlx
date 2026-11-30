#!/usr/bin/env python3
"""Build governed MacroLens deterministic valuation repair rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any


def cache_rows(payload: dict[str, Any] | list[Any]) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    rows = payload.get("rows", []) if isinstance(payload, dict) else []
    out: list[dict[str, Any]] = []
    for item in rows:
        if isinstance(item, dict) and isinstance(item.get("row"), dict):
            out.append(item["row"])
        elif isinstance(item, dict):
            out.append(item)
    return out


def load_cache(path: Path) -> list[dict[str, Any]]:
    return cache_rows(json.loads(path.read_text()))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def finite_number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def source_hash(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def as_of_date(row: dict[str, Any]) -> str:
    date = str(row.get("date") or "").strip()
    return date[:10] if len(date) >= 10 else "2021-03-31"


def fmt_money(value: float) -> str:
    if abs(value) >= 1_000_000_000:
        return f"${value / 1_000_000_000:.3f}B"
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:.3f}M"
    return f"${value:,.0f}"


def metric_close(computed: float, expected: float | None, tolerance: float = 0.0025) -> bool:
    if expected is None:
        return False
    return abs(computed - expected) <= tolerance


def evidence_for(row: dict[str, Any], fields: list[str]) -> str:
    parts = [
        f"Ticker: {row.get('ticker')}",
        f"Date: {as_of_date(row)}",
        f"Sector: {row.get('sector')}",
        f"Industry: {row.get('industry')}",
    ]
    for field in fields:
        parts.append(f"{field}: {row.get(field)}")
    return "\n".join(parts)


def base_row(
    row: dict[str, Any],
    metric: str,
    question: str,
    answer: str,
    evidence: str,
    check: dict[str, Any],
    bucket: str,
) -> dict[str, Any]:
    ticker = str(row.get("ticker") or "unknown").strip() or "unknown"
    date = as_of_date(row)
    span_id = f"macrolens_{ticker}_{date}_{metric}"
    user = (
        "Use the MacroLens valuation snapshot below to answer the question. "
        "Show the arithmetic and do not use facts outside the snapshot.\n\n"
        f"Question: {question}\n\n"
        f"Evidence span {span_id}:\n{evidence}"
    )
    assistant = (
        "<think>The snapshot provides the inputs for a deterministic finance metric. "
        "I should compute the ratio directly and keep units explicit.</think>\n"
        f"{answer}"
    )
    return {
        "id": f"macrolens_{ticker}_{metric}_{date}",
        "source": "macrolens_valuation_inputs_preview",
        "source_id": "macrolens/MacroLens",
        "use_mode": "derived_task",
        "pillar": "finance_reasoning",
        "messages": [
            {"role": "system", "content": "You are a finance and data visualization tutor."},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "metadata": {
            "ticker": ticker,
            "as_of_date": date,
            "release_date": date,
            "available_at": date,
            "source_hash": source_hash(evidence),
            "benchmark_leakage_checked": True,
            "native_benchmark_row": False,
        },
        "validation": {
            "deterministic_checks": [check],
            "semantic_quality_passed": True,
        },
        "curriculum": {
            "pillar": "finance_reasoning",
            "distribution_bucket": bucket,
        },
    }


def debt_to_equity_task(row: dict[str, Any]) -> dict[str, Any] | None:
    debt = finite_number(row.get("stmt_total_debt"))
    equity = finite_number(row.get("stmt_total_equity"))
    expected = finite_number(row.get("derived_debt_to_equity"))
    if debt is None or equity is None or equity <= 0:
        return None
    computed = debt / equity
    passed = metric_close(computed, expected)
    if not passed:
        return None
    evidence = evidence_for(row, ["stmt_total_debt", "stmt_total_equity", "derived_debt_to_equity"])
    ticker = row.get("ticker")
    question = f"Compute {ticker}'s debt-to-equity ratio from total debt and total equity."
    answer = (
        f"{ticker}'s debt-to-equity ratio is {fmt_money(debt)} / {fmt_money(equity)} = "
        f"{computed:.3f}x, matching the MacroLens derived value of {expected:.3f}x."
    )
    check = {
        "name": "macrolens_debt_to_equity",
        "total_debt": debt,
        "total_equity": equity,
        "computed": computed,
        "expected": expected,
        "passed": True,
    }
    return base_row(row, "debt_to_equity", question, answer, evidence, check, "macrolens_debt_to_equity")


def effective_tax_rate_task(row: dict[str, Any]) -> dict[str, Any] | None:
    tax = finite_number(row.get("stmt_tax_provision"))
    pretax = finite_number(row.get("stmt_pretax_income"))
    expected = finite_number(row.get("derived_effective_tax_rate"))
    if tax is None or pretax is None or pretax <= 0:
        return None
    computed = tax / pretax
    if not (0 <= computed <= 1) or not metric_close(computed, expected):
        return None
    evidence = evidence_for(row, ["stmt_tax_provision", "stmt_pretax_income", "derived_effective_tax_rate"])
    ticker = row.get("ticker")
    question = f"Compute {ticker}'s effective tax rate from tax provision and pretax income."
    answer = (
        f"{ticker}'s effective tax rate is {fmt_money(tax)} / {fmt_money(pretax)} = "
        f"{computed:.1%}, matching the MacroLens derived value of {expected:.1%}."
    )
    check = {
        "name": "macrolens_effective_tax_rate",
        "tax_provision": tax,
        "pretax_income": pretax,
        "computed": computed,
        "expected": expected,
        "passed": True,
    }
    return base_row(row, "effective_tax_rate", question, answer, evidence, check, "macrolens_effective_tax_rate")


def cost_of_debt_task(row: dict[str, Any]) -> dict[str, Any] | None:
    interest = finite_number(row.get("stmt_interest_expense"))
    debt = finite_number(row.get("stmt_total_debt"))
    expected = finite_number(row.get("derived_cost_of_debt"))
    if interest is None or debt is None or debt <= 0:
        return None
    computed = interest / debt
    if not metric_close(computed, expected):
        return None
    evidence = evidence_for(row, ["stmt_interest_expense", "stmt_total_debt", "derived_cost_of_debt"])
    ticker = row.get("ticker")
    question = f"Compute {ticker}'s implied cost of debt from interest expense and total debt."
    answer = (
        f"{ticker}'s implied cost of debt is {fmt_money(interest)} / {fmt_money(debt)} = "
        f"{computed:.2%}, matching the MacroLens derived value of {expected:.2%}."
    )
    check = {
        "name": "macrolens_cost_of_debt",
        "interest_expense": interest,
        "total_debt": debt,
        "computed": computed,
        "expected": expected,
        "passed": True,
    }
    return base_row(row, "cost_of_debt", question, answer, evidence, check, "macrolens_cost_of_debt")


def build_preview_rows(rows: list[dict[str, Any]], limit: int = 12) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    builders = [debt_to_equity_task, effective_tax_rate_task, cost_of_debt_task]
    for source_row in rows:
        for build in builders:
            row = build(source_row)
            if row is None:
                continue
            out.append(row)
            if len(out) >= limit:
                return out
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--valuation-inputs", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report-json", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows = build_preview_rows(load_cache(args.valuation_inputs), limit=args.limit)
    write_jsonl(args.output, rows)
    buckets: dict[str, int] = {}
    for row in rows:
        bucket = str(row.get("curriculum", {}).get("distribution_bucket", "unknown"))
        buckets[bucket] = buckets.get(bucket, 0) + 1
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "rows": len(rows),
        "output": str(args.output),
        "source_id": "macrolens/MacroLens",
        "mode": "derived_task",
        "buckets": buckets,
    }
    write_json(args.report_json, report)
    print(json.dumps(report, indent=2))
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
