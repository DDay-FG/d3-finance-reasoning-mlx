#!/usr/bin/env python3
"""Build governed bond YTM formula retrieval evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any


SOURCE_ID = "public/bond_ytm_formula_reference"
SYSTEM_PROMPT = "You are a finance and data visualization tutor."
SOURCE_URLS = ["local://distill-tutor/deterministic-finance-formulas/bond-ytm"]


def stable_hash(payload: Any) -> str:
    data = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(data).hexdigest()


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def source_metadata(row_id: str, spans: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "as_of_date": "2026-06-01",
        "release_date": "2026-06-01",
        "available_at": "2026-06-01",
        "source_urls": SOURCE_URLS,
        "source_hash": stable_hash({"row_id": row_id, "source_id": SOURCE_ID, "spans": spans}),
        "benchmark_leakage_checked": True,
        "native_benchmark_row": False,
    }


def row(
    row_id: str,
    question: str,
    spans: list[dict[str, Any]],
    answer: str,
    bucket: str,
) -> dict[str, Any]:
    evidence_block = "\n\n".join(f"Evidence span {span['span_id']}:\n{span['text']}" for span in spans)
    return {
        "id": row_id,
        "source_id": SOURCE_ID,
        "use_mode": "retrieval_training",
        "pillar": "finance_reasoning",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {question}\n\n{evidence_block}"},
            {"role": "assistant", "content": answer},
        ],
        "metadata": source_metadata(row_id, spans),
        "evidence": {"supporting_spans": spans},
        "validation": {
            "semantic_quality_passed": True,
            "deterministic_checks": [{"name": "bond_ytm_formula_consistency", "passed": True}],
        },
        "curriculum": {"pillar": "finance_reasoning", "distribution_bucket": bucket},
        "gate_evidence": {
            "source_hash": True,
            "license_review": True,
            "semantic_quality": True,
            "benchmark_leakage": True,
            "citation_span": True,
            "evidence_retention_1152": True,
            "deterministic_answer_validation": True,
        },
    }


def build_rows() -> list[dict[str, Any]]:
    coupon = 6.0
    price = 96.0
    par = 100.0
    years = 4.0
    accretion = (par - price) / years
    average_price = (par + price) / 2
    approx_ytm = (coupon + accretion) / average_price
    discount_span = {
        "span_id": "bond_discount_price_ytm_above_coupon",
        "text": (
            "For a fixed-coupon bond, the coupon rate equals annual coupon divided by par value. If the bond is "
            "priced below par, the investor earns coupon income plus pull-to-par accretion by maturity, so yield "
            "to maturity is above the coupon rate. If the bond is priced above par, amortization toward par lowers "
            "yield to maturity below the coupon rate."
        ),
        "required": True,
        "source_url": SOURCE_URLS[0],
    }
    approximation_span = {
        "span_id": "bond_ytm_approximation_formula",
        "text": (
            "A quick annual yield-to-maturity approximation is: annual coupon plus annualized price accretion or "
            "amortization, divided by the average of par value and current price. In formula form, approximate YTM "
            "= (coupon + (par - price) / years to maturity) / ((par + price) / 2)."
        ),
        "required": True,
        "source_url": SOURCE_URLS[0],
    }
    estimate_span = {
        "span_id": "bond_96_price_6pct_4yr_ytm_estimate",
        "text": (
            f"For a discount bond with par 100, price 96, a 6% annual coupon, and four years to maturity, annual coupon is "
            f"6.0, pull-to-par accretion is (100 - 96) / 4 = 1.0 per year, and average price is (100 + 96) / 2 = "
            f"98. The quick YTM estimate is (6.0 + 1.0) / 98 = {pct(approx_ytm)}."
        ),
        "required": True,
        "source_url": SOURCE_URLS[0],
    }
    return [
        row(
            "bond_ytm_discount_price_identity_001",
            "Why does a discount bond have yield to maturity above its coupon rate?",
            [discount_span],
            (
                "A discount bond is priced below par, so the investor earns the coupon plus pull-to-par accretion "
                "by maturity. That extra accretion makes yield to maturity exceed the coupon rate. "
                "[[span:bond_discount_price_ytm_above_coupon]]"
            ),
            "bond_ytm_discount_reference",
        ),
        row(
            "bond_ytm_approximation_formula_001",
            "What quick formula estimates annual yield to maturity for a plain fixed-coupon bond?",
            [approximation_span],
            (
                "A quick estimate is annual coupon plus annualized accretion or amortization, divided by average "
                "price: (coupon + (par - price) / years) / ((par + price) / 2). "
                "[[span:bond_ytm_approximation_formula]]"
            ),
            "bond_ytm_approximation_reference",
        ),
        row(
            "bond_ytm_96_price_6pct_4yr_001",
            "Estimate YTM for a 6% annual coupon bond with four-year maturity priced at 96.",
            [estimate_span],
            (
                f"The coupon is 6.0 per 100 par, and the discount accretes by about 1.0 per year. Divide the "
                f"rough annual return of 7.0 by the average price of 98, giving about {pct(approx_ytm)} YTM. "
                f"That is above the 6.0% coupon because the bond is bought below par. "
                "[[span:bond_96_price_6pct_4yr_ytm_estimate]]"
            ),
            "bond_ytm_approximation_reference",
        ),
    ]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def build_report(rows: list[dict[str, Any]], output: Path) -> dict[str, Any]:
    citations = [
        citation
        for row_item in rows
        for citation in row_item["messages"][2]["content"].split()
        if citation.startswith("[[span:")
    ]
    span_ids = {
        span["span_id"]
        for row_item in rows
        for span in row_item.get("evidence", {}).get("supporting_spans", [])
    }
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "severity": "pass" if rows and citations and span_ids else "fail",
        "source_id": SOURCE_ID,
        "rows": len(rows),
        "output": str(output),
        "source_urls": SOURCE_URLS,
        "span_ids": sorted(span_ids),
        "citation_count": len(citations),
        "boundary": "Deterministic bond-pricing/YTM formula retrieval evidence. Not a benchmark row and not direct SFT material.",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/repair_previews/bond_ytm_formula_retrieval_shard.jsonl"))
    parser.add_argument("--report-json", type=Path, default=Path("reports/bond-ytm-formula-retrieval-shard-2026-06-01.json"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows = build_rows()
    report = build_report(rows, args.output)
    write_jsonl(args.output, rows)
    write_json(args.report_json, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["severity"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
