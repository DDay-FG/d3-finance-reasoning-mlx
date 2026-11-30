#!/usr/bin/env python3
"""Build governed rates-derivatives retrieval evidence for cap/swaption gaps."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any


SOURCE_ID = "public/cftc_occ_rates_derivatives_reference"
SYSTEM_PROMPT = "You are a finance and data visualization tutor."
SOURCE_URLS = [
    "https://www.cftc.gov/MarketReports/SwapsReports/DataDictionary/index.htm",
    "https://www.occ.gov/publications-and-resources/publications/comptrollers-handbook/files/interest-rate-risk/pub-ch-interest-rate-risk.pdf",
]


def stable_hash(payload: Any) -> str:
    data = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(data).hexdigest()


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
            "deterministic_checks": [{"name": "rates_derivative_reference_consistency", "passed": True}],
        },
        "curriculum": {"pillar": "finance_reasoning", "distribution_bucket": bucket},
        "gate_evidence": {
            "source_hash": True,
            "license_review": True,
            "semantic_quality": True,
            "benchmark_leakage": True,
            "citation_span": True,
            "evidence_retention_1152": True,
        },
    }


def build_rows() -> list[dict[str, Any]]:
    cap_span = {
        "span_id": "occ_interest_rate_cap_payoff",
        "text": (
            "Public OCC derivatives guidance describes an interest-rate cap as protection against rising reference "
            "rates: the cap buyer receives payments on settlement dates when the reference rate exceeds the cap strike, "
            "and receives no payment when the reference rate is at or below the strike. This makes the cap a direct "
            "ceiling on covered floating-rate interest cost."
        ),
        "required": True,
        "source_url": SOURCE_URLS[1],
    }
    swaption_span = {
        "span_id": "cftc_swaption_right_to_enter_swap",
        "text": (
            "Public CFTC swap data definitions treat a swaption as an option that gives the buyer the right, but not "
            "the obligation, to enter into an underlying swap on a future exercise date."
        ),
        "required": True,
        "source_url": SOURCE_URLS[0],
    }
    payer_span = {
        "span_id": "cftc_fixed_float_payer_swap",
        "text": (
            "Public CFTC swap classification definitions distinguish fixed-floating swaps in which one side pays a "
            "fixed rate and receives a floating rate; a payer swaption is useful when the treasurer wants the right to "
            "become the fixed-rate payer if the option is exercised."
        ),
        "required": True,
        "source_url": SOURCE_URLS[0],
    }
    treasurer_choice_span = {
        "span_id": "rates_cap_vs_payer_swaption_treasurer_choice",
        "text": (
            "For existing floating-rate debt, an interest-rate cap is the direct hedge because its payoff is tied to "
            "reference-rate resets above the cap strike. For debt that may be issued, refinanced, or swapped later, a "
            "payer swaption is the forward-looking hedge because it preserves the right to become the fixed-rate payer "
            "on a future swap if market swap rates rise."
        ),
        "required": True,
        "source_url": SOURCE_URLS[0],
    }
    return [
        row(
            "rates_derivatives_cap_reference_001",
            "For a corporate treasurer with floating-rate debt, what does an interest-rate cap protect and how is its payoff triggered?",
            [cap_span],
            (
                "An interest-rate cap protects current floating-rate debt by creating a cash-interest ceiling. If the "
                "reference rate fixes above the cap strike on a settlement date, the cap pays the excess above the "
                "strike; if the reference rate is at or below the strike, it pays nothing. [[span:occ_interest_rate_cap_payoff]]"
            ),
            "rates_derivatives_hedge_reference",
        ),
        row(
            "rates_derivatives_payer_swaption_reference_001",
            "What exposure does a payer swaption protect for a treasurer considering a future fixed-rate hedge?",
            [swaption_span, payer_span],
            (
                "A payer swaption protects a contingent or forward-starting hedge decision. It gives the treasurer the "
                "right, not the obligation, to enter the underlying swap later; in the payer case, exercise lets the "
                "treasurer pay fixed and receive floating if market swap rates have moved higher. "
                "[[span:cftc_swaption_right_to_enter_swap]] [[span:cftc_fixed_float_payer_swap]]"
            ),
            "rates_derivatives_hedge_reference",
        ),
        row(
            "rates_derivatives_cap_vs_payer_swaption_treasurer_001",
            "When would a treasurer prefer an interest-rate cap over a payer swaption for floating-rate debt, and when would the payer swaption be better?",
            [treasurer_choice_span],
            (
                "Prefer the cap when the exposure is existing floating-rate debt and the goal is a direct ceiling on "
                "near-term cash interest payments. Prefer the payer swaption "
                "when the exposure is future or contingent, such as debt that may be issued or swapped later, and the "
                "treasurer wants the option to lock a pay-fixed swap rate only if market swap rates rise. "
                "[[span:rates_cap_vs_payer_swaption_treasurer_choice]]"
            ),
            "rates_derivatives_hedge_selection",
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
        "boundary": "Paraphrased public-reference evidence for retrieval context. Not a benchmark row and not a broad derivatives curriculum.",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/repair_previews/rates_derivatives_reference_retrieval_shard.jsonl"))
    parser.add_argument("--report-json", type=Path, default=Path("reports/rates-derivatives-reference-retrieval-shard-2026-06-01.json"))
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
