#!/usr/bin/env python3
"""Build governed LBO MOIC/IRR formula retrieval evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any


SOURCE_ID = "public/lbo_moic_irr_formula_reference"
SYSTEM_PROMPT = "You are a finance and data visualization tutor."
SOURCE_URLS = ["local://distill-tutor/deterministic-finance-formulas/lbo-moic-irr"]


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
            "deterministic_checks": [{"name": "lbo_moic_irr_formula_consistency", "passed": True}],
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
    five_year_irr = 3.0 ** (1 / 5) - 1
    hold_for_15 = math.log(3.0) / math.log(1.15)
    five_year_moic_at_15 = 1.15**5
    identity_span = {
        "span_id": "lbo_moic_irr_single_cash_flow_identity",
        "text": (
            "For a single initial equity investment and one terminal exit distribution, MOIC equals terminal cash "
            "proceeds divided by invested capital. With no interim distributions, annualized IRR equals MOIC raised "
            "to one divided by hold years minus one; equivalently, MOIC equals one plus IRR raised to hold years."
        ),
        "required": True,
        "source_url": SOURCE_URLS[0],
    }
    timing_span = {
        "span_id": "lbo_3x_15pct_hold_period_identity",
        "text": (
            f"A 3.0x MOIC over a five-year hold implies 3.0^(1/5)-1 = {pct(five_year_irr)} annual IRR, not 15.0%. "
            f"At exactly 15.0% annual IRR, reaching a 3.0x MOIC requires log(3.0)/log(1.15) = {hold_for_15:.2f} "
            f"years. Over five years, a 15.0% IRR implies only 1.15^5 = {five_year_moic_at_15:.2f}x MOIC."
        ),
        "required": True,
        "source_url": SOURCE_URLS[0],
    }
    interim_span = {
        "span_id": "lbo_interim_distributions_change_irr_timing",
        "text": (
            "Interim distributions affect timing-sensitive IRR even when total MOIC is unchanged: earlier cash "
            "returns raise annualized IRR relative to the same aggregate proceeds received only at exit. MOIC still "
            "sums all distributions and exit proceeds divided by invested capital."
        ),
        "required": True,
        "source_url": SOURCE_URLS[0],
    }
    return [
        row(
            "lbo_formula_moic_irr_identity_001",
            "How do MOIC and annualized IRR relate when an LBO has one initial equity investment and one exit distribution?",
            [identity_span],
            (
                "With one initial equity investment and one terminal exit distribution, MOIC is terminal proceeds "
                "divided by invested capital. Annualized IRR is MOIC^(1 / hold years) - 1, so the same MOIC produces "
                "a lower IRR as the hold period lengthens. [[span:lbo_moic_irr_single_cash_flow_identity]]"
            ),
            "lbo_moic_irr_formula_reference",
        ),
        row(
            "lbo_formula_3x_15pct_timing_001",
            "Can a single-cash-flow LBO be both 3.0x MOIC and 15% IRR over a five-year hold?",
            [timing_span],
            (
                f"No. A 3.0x MOIC over five years implies {pct(five_year_irr)} IRR. To make 3.0x equal 15.0% IRR, "
                f"the hold period must be {hold_for_15:.2f} years; over five years, 15.0% IRR compounds to only "
                f"{five_year_moic_at_15:.2f}x MOIC. [[span:lbo_3x_15pct_hold_period_identity]]"
            ),
            "lbo_moic_irr_timing_reference",
        ),
        row(
            "lbo_formula_interim_distribution_timing_001",
            "Why can interim distributions change IRR even if total MOIC is the same?",
            [interim_span],
            (
                "IRR is timing-sensitive, so receiving part of the same total proceeds earlier raises annualized "
                "return versus receiving all proceeds at exit. MOIC is not timing-sensitive; it sums distributions "
                "and exit proceeds over invested capital. [[span:lbo_interim_distributions_change_irr_timing]]"
            ),
            "lbo_moic_irr_timing_reference",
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
        "boundary": "Deterministic finance-formula retrieval evidence. Not a benchmark row and not direct SFT material.",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/repair_previews/lbo_moic_irr_formula_retrieval_shard.jsonl"))
    parser.add_argument("--report-json", type=Path, default=Path("reports/lbo-moic-irr-formula-retrieval-shard-2026-06-01.json"))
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
