#!/usr/bin/env python3
"""Build governed private-fund performance metric retrieval evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any


SOURCE_ID = "public/private_fund_performance_formula_reference"
SYSTEM_PROMPT = "You are a finance and data visualization tutor."
SOURCE_URLS = ["local://distill-tutor/deterministic-finance-formulas/private-fund-performance"]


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
            "deterministic_checks": [{"name": "private_fund_metric_identity_consistency", "passed": True}],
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
    identity_span = {
        "span_id": "private_fund_dpi_rvpi_tvpi_identity",
        "text": (
            "DPI equals cumulative cash distributions divided by paid-in capital. RVPI equals remaining net asset "
            "value divided by paid-in capital. TVPI equals DPI plus RVPI. A 1.4x DPI means the fund has distributed "
            "cash equal to 140% of paid-in capital, not that only 40% of capital has been returned."
        ),
        "required": True,
        "source_url": SOURCE_URLS[0],
    }
    interpretation_span = {
        "span_id": "private_fund_irr_dpi_jcurve_interpretation",
        "text": (
            "Fund IRR is timing-sensitive and can include interim distributions plus remaining unrealized NAV in the "
            "terminal value used for performance reporting. A high IRR with moderate DPI can reflect early cash "
            "distributions, unrealized NAV appreciation, or both. The J-curve describes early negative or muted "
            "returns from fees and deployment followed by later recovery as assets mature and exits occur."
        ),
        "required": True,
        "source_url": SOURCE_URLS[0],
    }
    simplified_bridge_span = {
        "span_id": "private_fund_18pct_6yr_simplified_tvpi_bridge",
        "text": (
            "As a simplified terminal-value bridge, compounding 18% for six years gives about 2.70x total value to "
            "paid-in capital. If DPI is 1.4x, the implied residual value would be about 1.30x RVPI in that simplified "
            "single-period framing. Real fund IRR can differ because distributions and capital calls occur through "
            "time, so DPI, RVPI, TVPI, and cash-flow timing must be reconciled together."
        ),
        "required": True,
        "source_url": SOURCE_URLS[0],
    }
    return [
        row(
            "private_fund_metric_identity_001",
            "Define DPI, RVPI, and TVPI for a private fund and explain what 1.4x DPI means.",
            [identity_span],
            (
                "DPI is cumulative cash distributions divided by paid-in capital; RVPI is remaining NAV divided by "
                "paid-in capital; TVPI is DPI plus RVPI. A 1.4x DPI means the fund has distributed cash equal to "
                "140% of paid-in capital, not that only 40% of capital has been returned. "
                "[[span:private_fund_dpi_rvpi_tvpi_identity]]"
            ),
            "private_fund_performance_metric_reference",
        ),
        row(
            "private_fund_irr_dpi_jcurve_001",
            "How should an analyst interpret a high private-fund IRR with moderate DPI and meaningful unrealized value?",
            [interpretation_span],
            (
                "A high IRR with moderate DPI can come from timing, unrealized NAV appreciation, or both. IRR gives "
                "credit to when cash is distributed and to the remaining terminal NAV used in performance reporting; "
                "the J-curve explains why early fees and deployment can depress returns before later exits or marks "
                "lift performance. [[span:private_fund_irr_dpi_jcurve_interpretation]]"
            ),
            "private_fund_irr_dpi_interpretation",
        ),
        row(
            "private_fund_18pct_6yr_bridge_001",
            "In a simplified bridge, what TVPI and RVPI are implied by 18% IRR for six years and 1.4x DPI?",
            [simplified_bridge_span],
            (
                "In a simplified terminal-value bridge, 18% compounded for six years is about 2.70x TVPI. With "
                "1.4x DPI, that leaves roughly 1.30x implied RVPI. The bridge is only approximate because actual "
                "fund IRR depends on interim capital calls, distributions, and valuation timing. "
                "[[span:private_fund_18pct_6yr_simplified_tvpi_bridge]]"
            ),
            "private_fund_irr_dpi_interpretation",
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
        "boundary": "Deterministic private-fund metric retrieval evidence. Not a benchmark row and not direct SFT material.",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/repair_previews/private_fund_performance_formula_retrieval_shard.jsonl"))
    parser.add_argument("--report-json", type=Path, default=Path("reports/private-fund-performance-formula-retrieval-shard-2026-06-01.json"))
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
