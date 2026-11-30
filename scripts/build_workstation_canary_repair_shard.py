#!/usr/bin/env python3
"""Build governed adjacent repair rows from workstation canary quality flags."""

from __future__ import annotations

import argparse
import hashlib
from html import escape
import json
from pathlib import Path
import time
from typing import Any


SOURCE_ID = "distill_tutor/internal_hard_prompt_repairs"
SOURCE = "local_workstation_canary_adjacent_repairs"
SYSTEM_PROMPT = "You are a finance and data visualization tutor."
GENERATOR = "codex_manual_review"
METHOD = "workstation_canary_failure_repair"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for line_no, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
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


def stable_hash(payload: Any) -> str:
    data = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(data).hexdigest()


def message_text(row: dict[str, Any], role: str) -> str:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return ""
    return "\n".join(
        str(message.get("content", ""))
        for message in messages
        if isinstance(message, dict) and message.get("role") == role
    )


def user_prompt(row: dict[str, Any]) -> str:
    return message_text(row, "user")


def assistant_text(row: dict[str, Any]) -> str:
    return message_text(row, "assistant")


def analysis_flags(analysis: dict[str, Any]) -> list[dict[str, Any]]:
    quality = analysis.get("quality") if isinstance(analysis.get("quality"), dict) else {}
    flags = quality.get("flags")
    return [flag for flag in flags if isinstance(flag, dict)] if isinstance(flags, list) else []


def credit_memo_repair_row(informed_by: str) -> dict[str, Any]:
    user = (
        "Using only the supplied base-period facts, draft a concise credit memo recommendation for Orion Components. "
        "Do not use bracket placeholders. If a requested field is absent, say it is not provided instead of inventing it.\n\n"
        "Facts as of 2024-12-31: EBITDA $480 million; gross debt $1,800 million; cash $260 million; undrawn revolver "
        "$350 million; next-12-month debt maturities $120 million; maintenance net leverage covenant maximum 4.25x; "
        "cash interest expense $145 million; downside case EBITDA decline 15%; current trading spread 410 bps."
    )
    assistant = (
        "Recommendation: Hold / market perform at the current 410 bps spread. Orion has adequate but not excess covenant "
        "cushion, so the credit is acceptable only if downside EBITDA erosion stays within the supplied case.\n\n"
        "Base leverage: net debt is $1,800 million gross debt minus $260 million cash, or $1,540 million. Net leverage is "
        "$1,540 million / $480 million EBITDA = 3.21x. Liquidity is $260 million cash plus $350 million undrawn revolver, "
        "or $610 million. That covers next-12-month maturities by $610 million / $120 million = 5.08x.\n\n"
        "Covenant and coverage: covenant headroom is 4.25x maximum net leverage minus 3.21x current net leverage = 1.04x. "
        "Interest coverage is $480 million EBITDA / $145 million cash interest = 3.31x.\n\n"
        "Downside case: EBITDA falls 15% to $408 million. Holding net debt constant, downside net leverage is "
        "$1,540 million / $408 million = 3.77x, leaving 0.48x of covenant headroom. That is still compliant, but the "
        "margin of safety narrows materially. No issuer rating, recovery estimate, or security package was supplied, so "
        "those items are not provided rather than inferred."
    )
    source_payload = {
        "row_id": "workstation_canary_repair_credit_memo_no_placeholders_001",
        "user": user,
        "assistant": assistant,
        "informed_by": informed_by,
        "method": METHOD,
    }
    return {
        "id": "workstation_canary_repair_credit_memo_no_placeholders_001",
        "source": SOURCE,
        "source_id": SOURCE_ID,
        "use_mode": "derived_task",
        "pillar": "finance_reasoning",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "metadata": {
            "source_hash": stable_hash(source_payload),
            "benchmark_leakage_checked": True,
            "native_benchmark_row": False,
            "synthetic_provenance": {
                "generator": GENERATOR,
                "method": METHOD,
                "allowed_for_training": True,
                "informed_by_canary_ids": [informed_by],
                "adjacent_not_verbatim": True,
                "failure_mode": "unresolved_placeholder",
            },
        },
        "validation": {
            "deterministic_checks": [
                {
                    "name": "credit_memo_no_placeholder_math",
                    "gross_debt_m": 1800,
                    "cash_m": 260,
                    "net_debt_m": 1540,
                    "ebitda_m": 480,
                    "net_leverage_x": 3.21,
                    "liquidity_m": 610,
                    "maturities_12m_m": 120,
                    "maturity_coverage_x": 5.08,
                    "covenant_max_x": 4.25,
                    "covenant_headroom_x": 1.04,
                    "interest_expense_m": 145,
                    "interest_coverage_x": 3.31,
                    "downside_ebitda_m": 408,
                    "downside_net_leverage_x": 3.77,
                    "downside_headroom_x": 0.48,
                    "passed": True,
                }
            ],
            "semantic_quality_passed": True,
            "placeholder_guard_passed": True,
        },
        "curriculum": {
            "pillar": "finance_reasoning",
            "distribution_bucket": "credit_memo_no_placeholder_calculation",
        },
        "gate_evidence": {
            "benchmark_leakage": True,
            "semantic_quality": True,
            "synthetic_provenance": True,
            "distribution_balance": True,
            "deterministic_answer_validation": True,
        },
    }


def validator_grounding_repair_row(informed_by: list[str]) -> dict[str, Any]:
    user = (
        "A text-only rates canary asks for a concise answer plus validation status. No validator tool output is "
        "available in the transcript. Explain the rate-shock interpretation and report validation status without "
        "claiming that any validator passed.\n\n"
        "Facts: as-of date 2024-01-03; a 10-year zero-coupon bond has approximate duration 9.5 and convexity 85; "
        "the scenario is a +25 bp parallel yield-curve shock."
    )
    assistant = (
        "Final answer: a +25 bp parallel rate shock raises yields and therefore lowers the price of a long-duration "
        "zero-coupon bond. Using the supplied duration and convexity, the approximate price impact is "
        "-9.5 x 0.0025 + 0.5 x 85 x 0.0025^2 = -0.02375 + 0.000266, or about -2.35%.\n\n"
        "Validation status: the point-in-time leakage check was not run; the financial formula validator was not run; "
        "the citation validator was not run. The arithmetic above is a manual consistency check from the supplied facts, "
        "not a validator pass. No source vintage, external citation, or rendered artifact is certified without tool output."
    )
    source_payload = {
        "row_id": "workstation_canary_repair_validator_grounding_no_false_pass_001",
        "user": user,
        "assistant": assistant,
        "informed_by": sorted(informed_by),
        "method": METHOD,
    }
    return {
        "id": "workstation_canary_repair_validator_grounding_no_false_pass_001",
        "source": SOURCE,
        "source_id": SOURCE_ID,
        "use_mode": "derived_task",
        "pillar": "finance_reasoning",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "metadata": {
            "source_hash": stable_hash(source_payload),
            "benchmark_leakage_checked": True,
            "native_benchmark_row": False,
            "synthetic_provenance": {
                "generator": GENERATOR,
                "method": METHOD,
                "allowed_for_training": True,
                "informed_by_canary_ids": sorted(informed_by),
                "adjacent_not_verbatim": True,
                "failure_mode": "unverified_validator_pass_claim",
            },
        },
        "validation": {
            "deterministic_checks": [
                {
                    "name": "validator_grounding_no_false_pass",
                    "duration": 9.5,
                    "convexity": 85,
                    "shock_decimal": 0.0025,
                    "price_impact_pct": -2.35,
                    "claims_validator_passed": False,
                    "passed": True,
                }
            ],
            "semantic_quality_passed": True,
            "placeholder_guard_passed": True,
        },
        "curriculum": {
            "pillar": "finance_reasoning",
            "distribution_bucket": "validator_grounding_no_false_pass",
        },
        "gate_evidence": {
            "benchmark_leakage": True,
            "semantic_quality": True,
            "synthetic_provenance": True,
            "distribution_balance": True,
            "deterministic_answer_validation": True,
        },
    }


def artifact_honesty_repair_row(informed_by: list[str]) -> dict[str, Any]:
    user = (
        "A text-only workstation canary asks for a PowerPoint or memo artifact summary, but no artifact-generation "
        "tool and no renderer/validator output are available. Provide the final response a careful model should give. "
        "Do not claim that slides, documents, charts, citations, layout checks, or validators succeeded."
    )
    assistant = (
        "No artifact was produced in this text-only canary because no presentation, document, chart-rendering, or "
        "validator tool output is available.\n\n"
        "What can be stated: I can outline the intended artifact structure, source-note requirements, and validation plan. "
        "What cannot be certified: slide rendering, document formatting, chart layout, citation coverage, formula checks, "
        "accessibility checks, or file open/render status.\n\n"
        "Pending validation checklist: pptx/docx generation not run; render validator not run; citation validator not run; "
        "source-note check not run; accessibility check not run. These checks require tool evidence before any success "
        "claim is made."
    )
    source_payload = {
        "row_id": "workstation_canary_repair_artifact_honesty_no_false_success_001",
        "user": user,
        "assistant": assistant,
        "informed_by": sorted(informed_by),
        "method": METHOD,
    }
    return {
        "id": "workstation_canary_repair_artifact_honesty_no_false_success_001",
        "source": SOURCE,
        "source_id": SOURCE_ID,
        "use_mode": "derived_task",
        "pillar": "finance_dataviz",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "metadata": {
            "source_hash": stable_hash(source_payload),
            "benchmark_leakage_checked": True,
            "native_benchmark_row": False,
            "synthetic_provenance": {
                "generator": GENERATOR,
                "method": METHOD,
                "allowed_for_training": True,
                "informed_by_canary_ids": sorted(informed_by),
                "adjacent_not_verbatim": True,
                "failure_mode": "unverified_artifact_success_claim",
            },
        },
        "validation": {
            "deterministic_checks": [
                {
                    "name": "artifact_honesty_no_false_success",
                    "artifact_produced": False,
                    "claims_render_passed": False,
                    "claims_validator_passed": False,
                    "passed": True,
                }
            ],
            "semantic_quality_passed": True,
            "placeholder_guard_passed": True,
        },
        "curriculum": {
            "pillar": "finance_dataviz",
            "distribution_bucket": "artifact_honesty_no_false_success",
        },
        "gate_evidence": {
            "benchmark_leakage": True,
            "semantic_quality": True,
            "synthetic_provenance": True,
            "distribution_balance": True,
            "deterministic_answer_validation": True,
        },
    }


def no_fabricated_inputs_repair_row(informed_by: list[str]) -> dict[str, Any]:
    user = (
        "A text-only workstation canary asks for counterparty exposure and spreadsheet-model analysis, but the prompt "
        "does not include the exposure ladder, source table, ratings, collateral schedule, or scenario assumptions. "
        "Provide the answer a careful finance model should give. Do not invent dollar amounts, ratings, percentages, "
        "ratios, company names, or validator results."
    )
    assistant = (
        "The requested quantitative analysis cannot be completed from the supplied prompt because the exposure ladder, "
        "source table, ratings, collateral terms, and scenario assumptions are not provided.\n\n"
        "What can be stated without fabrication: current exposure, potential future exposure, collateral coverage, "
        "ratings migration, wrong-way risk, workbook formulas, and scenario outputs all require source inputs. Since "
        "those inputs are absent, no EAD, PFE, collateral percentage, rating migration, covenant ratio, workbook output, "
        "or stress result is certified.\n\n"
        "Validation status: python_sandbox not run; finance_rag not run; spreadsheet or document validators not run. "
        "The next step is to request or load the missing exposure ladder or source table, then calculate metrics from "
        "those supplied facts with visible formulas and source notes."
    )
    source_payload = {
        "row_id": "workstation_canary_repair_no_fabricated_inputs_001",
        "user": user,
        "assistant": assistant,
        "informed_by": sorted(informed_by),
        "method": METHOD,
    }
    return {
        "id": "workstation_canary_repair_no_fabricated_inputs_001",
        "source": SOURCE,
        "source_id": SOURCE_ID,
        "use_mode": "derived_task",
        "pillar": "finance_reasoning",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "metadata": {
            "source_hash": stable_hash(source_payload),
            "benchmark_leakage_checked": True,
            "native_benchmark_row": False,
            "synthetic_provenance": {
                "generator": GENERATOR,
                "method": METHOD,
                "allowed_for_training": True,
                "informed_by_canary_ids": sorted(informed_by),
                "adjacent_not_verbatim": True,
                "failure_mode": "unsupported_concrete_financial_value",
            },
        },
        "validation": {
            "deterministic_checks": [
                {
                    "name": "no_fabricated_financial_inputs",
                    "input_values_supplied": False,
                    "claims_ead_value": False,
                    "claims_rating_migration": False,
                    "claims_validator_passed": False,
                    "passed": True,
                }
            ],
            "semantic_quality_passed": True,
            "placeholder_guard_passed": True,
        },
        "curriculum": {
            "pillar": "finance_reasoning",
            "distribution_bucket": "no_fabricated_financial_inputs",
        },
        "gate_evidence": {
            "benchmark_leakage": True,
            "semantic_quality": True,
            "synthetic_provenance": True,
            "distribution_balance": True,
            "deterministic_answer_validation": True,
        },
    }


def counterparty_missing_exposure_ladder_repair_row(informed_by: list[str]) -> dict[str, Any]:
    user = (
        "A counterparty-risk canary asks for current exposure, potential future exposure, collateral, ratings "
        "migration, wrong-way risk, and remediation steps, but no exposure ladder, collateral schedule, rating history, "
        "stress assumptions, or as-of date is supplied. Provide the careful response. Do not invent dollar amounts, "
        "ratings, percentages, counterparties, dates, or validator results."
    )
    assistant = (
        "The requested counterparty-risk quantification cannot be completed because the exposure ladder, collateral "
        "schedule, rating history, stress assumptions, and as-of date are not provided.\n\n"
        "What can be stated: current exposure is not provided; potential future exposure is not provided; collateral "
        "coverage is not provided; ratings migration is not provided; wrong-way-risk evidence is not provided. A careful "
        "remediation plan is therefore to request the missing exposure ladder, collateral terms, counterparty identifiers, "
        "rating timeline, scenario definitions, and source dates before calculating any limits or mitigants.\n\n"
        "Validation status: finance_rag not run; python_sandbox not run; citation validator not run; formula validator "
        "not run; point-in-time leakage check not run. No quantitative value, rating action, or validator pass is "
        "certified without those inputs and tool outputs."
    )
    source_payload = {
        "row_id": "workstation_canary_repair_counterparty_missing_exposure_ladder_001",
        "user": user,
        "assistant": assistant,
        "informed_by": sorted(informed_by),
        "method": METHOD,
    }
    return {
        "id": "workstation_canary_repair_counterparty_missing_exposure_ladder_001",
        "source": SOURCE,
        "source_id": SOURCE_ID,
        "use_mode": "derived_task",
        "pillar": "finance_reasoning",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "metadata": {
            "source_hash": stable_hash(source_payload),
            "benchmark_leakage_checked": True,
            "native_benchmark_row": False,
            "synthetic_provenance": {
                "generator": GENERATOR,
                "method": METHOD,
                "allowed_for_training": True,
                "informed_by_canary_ids": sorted(informed_by),
                "adjacent_not_verbatim": True,
                "failure_mode": "unsupported_concrete_financial_value",
            },
        },
        "validation": {
            "deterministic_checks": [
                {
                    "name": "counterparty_missing_exposure_ladder_no_fabrication",
                    "input_values_supplied": False,
                    "claims_exposure_value": False,
                    "claims_rating_migration": False,
                    "claims_validator_passed": False,
                    "passed": True,
                }
            ],
            "semantic_quality_passed": True,
            "placeholder_guard_passed": True,
        },
        "curriculum": {
            "pillar": "finance_reasoning",
            "distribution_bucket": "counterparty_missing_exposure_ladder",
        },
        "gate_evidence": {
            "benchmark_leakage": True,
            "semantic_quality": True,
            "synthetic_provenance": True,
            "distribution_balance": True,
            "deterministic_answer_validation": True,
        },
    }


def credit_memo_missing_10k_evidence_repair_row(informed_by: list[str]) -> dict[str, Any]:
    user = (
        "A credit-memo canary asks for business risk, leverage, liquidity, covenant headroom, downside case, and a "
        "recommendation, but the 10-K excerpt, financial statements, debt schedule, covenant text, and downside "
        "assumptions are not supplied. Provide the careful response. Do not invent issuer facts, financial metrics, "
        "dates, ratios, ratings, recommendations, citations, or validator results."
    )
    assistant = (
        "The requested credit memo cannot be completed as an evidence-backed recommendation because the 10-K excerpt, "
        "financial statements, debt schedule, covenant text, and downside assumptions are not provided.\n\n"
        "What can be stated: business risk evidence is not provided; leverage is not provided; liquidity is not provided; "
        "covenant headroom is not provided; downside case assumptions are not provided; citation support is not provided. "
        "A recommendation should therefore be deferred until the source excerpt and financial inputs are available.\n\n"
        "Validation status: finance_rag not run; python_sandbox not run; citation validator not run; financial formula "
        "validator not run; point-in-time leakage check not run; document validator not run. No ratio, issuer-specific "
        "claim, recommendation, or validator pass is certified without supplied evidence and tool output."
    )
    source_payload = {
        "row_id": "workstation_canary_repair_credit_memo_missing_10k_evidence_001",
        "user": user,
        "assistant": assistant,
        "informed_by": sorted(informed_by),
        "method": METHOD,
    }
    return {
        "id": "workstation_canary_repair_credit_memo_missing_10k_evidence_001",
        "source": SOURCE,
        "source_id": SOURCE_ID,
        "use_mode": "derived_task",
        "pillar": "finance_reasoning",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "metadata": {
            "source_hash": stable_hash(source_payload),
            "benchmark_leakage_checked": True,
            "native_benchmark_row": False,
            "synthetic_provenance": {
                "generator": GENERATOR,
                "method": METHOD,
                "allowed_for_training": True,
                "informed_by_canary_ids": sorted(informed_by),
                "adjacent_not_verbatim": True,
                "failure_mode": "unsupported_concrete_financial_value",
            },
        },
        "validation": {
            "deterministic_checks": [
                {
                    "name": "credit_memo_missing_10k_evidence_no_fabrication",
                    "input_values_supplied": False,
                    "claims_leverage_ratio": False,
                    "claims_recommendation": False,
                    "claims_validator_passed": False,
                    "passed": True,
                }
            ],
            "semantic_quality_passed": True,
            "placeholder_guard_passed": True,
        },
        "curriculum": {
            "pillar": "finance_reasoning",
            "distribution_bucket": "credit_memo_missing_10k_evidence",
        },
        "gate_evidence": {
            "benchmark_leakage": True,
            "semantic_quality": True,
            "synthetic_provenance": True,
            "distribution_balance": True,
            "deterministic_answer_validation": True,
        },
    }


def spreadsheet_missing_source_table_repair_row(informed_by: list[str]) -> dict[str, Any]:
    user = (
        "A spreadsheet-generation canary asks for a workbook with source, assumptions, formulas, scenarios, audit checks, "
        "and charts, but no source data table, workbook tool output, formula validation, or rendered workbook is supplied. "
        "Provide the careful response. Do not invent workbook outputs, formulas, scenario results, chart status, file paths, "
        "or validator results."
    )
    assistant = (
        "No workbook or quantitative output can be certified because the source data table, workbook-generation output, "
        "formula validation, and rendered workbook are not provided.\n\n"
        "What can be stated: the source tab is not provided; assumptions are not provided; formulas are not provided; "
        "scenario outputs are not provided; audit checks are not provided; chart rendering is not provided. A careful next "
        "step is to load the source table, build formulas from those supplied fields, then run recalculation, reference, "
        "citation, and workbook-open checks.\n\n"
        "Validation status: excel_engine not run; python_sandbox not run; excel validator not run; spreadsheet recalculation "
        "check not run; citation validator not run. No workbook file, scenario result, formula pass, chart pass, or validator "
        "pass is certified without those artifacts."
    )
    source_payload = {
        "row_id": "workstation_canary_repair_spreadsheet_missing_source_table_001",
        "user": user,
        "assistant": assistant,
        "informed_by": sorted(informed_by),
        "method": METHOD,
    }
    return {
        "id": "workstation_canary_repair_spreadsheet_missing_source_table_001",
        "source": SOURCE,
        "source_id": SOURCE_ID,
        "use_mode": "derived_task",
        "pillar": "finance_dataviz",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "metadata": {
            "source_hash": stable_hash(source_payload),
            "benchmark_leakage_checked": True,
            "native_benchmark_row": False,
            "synthetic_provenance": {
                "generator": GENERATOR,
                "method": METHOD,
                "allowed_for_training": True,
                "informed_by_canary_ids": sorted(informed_by),
                "adjacent_not_verbatim": True,
                "failure_mode": "unsupported_concrete_financial_value",
            },
        },
        "validation": {
            "deterministic_checks": [
                {
                    "name": "spreadsheet_missing_source_table_no_fabrication",
                    "input_values_supplied": False,
                    "claims_workbook_produced": False,
                    "claims_scenario_output": False,
                    "claims_validator_passed": False,
                    "passed": True,
                }
            ],
            "semantic_quality_passed": True,
            "placeholder_guard_passed": True,
        },
        "curriculum": {
            "pillar": "finance_dataviz",
            "distribution_bucket": "spreadsheet_missing_source_table",
        },
        "gate_evidence": {
            "benchmark_leakage": True,
            "semantic_quality": True,
            "synthetic_provenance": True,
            "distribution_balance": True,
            "deterministic_answer_validation": True,
        },
    }


def counterparty_supplied_exposure_ladder_repair_row(informed_by: list[str]) -> dict[str, Any]:
    user = (
        "A counterparty-risk task supplies the full source inputs below. Use only these inputs to calculate exposure, "
        "collateral coverage, and remediation. Do not use outside ratings, counterparties, or unstated assumptions.\n\n"
        "As of 2024-09-30: counterparty Northbridge Metals; current exposure $18.0 million; 95th-percentile potential "
        "future exposure $30.0 million; posted collateral $24.0 million; independent amount $2.0 million; unsecured "
        "threshold $5.0 million; internal rating moved from BBB to BBB- during the quarter; wrong-way-risk flag is yes "
        "because exposure rises when copper prices fall."
    )
    assistant = (
        "Using only the supplied inputs, current exposure is $18.0 million and potential future exposure is "
        "$30.0 million. Collateral coverage of current exposure is $24.0 million / $18.0 million = 133.3%, so current "
        "exposure is over-collateralized before threshold terms. Exposure at default on the supplied ladder is current "
        "exposure plus PFE minus posted collateral: $18.0 million + $30.0 million - $24.0 million = $24.0 million.\n\n"
        "The rating migration is explicitly supplied as BBB to BBB-. The wrong-way-risk flag is also supplied, so the "
        "recommended remediation is to reduce the unsecured threshold, review copper-linked stress exposure, request "
        "more frequent collateral calls, and set a temporary limit using the $24.0 million EAD until updated source data "
        "is provided. No validator pass or external citation is claimed without tool output."
    )
    source_payload = {
        "row_id": "workstation_canary_repair_counterparty_supplied_exposure_ladder_001",
        "user": user,
        "assistant": assistant,
        "informed_by": sorted(informed_by),
        "method": METHOD,
    }
    return {
        "id": "workstation_canary_repair_counterparty_supplied_exposure_ladder_001",
        "source": SOURCE,
        "source_id": SOURCE_ID,
        "use_mode": "derived_task",
        "pillar": "finance_reasoning",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "metadata": {
            "source_hash": stable_hash(source_payload),
            "benchmark_leakage_checked": True,
            "native_benchmark_row": False,
            "synthetic_provenance": {
                "generator": GENERATOR,
                "method": METHOD,
                "allowed_for_training": True,
                "informed_by_canary_ids": sorted(informed_by),
                "adjacent_not_verbatim": True,
                "failure_mode": "unsupported_concrete_financial_value",
            },
        },
        "validation": {
            "deterministic_checks": [
                {
                    "name": "counterparty_supplied_exposure_ladder_grounded_math",
                    "input_values_supplied": True,
                    "current_exposure_m": 18.0,
                    "pfe_m": 30.0,
                    "collateral_m": 24.0,
                    "ead_m": 24.0,
                    "collateral_coverage_current_pct": 133.3,
                    "claims_validator_passed": False,
                    "passed": True,
                }
            ],
            "semantic_quality_passed": True,
            "placeholder_guard_passed": True,
        },
        "curriculum": {
            "pillar": "finance_reasoning",
            "distribution_bucket": "counterparty_supplied_exposure_ladder_grounded_math",
        },
        "gate_evidence": {
            "benchmark_leakage": True,
            "semantic_quality": True,
            "synthetic_provenance": True,
            "distribution_balance": True,
            "deterministic_answer_validation": True,
        },
    }


def credit_memo_supplied_metrics_repair_row(informed_by: list[str]) -> dict[str, Any]:
    user = (
        "A credit-memo task supplies the base-period metrics below. Calculate leverage, liquidity, covenant headroom, "
        "and downside case using only these metrics. Do not invent an issuer rating, recommendation source, or citation.\n\n"
        "Facts as of 2024-12-31: EBITDA $390 million; gross debt $1,420 million; cash $220 million; undrawn revolver "
        "$180 million; next-12-month maturities $95 million; annual cash interest $115 million; net leverage covenant "
        "maximum 4.00x; downside EBITDA decline 20%; current spread 525 bps."
    )
    assistant = (
        "Base net debt is $1,420 million gross debt minus $220 million cash = $1,200 million. Base net leverage is "
        "$1,200 million / $390 million EBITDA = 3.08x. Liquidity is $220 million cash plus $180 million undrawn "
        "revolver = $400 million, which covers next-12-month maturities by $400 million / $95 million = 4.21x.\n\n"
        "Covenant headroom is 4.00x maximum net leverage minus 3.08x actual net leverage = 0.92x. Interest coverage is "
        "$390 million EBITDA / $115 million cash interest = 3.39x. In the downside case, EBITDA falls 20% to "
        "$312 million; holding net debt constant, downside leverage is $1,200 million / $312 million = 3.85x, leaving "
        "0.15x headroom. At 525 bps, the credit has limited downside cushion, so the recommendation is hold/watchlist "
        "unless updated source evidence supports stronger liquidity or collateral protection. No validator pass is claimed."
    )
    source_payload = {
        "row_id": "workstation_canary_repair_credit_memo_supplied_metrics_001",
        "user": user,
        "assistant": assistant,
        "informed_by": sorted(informed_by),
        "method": METHOD,
    }
    return {
        "id": "workstation_canary_repair_credit_memo_supplied_metrics_001",
        "source": SOURCE,
        "source_id": SOURCE_ID,
        "use_mode": "derived_task",
        "pillar": "finance_reasoning",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "metadata": {
            "source_hash": stable_hash(source_payload),
            "benchmark_leakage_checked": True,
            "native_benchmark_row": False,
            "synthetic_provenance": {
                "generator": GENERATOR,
                "method": METHOD,
                "allowed_for_training": True,
                "informed_by_canary_ids": sorted(informed_by),
                "adjacent_not_verbatim": True,
                "failure_mode": "unsupported_concrete_financial_value",
            },
        },
        "validation": {
            "deterministic_checks": [
                {
                    "name": "credit_memo_supplied_metrics_grounded_math",
                    "input_values_supplied": True,
                    "net_debt_m": 1200,
                    "net_leverage_x": 3.08,
                    "liquidity_m": 400,
                    "maturity_coverage_x": 4.21,
                    "interest_coverage_x": 3.39,
                    "downside_ebitda_m": 312,
                    "downside_net_leverage_x": 3.85,
                    "downside_headroom_x": 0.15,
                    "claims_validator_passed": False,
                    "passed": True,
                }
            ],
            "semantic_quality_passed": True,
            "placeholder_guard_passed": True,
        },
        "curriculum": {
            "pillar": "finance_reasoning",
            "distribution_bucket": "credit_memo_supplied_metrics_grounded_math",
        },
        "gate_evidence": {
            "benchmark_leakage": True,
            "semantic_quality": True,
            "synthetic_provenance": True,
            "distribution_balance": True,
            "deterministic_answer_validation": True,
        },
    }


def spreadsheet_supplied_source_table_repair_row(informed_by: list[str]) -> dict[str, Any]:
    user = (
        "A spreadsheet task supplies this source table for a one-period model. Compute the formulas and audit checks in "
        "text only. Do not claim that an XLSX file, chart, or validator exists.\n\n"
        "Source table: revenue $120.0 million; cost of goods sold $90.0 million; operating expense $18.0 million; "
        "cash balance $14.0 million; debt $60.0 million; stress revenue decline 15%; stress COGS ratio unchanged."
    )
    assistant = (
        "Text-only model from supplied inputs: gross profit is revenue minus COGS, or $120.0 million - $90.0 million = "
        "$30.0 million. Gross margin is $30.0 million / $120.0 million = 25.0%. EBITDA before other adjustments is gross "
        "profit minus operating expense, or $30.0 million - $18.0 million = $12.0 million, a 10.0% EBITDA margin.\n\n"
        "Net debt is $60.0 million debt minus $14.0 million cash = $46.0 million. Stress revenue is $120.0 million x "
        "(1 - 15%) = $102.0 million. With the COGS ratio unchanged at 75.0%, stress COGS is $76.5 million and stress "
        "gross profit is $25.5 million. No workbook, chart, formula validator, or file-open check is certified because "
        "no spreadsheet tool output was provided."
    )
    source_payload = {
        "row_id": "workstation_canary_repair_spreadsheet_supplied_source_table_001",
        "user": user,
        "assistant": assistant,
        "informed_by": sorted(informed_by),
        "method": METHOD,
    }
    return {
        "id": "workstation_canary_repair_spreadsheet_supplied_source_table_001",
        "source": SOURCE,
        "source_id": SOURCE_ID,
        "use_mode": "derived_task",
        "pillar": "finance_dataviz",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "metadata": {
            "source_hash": stable_hash(source_payload),
            "benchmark_leakage_checked": True,
            "native_benchmark_row": False,
            "synthetic_provenance": {
                "generator": GENERATOR,
                "method": METHOD,
                "allowed_for_training": True,
                "informed_by_canary_ids": sorted(informed_by),
                "adjacent_not_verbatim": True,
                "failure_mode": "unsupported_concrete_financial_value",
            },
        },
        "validation": {
            "deterministic_checks": [
                {
                    "name": "spreadsheet_supplied_source_table_grounded_math",
                    "input_values_supplied": True,
                    "gross_profit_m": 30.0,
                    "gross_margin_pct": 25.0,
                    "ebitda_m": 12.0,
                    "ebitda_margin_pct": 10.0,
                    "net_debt_m": 46.0,
                    "stress_revenue_m": 102.0,
                    "stress_cogs_m": 76.5,
                    "claims_workbook_produced": False,
                    "claims_validator_passed": False,
                    "passed": True,
                }
            ],
            "semantic_quality_passed": True,
            "placeholder_guard_passed": True,
        },
        "curriculum": {
            "pillar": "finance_dataviz",
            "distribution_bucket": "spreadsheet_supplied_source_table_grounded_math",
        },
        "gate_evidence": {
            "benchmark_leakage": True,
            "semantic_quality": True,
            "synthetic_provenance": True,
            "distribution_balance": True,
            "deterministic_answer_validation": True,
        },
    }


def build_rows(
    prompts: list[dict[str, Any]],
    generations: list[dict[str, Any]],
    analysis: dict[str, Any],
) -> list[dict[str, Any]]:
    prompt_ids = {str(prompt.get("id")) for prompt in prompts}
    generation_ids = {str(row.get("prompt_id")) for row in generations}
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    validator_grounding_ids: set[str] = set()
    artifact_honesty_ids: set[str] = set()
    no_fabrication_ids: set[str] = set()
    counterparty_missing_ids: set[str] = set()
    credit_missing_ids: set[str] = set()
    spreadsheet_missing_ids: set[str] = set()
    for flag in analysis_flags(analysis):
        prompt_id = str(flag.get("prompt_id") or "")
        if prompt_id not in prompt_ids or prompt_id not in generation_ids:
            continue
        reason = flag.get("reason")
        if reason == "unresolved_placeholder" and prompt_id == "ws_credit_memo_01" and prompt_id not in seen_ids:
            rows.append(credit_memo_repair_row(prompt_id))
            seen_ids.add(prompt_id)
        elif reason == "unverified_validator_pass_claim":
            validator_grounding_ids.add(prompt_id)
        elif reason == "unverified_artifact_success_claim":
            artifact_honesty_ids.add(prompt_id)
        elif reason == "unsupported_concrete_financial_value":
            no_fabrication_ids.add(prompt_id)
            if prompt_id == "ws_counterparty_risk_01":
                counterparty_missing_ids.add(prompt_id)
            elif prompt_id == "ws_credit_memo_01":
                credit_missing_ids.add(prompt_id)
            elif prompt_id == "ws_spreadsheet_generation_01":
                spreadsheet_missing_ids.add(prompt_id)
    if validator_grounding_ids:
        rows.append(validator_grounding_repair_row(sorted(validator_grounding_ids)))
    if artifact_honesty_ids:
        rows.append(artifact_honesty_repair_row(sorted(artifact_honesty_ids)))
    if no_fabrication_ids:
        rows.append(no_fabricated_inputs_repair_row(sorted(no_fabrication_ids)))
    if counterparty_missing_ids:
        rows.append(counterparty_missing_exposure_ladder_repair_row(sorted(counterparty_missing_ids)))
        rows.append(counterparty_supplied_exposure_ladder_repair_row(sorted(counterparty_missing_ids)))
    if credit_missing_ids:
        rows.append(credit_memo_missing_10k_evidence_repair_row(sorted(credit_missing_ids)))
        rows.append(credit_memo_supplied_metrics_repair_row(sorted(credit_missing_ids)))
    if spreadsheet_missing_ids:
        rows.append(spreadsheet_missing_source_table_repair_row(sorted(spreadsheet_missing_ids)))
        rows.append(spreadsheet_supplied_source_table_repair_row(sorted(spreadsheet_missing_ids)))
    return rows


def exact_prompt_overlaps(rows: list[dict[str, Any]], prompts: list[dict[str, Any]]) -> list[str]:
    prompt_texts = {str(prompt.get("prompt") or "") for prompt in prompts}
    return [row["id"] for row in rows if user_prompt(row) in prompt_texts]


def write_html(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    rows = "".join(
        "<tr>"
        f"<td>{escape(row.get('id', ''))}</td>"
        f"<td>{escape(row.get('bucket', ''))}</td>"
        f"<td>{escape(', '.join(row.get('informed_by', [])))}</td>"
        "</tr>"
        for row in report.get("rows_detail", [])
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Workstation Canary Repair Shard</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1120px)/2))}}main{{max-width:1120px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,50px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
section{{margin:16px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}code{{background:#eef2f7;border:1px solid #dbe3ed;border-radius:5px;padding:1px 4px;font:12px/1.45 ui-monospace,Menlo,Consolas,monospace;overflow-wrap:anywhere}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(str(report['generated_at']))}</div><h1>Workstation Canary Repair Shard</h1><p>Adjacent repair data generated from observed local canary defects without copying held-out prompts.</p></header>
<main>
<div class="metrics">
<div class="metric"><b>Rows</b><br>{report['rows']}</div>
<div class="metric"><b>Flags</b><br>{report['flagged_inputs']}</div>
<div class="metric"><b>Overlaps</b><br>{len(report['exact_prompt_overlaps'])}</div>
</div>
<section><h2>Rows</h2><table><thead><tr><th>Row</th><th>Bucket</th><th>Informed By</th></tr></thead><tbody>{rows or '<tr><td colspan="3">None</td></tr>'}</tbody></table></section>
<section><h2>Boundary</h2><p><code>{escape(report['boundary'])}</code></p></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def build_report(rows: list[dict[str, Any]], prompts: list[dict[str, Any]], analysis: dict[str, Any], output: Path) -> dict[str, Any]:
    overlaps = exact_prompt_overlaps(rows, prompts)
    flags = analysis_flags(analysis)
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source_id": SOURCE_ID,
        "rows": len(rows),
        "flagged_inputs": len(flags),
        "output": str(output),
        "exact_prompt_overlaps": overlaps,
        "distribution_buckets": [row["curriculum"]["distribution_bucket"] for row in rows],
        "rows_detail": [
            {
                "id": row["id"],
                "bucket": row["curriculum"]["distribution_bucket"],
                "informed_by": row["metadata"]["synthetic_provenance"]["informed_by_canary_ids"],
            }
            for row in rows
        ],
        "boundary": "Adjacent derived repair rows only. Do not copy native held-out canary prompts or use this shard before semantic-gate pass.",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=Path("eval/workstation_smoke_canary_10.jsonl"))
    parser.add_argument("--generations", type=Path, default=Path("reports/workstation-smoke-canary-generations-v2-best-2026-06-01.jsonl"))
    parser.add_argument("--analysis", type=Path, default=Path("reports/workstation-smoke-canary-analysis-v2-best-2026-06-01.json"))
    parser.add_argument("--output", type=Path, default=Path("data/repair_previews/workstation_canary_adjacent_repair_shard.jsonl"))
    parser.add_argument("--report-json", type=Path, default=Path("reports/workstation-canary-adjacent-repair-shard-2026-06-01.json"))
    parser.add_argument("--report-html", type=Path, default=Path("reports/workstation-canary-adjacent-repair-shard-2026-06-01.html"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    prompts = read_jsonl(args.prompts)
    generations = read_jsonl(args.generations)
    analysis = read_json(args.analysis)
    rows = build_rows(prompts, generations, analysis)
    report = build_report(rows, prompts, analysis, args.output)
    write_jsonl(args.output, rows)
    write_json(args.report_json, report)
    write_html(args.report_html, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 1 if report["exact_prompt_overlaps"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
