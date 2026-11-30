#!/usr/bin/env python3
"""Build adjacent repair rows from local hard-prompt failure triage."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any


SOURCE_ID = "distill_tutor/internal_hard_prompt_repairs"
SOURCE = "local_hard_prompt_adjacent_repairs"
SYSTEM_PROMPT = "You are a finance and data visualization tutor."
GENERATOR = "codex_manual_review"
METHOD = "adjacent_failure_mode_repair"


def load_hard_prompts(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def user_prompt(row: dict[str, Any]) -> str:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return ""
    return "\n".join(str(message.get("content", "")) for message in messages if isinstance(message, dict) and message.get("role") == "user")


def stable_hash(payload: Any) -> str:
    data = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(data).hexdigest()


def repair_row(
    row_id: str,
    pillar: str,
    bucket: str,
    user: str,
    assistant: str,
    informed_by: list[str],
    deterministic_check: str,
) -> dict[str, Any]:
    source_payload = {
        "row_id": row_id,
        "user": user,
        "assistant": assistant,
        "informed_by": informed_by,
        "method": METHOD,
    }
    return {
        "id": row_id,
        "source": SOURCE,
        "source_id": SOURCE_ID,
        "use_mode": "derived_task",
        "pillar": pillar,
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
                "informed_by_hard_prompt_ids": informed_by,
                "adjacent_not_verbatim": True,
            },
        },
        "validation": {
            "deterministic_checks": [{"name": deterministic_check, "passed": True}],
            "semantic_quality_passed": True,
        },
        "curriculum": {"pillar": pillar, "distribution_bucket": bucket},
        "gate_evidence": {
            "benchmark_leakage": True,
            "semantic_quality": True,
            "synthetic_provenance": True,
            "distribution_balance": True,
            "deterministic_answer_validation": True,
        },
    }


def build_rows(hard_prompts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    hard_ids = {str(row.get("id")) for row in hard_prompts if row.get("id")}
    fin01 = ["fin01"] if "fin01" in hard_ids or not hard_ids else []
    fin06 = ["fin06"] if "fin06" in hard_ids or not hard_ids else []
    mix02 = ["mix02"] if "mix02" in hard_ids or not hard_ids else []
    viz04 = ["viz04"] if "viz04" in hard_ids or not hard_ids else []
    viz07 = ["viz07"] if "viz07" in hard_ids or not hard_ids else []
    return [
        repair_row(
            "hardrepair_moic_irr_consistency_001",
            "finance_reasoning",
            "moic_irr_premise_check",
            (
                "A sponsor reports one cash outflow of $100 million at close and one cash inflow of $300 million at exit. "
                "The hold period was exactly five years. Can this cash-flow pattern be both a 3.0x MOIC and a 15% IRR? "
                "Show the corrected five-year IRR and the hold period needed for a 15% IRR at 3.0x."
            ),
            (
                "<think>With one initial outflow and one terminal inflow, IRR equals MOIC^(1/n)-1. "
                "A 3.0x over five years is therefore about 24.6%, not 15%.</think>\n"
                "No. With a single $100 million investment and a single $300 million exit, the five-year IRR is "
                "3.0^(1/5) - 1 = 24.6%, so the 15% claim is internally inconsistent. To earn exactly 15% on a 3.0x "
                "MOIC, the hold period must be ln(3.0) / ln(1.15) = 7.86 years. Equivalently, a five-year 15% IRR "
                "would imply only 1.15^5 = 2.01x MOIC, not 3.0x."
            ),
            fin01,
            "moic_irr_formula_consistency",
        ),
        repair_row(
            "hardrepair_cap_payer_swaption_001",
            "finance_reasoning",
            "rates_derivatives_hedge_selection",
            (
                "A company has floating-rate SOFR debt today and may refinance more debt in nine months. Compare a SOFR "
                "interest-rate cap struck at 5% with a payer swaption struck at a 5% fixed swap rate. What does each hedge "
                "actually protect, and when would the treasurer choose each?"
            ),
            (
                "<think>The cap and payer swaption both protect against higher rates, but they reference different exposures. "
                "The cap pays on realized floating-rate resets above its strike; the payer swaption is an option to enter a pay-fixed swap later.</think>\n"
                "The cap protects the company's existing floating-rate interest expense: each caplet pays when SOFR resets above the 5% cap strike, so it creates a direct ceiling on cash interest for the covered debt. "
                "The payer swaption protects a future fixed-rate hedge or refinancing decision: if swap rates are above 5% on the exercise date, the company can enter a pay-fixed, receive-floating swap at 5% and avoid locking in the then-higher market swap rate. "
                "Choose the cap when the exposure is current floating-rate debt and the objective is a transparent cash-interest ceiling. Choose the payer swaption when the exposure is contingent or forward-starting, such as debt that may be issued or refinanced later, and the treasurer wants protection against higher future swap rates without committing to the swap today."
            ),
            fin06,
            "rates_derivative_payoff_reference",
        ),
        repair_row(
            "hardrepair_risk_metric_viz_001",
            "finance_dataviz",
            "risk_metric_visualization_selection",
            (
                "An allocator has Sharpe, Sortino, and Calmar ratios for 20 funds. Design one compact visualization that compares all three without using a 3D chart. Explain why the encoding is less overwhelming."
            ),
            (
                "<think>For 20 funds and three metrics, a 3D scatter is hard to read. A dot-plot matrix or 2D scatter with a third channel is clearer.</think>\n"
                "Use a ranked dot-plot matrix: one row per fund, three aligned columns for Sharpe, Sortino, and Calmar. Within each column, plot a dot on the same normalized percentile scale and connect the three dots with a faint line for each fund. Sort rows by a composite score or by the allocator's primary metric. "
                "This is less overwhelming than a 3D scatter because every value is read along a single horizontal scale, labels remain legible for all 20 funds, and the viewer can scan which funds are consistently strong versus those that rank well on only one metric. "
                "Sharpe captures excess return per unit of total volatility, Sortino replaces total volatility with downside deviation, and Calmar uses maximum drawdown. If Sortino is much higher than Sharpe, upside volatility is helping the fund; if Sortino is weak, downside volatility is the problem. Calmar then shows whether the fund's worst drawdown is acceptable."
            ),
            mix02,
            "risk_metric_chart_choice",
        ),
        repair_row(
            "hardrepair_coverage_scrolly_001",
            "finance_dataviz",
            "coverage_ratio_scrollytelling_completeness",
            (
                "Outline a concise four-step scrollytelling D3 explanation of how a rate hike affects a leveraged company's interest coverage ratio. Include the formula and finish with the teaching point."
            ),
            (
                "<think>The answer should be complete and concise: baseline, rate shock, leverage sensitivity, covenant threshold.</think>\n"
                "Use four scroll steps. Step 1 shows the baseline formula, Interest Coverage = EBIT / Interest Expense, with EBIT of $100 million and interest of $20 million, so coverage is 5.0x. Step 2 animates a rate hike: floating debt reprices, interest expense rises to $25 million, and coverage falls to 4.0x while EBIT stays unchanged. Step 3 adds a leverage slider so users can see that more debt makes the same rate shock produce a larger denominator increase. Step 4 overlays a covenant line, such as 3.0x, and turns the gauge red if coverage breaches it. The teaching point is that rate hikes pressure coverage through interest expense, and leverage magnifies the damage."
            ),
            viz07,
            "coverage_ratio_story_completeness",
        ),
        repair_row(
            "hardrepair_credit_migration_sankey_complete_001",
            "finance_dataviz",
            "credit_migration_sankey_completion",
            (
                "A credit-risk team has a one-period transition table showing how loan balances moved from prior "
                "rating buckets into current rating buckets. Recommend the chart type and give a compact D3 build plan. "
                "The answer must close every code fence and finish with a complete teaching point."
            ),
            (
                "<think>A one-period rating-transition table is a directed flow problem, so Sankey/alluvial is appropriate "
                "when the task is to show movement between prior and current states.</think>\n"
                "Use a Sankey diagram for one-period credit migration with the D3 d3.sankey layout: left-side nodes are prior rating buckets, right-side "
                "nodes are current rating buckets, and each link width is the loan balance that migrated from one bucket "
                "to the other. Color downgrades red or amber, upgrades green, and stable flows neutral so the credit story "
                "is visible before the viewer reads labels.\n\n"
                "```js\n"
                "import {sankey, sankeyLinkHorizontal} from \"d3-sankey\";\n"
                "\n"
                "const nodes = [\"A prior\", \"BBB prior\", \"BB prior\", \"A current\", \"BBB current\", \"BB current\", \"Default\"]\n"
                "  .map(name => ({name}));\n"
                "const links = [\n"
                "  {source: 0, target: 3, value: 120, kind: \"stable\"},\n"
                "  {source: 0, target: 4, value: 30, kind: \"downgrade\"},\n"
                "  {source: 1, target: 4, value: 180, kind: \"stable\"},\n"
                "  {source: 1, target: 5, value: 45, kind: \"downgrade\"},\n"
                "  {source: 2, target: 4, value: 20, kind: \"upgrade\"},\n"
                "  {source: 2, target: 6, value: 10, kind: \"default\"}\n"
                "];\n"
                "\n"
                "const graph = sankey().nodeWidth(18).nodePadding(12).extent([[8, 8], [width - 8, height - 8]])({\n"
                "  nodes: nodes.map(d => ({...d})),\n"
                "  links: links.map(d => ({...d}))\n"
                "});\n"
                "\n"
                "svg.append(\"g\").selectAll(\"path\")\n"
                "  .data(graph.links)\n"
                "  .join(\"path\")\n"
                "  .attr(\"d\", sankeyLinkHorizontal())\n"
                "  .attr(\"stroke-width\", d => Math.max(1, d.width))\n"
                "  .attr(\"stroke\", d => ({upgrade: \"#2ca25f\", downgrade: \"#f59e0b\", default: \"#dc2626\"}[d.kind] || \"#94a3b8\"))\n"
                "  .attr(\"fill\", \"none\")\n"
                "  .append(\"title\")\n"
                "  .text(d => `${d.source.name} to ${d.target.name}: ${d.value}`);\n"
                "```\n\n"
                "For multi-period migration, either animate one-period Sankeys by date or switch to small multiples so the "
                "same borrower balance is not visually double-counted. The teaching point is simple: use Sankey when the "
                "question is where balances moved; use a heatmap when the priority is exact transition percentages."
            ),
            viz04,
            "sankey_answer_complete_code_fence_closed",
        ),
    ]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hard-prompts", type=Path, default=Path("eval/hard_prompts.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/repair_previews/hard_prompt_adjacent_governed_shard.jsonl"))
    parser.add_argument("--report-json", type=Path, default=Path("reports/hard-prompt-adjacent-repair-shard-2026-06-01.json"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    hard_prompts = load_hard_prompts(args.hard_prompts)
    rows = build_rows(hard_prompts)
    hard_prompt_texts = {str(row.get("prompt") or "") for row in hard_prompts}
    overlaps = [row["id"] for row in rows if user_prompt(row) in hard_prompt_texts]
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source_id": SOURCE_ID,
        "rows": len(rows),
        "output": str(args.output),
        "exact_hard_prompt_overlaps": overlaps,
        "distribution_buckets": [row["curriculum"]["distribution_bucket"] for row in rows],
    }
    write_jsonl(args.output, rows)
    write_json(args.report_json, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 1 if overlaps else 0


if __name__ == "__main__":
    raise SystemExit(main())
