#!/usr/bin/env python3
"""Build a finance-mapped visualization canon for distill-tutor training and eval."""

from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path
import time
from typing import Any


REQUIRED_DOMAINS = [
    "lbo_value_creation_bridge",
    "lp_risk_adjusted_performance",
    "yield_curve_key_rate_duration",
    "credit_rating_migration_flows",
    "fund_risk_return_scatter",
    "dcf_waterfall_sensitivity",
    "rate_hike_coverage_scrolly",
    "portfolio_concentration_risk",
    "deal_irr_distribution",
    "correlation_regime_breakdown",
    "log_scale_financial_series",
    "aum_level_and_growth",
]


BASE_RUBRIC = [
    "Every mark maps to a named financial quantity, unit, and calculation date.",
    "The recommended chart must be compared against at least one plausible but weaker alternative.",
    "The design must expose uncertainty, sensitivity, or assumptions when they drive the decision.",
    "The answer must include interaction behavior and a non-interactive fallback.",
    "Accessibility must cover labels, keyboard or table fallback, and color-independent reading.",
]


def entry(
    item_id: str,
    finance_domain: str,
    decision_question: str,
    recommended_charts: list[str],
    avoid_charts: list[str],
    interactions: list[str],
    d3_hooks: list[str],
    good_example: str,
    bad_example: str,
    accessibility: list[str],
    training_prompt: str,
) -> dict[str, Any]:
    return {
        "id": item_id,
        "finance_domain": finance_domain,
        "decision_question": decision_question,
        "recommended_charts": recommended_charts,
        "avoid_charts": avoid_charts,
        "interactions": interactions,
        "d3_observable_hooks": d3_hooks,
        "good_example": good_example,
        "bad_example": bad_example,
        "accessibility": accessibility,
        "rubric": list(BASE_RUBRIC),
        "training_prompt": training_prompt,
    }


def build_canon() -> list[dict[str, Any]]:
    return [
        entry(
            "lbo_value_creation_bridge",
            "private_equity_lbo",
            "Which operating, leverage, multiple, and timing components drove sponsor MOIC and IRR?",
            ["waterfall bridge", "small-multiple contribution bars", "IRR sensitivity strip"],
            ["pie chart", "unlabeled stacked bar", "3D waterfall"],
            ["hover contribution math", "toggle MOIC versus IRR", "scenario slider for exit multiple and debt paydown"],
            ["d3.stack for component bars", "d3.scaleLinear for value bridge", "Observable inputs.range for exit multiple"],
            "A bridge starts at entry equity and walks EBITDA growth, margin, debt paydown, multiple change, fees, and exit equity value with signed bars.",
            "A decorative waterfall that mixes enterprise value, equity value, and percent IRR on one axis hides the value driver math.",
            ["direct labels on each bridge segment", "table fallback with signed dollar and multiple impact", "diverging palette plus sign labels"],
            "Design an LBO value-creation bridge that decomposes MOIC and explains why IRR changes under different hold periods.",
        ),
        entry(
            "lp_risk_adjusted_performance",
            "limited_partner_reporting",
            "Did the portfolio outperform a benchmark after accounting for drawdown, volatility, beta, and timing?",
            ["indexed cumulative return lines", "drawdown area", "rolling Sharpe and tracking-error panels"],
            ["dual-axis return and volatility chart", "single total-return bar", "pie chart of returns"],
            ["brush date range", "toggle net versus gross", "annotate drawdown troughs and recovery dates"],
            ["d3.line for indexed NAV", "d3.area for drawdown", "linked x-scale brush across panels"],
            "A three-panel dashboard links cumulative return, drawdown, and rolling risk metrics on one shared time axis.",
            "A single cumulative return line with no benchmark, drawdown, or risk metric overstates performance quality.",
            ["screen-reader summary of max drawdown and annualized return", "visible benchmark labels at line ends", "color plus stroke-dash encoding"],
            "Build an LP dashboard that communicates risk-adjusted performance against a benchmark without misleading dual axes.",
        ),
        entry(
            "yield_curve_key_rate_duration",
            "fixed_income_risk",
            "Where is a bond portfolio exposed along the curve, and how does value respond to key-rate shocks?",
            ["key-rate duration bar ladder", "interactive curve shift panel", "PV01 heatmap by tenor and sleeve"],
            ["single duration number", "3D yield surface for a static portfolio", "unscaled radar chart"],
            ["parallel, steepener, flattener, and butterfly shock buttons", "hover PV01 dollars per bp", "filter by sector or mandate"],
            ["d3.scaleBand for tenors", "d3.scaleDiverging for PV01 heat", "Observable viewof controls for shock scenarios"],
            "Bars by 2y, 5y, 10y, and 30y KRD show residual curve risk even when total duration is hedged.",
            "A single duration gauge makes a 30y liability hedge look safe even if the hedge is concentrated in 10y futures.",
            ["text labels for tenor and dollar PV01", "keyboard-accessible shock presets", "do not rely on red/green alone"],
            "Design a D3 view that makes key-rate duration and curve-shock P&L intuitive for a fixed-income PM.",
        ),
        entry(
            "credit_rating_migration_flows",
            "credit_portfolio_monitoring",
            "How did loans or bonds migrate between rating buckets, and where did downgrades concentrate?",
            ["Sankey flow", "transition matrix heatmap", "small-multiple migration bars"],
            ["stacked area with crossed categories", "node-link hairball", "animated-only flow"],
            ["filter origin rating", "highlight downgrade paths", "toggle count versus exposure-weighted flow"],
            ["d3.sankey for rating transitions", "d3.scaleSequential for transition matrix", "path tooltips with exposure and count"],
            "A Sankey from B to CCC buckets shows downgrade flow volume while a matrix quantifies transition rates.",
            "A stacked area chart by rating hides loan-level migration and makes downgrade paths impossible to trace.",
            ["matrix table fallback", "path labels for material flows", "focus states that do not require hover"],
            "Choose and specify a D3 chart for credit-rating migration flows across time and explain the tradeoffs.",
        ),
        entry(
            "fund_risk_return_scatter",
            "fund_selection",
            "Which managers offer attractive return per unit of risk, and which are outliers after fees and drawdowns?",
            ["risk-return scatter", "quadrant guide", "brushed peer table"],
            ["bubble chart with arbitrary area", "3D scatter", "rank-only bar chart"],
            ["brush to select peers", "toggle x-axis volatility versus max drawdown", "show fee and beta in tooltip"],
            ["d3.zoom and d3.brush", "d3.scaleSqrt only for true size encodings", "linked table selection state"],
            "A scatter uses x for volatility, y for excess return, color for strategy, and quadrant guides for risk-adjusted interpretation.",
            "A 3D scatter of return, volatility, and drawdown makes distances and ranking depend on camera angle.",
            ["direct axis units", "shape or stroke for selected funds", "CSV/table export for brushed points"],
            "Design a risk-return scatter for 200 funds with brushing and explain encoding pitfalls to avoid.",
        ),
        entry(
            "dcf_waterfall_sensitivity",
            "valuation_dcf",
            "Which assumptions move valuation most, and how do interacting drivers affect the conclusion?",
            ["valuation waterfall", "tornado sensitivity", "two-way sensitivity heatmap"],
            ["spider chart with too many drivers", "waterfall for interacting nonlinear drivers alone", "dual-axis valuation chart"],
            ["driver sliders", "sort tornado by absolute swing", "click waterfall segment to isolate sensitivity"],
            ["d3.scaleLinear centered on base value", "d3.join for tornado bars", "Observable reactive cells for scenarios"],
            "A base-case bridge explains value build-up while a tornado ranks WACC, margin, growth, and exit multiple swings.",
            "A waterfall with eight interacting drivers implies false additivity when the DCF actually has nonlinear cross-effects.",
            ["show base, low, and high values as text", "use diverging bars with signs", "provide scenario table fallback"],
            "Build a waterfall plus sensitivity view for a DCF and explain how to keep eight drivers readable.",
        ),
        entry(
            "rate_hike_coverage_scrolly",
            "leveraged_credit_storytelling",
            "How does a rate hike propagate through interest expense, EBITDA, coverage, covenants, and downside risk?",
            ["scrollytelling coverage-ratio bridge", "linked line and covenant threshold", "cash-flow waterfall"],
            ["static ratio table only", "generic animated infographic", "uncalibrated icon flow"],
            ["step through base rate, spread, interest expense, EBITDA, FCF, and covenant headroom", "pin covenant threshold", "toggle hedge ratio"],
            ["IntersectionObserver step state", "d3.line for coverage path", "d3.annotation for covenant breach"],
            "Each scroll step changes one numeric driver and preserves the covenant threshold across the story.",
            "A narrative animation with no fixed threshold or source numbers teaches the direction but not the financial risk.",
            ["reduced-motion static sequence", "visible step headings", "table of ratio calculations by scenario"],
            "Specify scrollytelling steps for a D3 explanation of rate hikes and leveraged-company coverage ratios.",
        ),
        entry(
            "portfolio_concentration_risk",
            "portfolio_risk",
            "Which names, sectors, and combined exposures dominate the portfolio concentration risk?",
            ["sorted horizontal bar chart", "sector-grouped bars", "treemap as secondary overview"],
            ["sunburst for precise comparison", "pie chart with many names", "unsorted treemap as primary risk control"],
            ["toggle single-name versus sector", "show top-N plus other", "highlight policy limits"],
            ["d3.scaleBand sorted descending", "d3.group for sector aggregation", "threshold line for concentration limit"],
            "A sorted bar chart with sector colors shows the largest positions and policy-limit breaches instantly.",
            "A sunburst looks rich but makes sector arc lengths and single-name weights hard to compare precisely.",
            ["percentage labels on bars", "sector legend with text labels", "screen-reader top-five summary"],
            "Compare treemap, sunburst, and bar chart for portfolio concentration risk and recommend the primary view.",
        ),
        entry(
            "deal_irr_distribution",
            "private_markets_performance",
            "What does the distribution of deal IRRs look like, including skew, outliers, and sample density?",
            ["histogram with bins", "violin or density for shape", "box plot plus jitter for summary and outliers"],
            ["average-only KPI", "pie chart", "overplotted beeswarm for thousands of deals"],
            ["bin-width control", "highlight vintage or sector", "toggle gross versus net IRR"],
            ["d3.bin for histogram", "kernel density precompute hook", "d3.forceX for sampled beeswarm"],
            "A histogram plus box summary shows fat tails and outliers while preserving count by return bucket.",
            "A single median IRR label hides whether performance comes from broad quality or a few extreme winners.",
            ["announce bin counts", "show sample size", "avoid hue-only vintage encoding"],
            "Compare histogram, box plot, violin, and beeswarm for 5,000 deal IRRs and state when each misleads.",
        ),
        entry(
            "correlation_regime_breakdown",
            "multi_asset_risk",
            "How did asset correlations change between normal markets and crisis conditions?",
            ["ordered correlation heatmap", "difference heatmap", "clustered matrix with regime toggle"],
            ["network graph as primary metric view", "unclustered 15x15 table", "3D correlation surface"],
            ["toggle normal versus crisis", "sort by asset class cluster", "hover pair-level correlation change"],
            ["d3.scaleDiverging domain -1 to 1", "hierarchical clustering order input", "canvas fallback for larger matrices"],
            "A paired heatmap and delta matrix shows both the absolute crisis correlation and the change from normal.",
            "A network graph hides the actual coefficient values and makes threshold choice look like structure.",
            ["cell text for selected pairs", "colorblind-safe diverging scale", "downloadable coefficient table"],
            "Choose the best chart for correlation breakdown among 15 assets and justify against heatmaps and networks.",
        ),
        entry(
            "log_scale_financial_series",
            "market_time_series",
            "When does a log scale clarify compound growth, and when does it hide economically relevant level changes?",
            ["line chart with explicit log axis", "indexed return chart", "small multiples of level and percent change"],
            ["unlabeled log chart", "log scale for data with zero or negative values", "dual-axis log and linear overlay"],
            ["toggle linear versus log", "annotate equal-percent moves", "warn when values cross zero"],
            ["d3.scaleLog with tick formatting", "axis subtitle for percent interpretation", "guard for nonpositive values"],
            "A log-scale equity index chart labels equal vertical distance as equal percent return and offers a linear toggle.",
            "A log chart with no axis explanation can make a late-cycle dollar drawdown look visually smaller than it is.",
            ["axis title says log scale", "tick labels show real values", "plain-language note on equal percent moves"],
            "Explain when a log scale is appropriate versus deceptive on a financial time series and how to label it.",
        ),
        entry(
            "aum_level_and_growth",
            "asset_management_operating_metrics",
            "How can a viewer see both AUM level and rate of change without a misleading dual axis?",
            ["two aligned panels", "level line plus separate growth bars", "indexed small multiples"],
            ["dual-axis level and growth line", "stacked area for a single total", "3D columns"],
            ["shared x-axis brush", "hover synchronized level and growth", "toggle net flows versus market return contribution"],
            ["shared d3.scaleTime", "d3.line for AUM level", "d3.bar rectangles for year-over-year growth"],
            "Aligned panels put AUM dollars above YoY growth percent with shared time and separate honest y-axes.",
            "A dual-axis line can imply a visual relationship between level and growth that depends on arbitrary axis scaling.",
            ["separate units in panel titles", "keyboard-linked focus across panels", "table fallback with level, growth, flows"],
            "Show both AUM level and rate of change over 10 years without a misleading dual axis.",
        ),
    ]


def training_tasks(canon: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for item in canon:
        tasks.append(
            {
                "id": f"vizcanon_{item['id']}",
                "source_id": "distill_tutor/viz_canon",
                "mode": "curriculum_prompt",
                "pillar": "finance-dataviz",
                "prompt": item["training_prompt"],
                "rubric": item["rubric"],
                "expected_elements": {
                    "recommended_charts": item["recommended_charts"],
                    "avoid_charts": item["avoid_charts"],
                    "d3_observable_hooks": item["d3_observable_hooks"],
                    "accessibility": item["accessibility"],
                },
            }
        )
    return tasks


def audit_canon(canon: list[dict[str, Any]]) -> dict[str, Any]:
    ids = {entry["id"] for entry in canon}
    missing_domains = [item_id for item_id in REQUIRED_DOMAINS if item_id not in ids]
    missing_examples = [entry["id"] for entry in canon if not entry.get("good_example") or not entry.get("bad_example")]
    missing_hooks = [entry["id"] for entry in canon if len(entry.get("d3_observable_hooks") or []) < 2]
    missing_accessibility = [entry["id"] for entry in canon if len(entry.get("accessibility") or []) < 2]
    missing_rubric = [entry["id"] for entry in canon if len(entry.get("rubric") or []) < 4]
    severity = "pass"
    if missing_domains or missing_examples or missing_hooks or missing_accessibility or missing_rubric:
        severity = "fail"
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "severity": severity,
        "metrics": {
            "entry_count": len(canon),
            "training_task_count": len(training_tasks(canon)),
            "required_domain_count": len(REQUIRED_DOMAINS),
            "missing_required_domains": missing_domains,
            "entries_missing_good_bad_examples": missing_examples,
            "entries_missing_d3_hooks": missing_hooks,
            "entries_missing_accessibility": missing_accessibility,
            "entries_missing_rubric": missing_rubric,
            "finance_domains": sorted({entry["finance_domain"] for entry in canon}),
        },
        "interpretation": "Finance-mapped visualization canon is ready for local curriculum prompts and future render validators."
        if severity == "pass"
        else "Visualization canon is incomplete; do not use it for training expansion.",
    }


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def write_html(report: dict[str, Any], canon: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps({"report": report, "canon": canon}, ensure_ascii=False).replace("</", "<\\/")
    rows = "".join(
        "<tr>"
        f"<td>{escape(entry['id'])}</td>"
        f"<td>{escape(entry['finance_domain'])}</td>"
        f"<td>{escape(entry['decision_question'])}</td>"
        f"<td>{escape(', '.join(entry['recommended_charts']))}</td>"
        f"<td>{escape(', '.join(entry['avoid_charts']))}</td>"
        "</tr>"
        for entry in canon
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Finance Visualization Canon</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1160px)/2))}}main{{max-width:1160px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,48px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
section{{margin:16px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(str(report['generated_at']))}</div><h1>Finance Visualization Canon</h1><p>Curriculum map for local financial reasoning and D3/Observable visualization training.</p></header>
<main>
<div class="metrics">
<div class="metric"><b>Severity</b><br>{escape(report['severity'])}</div>
<div class="metric"><b>Entries</b><br>{report['metrics']['entry_count']}</div>
<div class="metric"><b>Training Tasks</b><br>{report['metrics']['training_task_count']}</div>
<div class="metric"><b>Missing Domains</b><br>{len(report['metrics']['missing_required_domains'])}</div>
</div>
<section><h2>Canon Entries</h2><table><thead><tr><th>ID</th><th>Finance Domain</th><th>Decision Question</th><th>Recommended</th><th>Avoid</th></tr></thead><tbody>{rows}</tbody></table></section>
<section><h2>Interpretation</h2><p>{escape(report['interpretation'])}</p></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/viz_canon"))
    parser.add_argument("--report-json", type=Path, default=Path("reports/viz-canon-2026-06-01.json"))
    parser.add_argument("--report-html", type=Path, default=Path("reports/viz-canon-2026-06-01.html"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    canon = build_canon()
    report = audit_canon(canon)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "canon.json", canon)
    write_jsonl(args.output_dir / "canon.jsonl", canon)
    write_jsonl(args.output_dir / "training_tasks.jsonl", training_tasks(canon))
    report["artifacts"] = {
        "canon_json": str(args.output_dir / "canon.json"),
        "canon_jsonl": str(args.output_dir / "canon.jsonl"),
        "training_tasks_jsonl": str(args.output_dir / "training_tasks.jsonl"),
    }
    write_json(args.report_json, report)
    write_html(report, canon, args.report_html)
    print(json.dumps({"severity": report["severity"], **report["metrics"]}, indent=2))
    return 0 if report["severity"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
