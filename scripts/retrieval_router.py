#!/usr/bin/env python3
"""Build retrieval context packs from local governed evidence and filing-page indexes."""

from __future__ import annotations

import argparse
from collections import Counter
from html import escape
import json
import time
from pathlib import Path
from typing import Any

try:
    from scripts import official_filing_retrieval_gate, retrieval_bm25_gate, retrieval_manifest
except ImportError:  # pragma: no cover - direct script execution fallback
    import official_filing_retrieval_gate  # type: ignore
    import retrieval_bm25_gate  # type: ignore
    import retrieval_manifest  # type: ignore


OFFICIAL_QUERY_TERMS = {
    "jpmorgan",
    "jpmorganchase",
    "chase",
    "citigroup",
    "citi",
    "10-k",
    "annual report",
    "filing",
    "form 10-k",
    "repurchase",
    "banking book",
}
VISUAL_QUERY_TERMS = {
    "chart",
    "charts",
    "dashboard",
    "d3",
    "observable",
    "plot",
    "scatter",
    "visual",
    "visualization",
    "visualize",
    "waterfall",
    "heatmap",
    "treemap",
    "sunburst",
    "histogram",
    "box",
    "violin",
    "beeswarm",
    "axis",
    "scale",
    "scrollytelling",
}
GENERIC_FINANCE_TOKENS = {
    "analyst",
    "answer",
    "better",
    "between",
    "company",
    "compare",
    "concrete",
    "corporate",
    "debt",
    "difference",
    "explain",
    "finance",
    "financial",
    "floating-rate",
    "fund",
    "funds",
    "hedge",
    "margin",
    "one",
    "other",
    "over",
    "prefer",
    "rate",
    "rates",
    "reason",
    "risk",
    "show",
    "treasurer",
    "using",
    "walk",
    "would",
}
RATES_DERIVATIVES_SOURCE_ID = "public/cftc_occ_rates_derivatives_reference"
LBO_FORMULA_SOURCE_ID = "public/lbo_moic_irr_formula_reference"
PRIVATE_FUND_SOURCE_ID = "public/private_fund_performance_formula_reference"
BOND_YTM_SOURCE_ID = "public/bond_ytm_formula_reference"
RATES_DERIVATIVES_QUERY_TERMS = {
    "cap",
    "caplet",
    "caplets",
    "collar",
    "floor",
    "floating-rate",
    "hedge",
    "payer",
    "pay-fixed",
    "swap",
    "swaps",
    "swaption",
    "swaptions",
    "treasurer",
}
LBO_FORMULA_CORE_TERMS = {"moic", "irr"}
LBO_FORMULA_TIMING_TERMS = {"annualized", "hold", "holding", "period", "time", "timing", "year", "years", "5-year"}
PRIVATE_FUND_QUERY_TERMS = {
    "dpi",
    "rvpi",
    "tvpi",
    "j-curve",
    "paid-in",
    "unrealized",
    "realized",
}
BOND_YTM_YIELD_TERMS = {"yield", "ytm"}
BOND_YTM_PRICING_TERMS = {"coupon", "discount", "maturity", "par", "price", "priced", "pricing"}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text().splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no} is not a JSON object")
        rows.append(row)
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + ("\n" if rows else ""))


def truncate(text: str, max_chars: int) -> str:
    compact = " ".join(str(text).split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 14].rstrip() + " ... [trimmed]"


def token_overlap(query: str, text: str) -> dict[str, Any]:
    query_tokens = {token for token in retrieval_manifest.tokenize(query) if not token.isdigit()}
    text_tokens = {token for token in retrieval_manifest.tokenize(text) if not token.isdigit()}
    overlap = sorted(query_tokens & text_tokens)
    signature_tokens = sorted(token for token in query_tokens if token not in GENERIC_FINANCE_TOKENS)
    signature_overlap = sorted(set(signature_tokens) & text_tokens)
    return {
        "overlap_tokens": overlap,
        "overlap_count": len(overlap),
        "query_token_count": len(query_tokens),
        "query_coverage": round(len(overlap) / len(query_tokens), 6) if query_tokens else 0.0,
        "signature_tokens": signature_tokens,
        "signature_overlap_tokens": signature_overlap,
        "signature_overlap_count": len(signature_overlap),
    }


def official_routing_allowed(query: str) -> bool:
    lower = query.lower()
    return any(term in lower for term in OFFICIAL_QUERY_TERMS)


def visual_routing_allowed(query: str, pillar: str | None = None) -> bool:
    pillar_text = (pillar or "").lower()
    if "viz" in pillar_text or "chart" in pillar_text:
        return True
    query_tokens = set(retrieval_manifest.tokenize(query))
    return bool(query_tokens & VISUAL_QUERY_TERMS)


def evidence_routing_allowed(pillar: str | None = None) -> bool:
    pillar_text = (pillar or "").lower()
    return not ("viz" in pillar_text or "chart" in pillar_text)


def rates_derivatives_routing_allowed(query: str) -> bool:
    query_tokens = set(retrieval_manifest.tokenize(query))
    return bool(query_tokens & RATES_DERIVATIVES_QUERY_TERMS)


def lbo_formula_routing_allowed(query: str) -> bool:
    query_tokens = set(retrieval_manifest.tokenize(query))
    return LBO_FORMULA_CORE_TERMS.issubset(query_tokens) and bool(query_tokens & LBO_FORMULA_TIMING_TERMS)


def private_fund_routing_allowed(query: str) -> bool:
    query_tokens = set(retrieval_manifest.tokenize(query))
    return "fund" in query_tokens and bool(query_tokens & PRIVATE_FUND_QUERY_TERMS)


def bond_ytm_routing_allowed(query: str) -> bool:
    query_tokens = set(retrieval_manifest.tokenize(query))
    return "bond" in query_tokens and bool(query_tokens & BOND_YTM_YIELD_TERMS) and bool(query_tokens & BOND_YTM_PRICING_TERMS)


def evidence_contexts(query: str, manifest: dict[str, Any], top_k: int, max_chars: int, pillar: str | None = None) -> list[dict[str, Any]]:
    if not evidence_routing_allowed(pillar):
        return []
    documents = list(manifest.get("documents", []))
    if not documents:
        return []
    index = retrieval_bm25_gate.build_bm25_index(manifest)
    ranked = retrieval_bm25_gate.rank_bm25(query, documents, index)
    by_doc = {str(doc.get("doc_id")): doc for doc in documents}
    contexts: list[dict[str, Any]] = []
    for rank, item in enumerate(ranked, start=1):
        if len(contexts) >= top_k:
            break
        if float(item.get("score") or 0.0) <= 0.0:
            continue
        doc_id = str(item["doc_id"])
        doc = by_doc.get(doc_id)
        if not doc:
            continue
        is_rates_derivatives_reference = doc.get("source_id") == RATES_DERIVATIVES_SOURCE_ID
        is_lbo_formula_reference = doc.get("source_id") == LBO_FORMULA_SOURCE_ID
        is_private_fund_reference = doc.get("source_id") == PRIVATE_FUND_SOURCE_ID
        is_bond_ytm_reference = doc.get("source_id") == BOND_YTM_SOURCE_ID
        if is_rates_derivatives_reference and not rates_derivatives_routing_allowed(query):
            continue
        if is_lbo_formula_reference and not lbo_formula_routing_allowed(query):
            continue
        if is_private_fund_reference and not private_fund_routing_allowed(query):
            continue
        if is_bond_ytm_reference and not bond_ytm_routing_allowed(query):
            continue
        relevance = token_overlap(query, str(doc.get("text") or ""))
        if is_rates_derivatives_reference or is_lbo_formula_reference or is_private_fund_reference or is_bond_ytm_reference:
            if relevance["signature_overlap_count"] == 0:
                continue
        else:
            if relevance["overlap_count"] < 2 or relevance["query_coverage"] < 0.12:
                continue
            if relevance["signature_tokens"] and relevance["signature_overlap_count"] == 0:
                continue
        contexts.append(
            {
                "context_id": f"evidence:{doc_id}",
                "source_type": "evidence_span",
                "retriever": "bm25_local",
                "rank": rank,
                "score": item["score"],
                "citation": f"[[span:{doc_id}]]",
                "source_id": doc.get("source_id"),
                "row_id": doc.get("row_id"),
                "as_of_date": doc.get("as_of_date"),
                "source_hash": doc.get("source_hash"),
                "relevance": relevance,
                "snippet": truncate(str(doc.get("text") or ""), max_chars),
            }
        )
    return contexts


def filing_contexts(query: str, pages: list[dict[str, Any]], top_k: int, max_chars: int) -> list[dict[str, Any]]:
    if not pages or not official_routing_allowed(query):
        return []
    index = official_filing_retrieval_gate.build_exact_index(pages)
    ranked = official_filing_retrieval_gate.rank_pages(query, index)
    by_page = {str(page.get("corpus_id")): page for page in pages}
    contexts: list[dict[str, Any]] = []
    for rank, item in enumerate(ranked, start=1):
        if len(contexts) >= top_k:
            break
        if float(item.get("score") or 0.0) <= 0.0:
            continue
        corpus_id = str(item["corpus_id"])
        page = by_page.get(corpus_id)
        if not page:
            continue
        relevance = token_overlap(query, str(page.get("markdown") or ""))
        if relevance["overlap_count"] < 3 or relevance["query_coverage"] < 0.2:
            continue
        doc_id = str(page.get("doc_id") or "unknown")
        page_no = page.get("page_number_in_doc")
        page_label = f"p{page_no}" if page_no is not None else f"corpus{corpus_id}"
        contexts.append(
            {
                "context_id": f"filing:{corpus_id}",
                "source_type": "official_filing_page",
                "retriever": "official_filing_exact_terms",
                "rank": rank,
                "score": item["score"],
                "citation": f"[[filing:{doc_id}:{page_label}]]",
                "doc_id": doc_id,
                "corpus_id": corpus_id,
                "page_number_in_doc": page_no,
                "cache_path": page.get("cache_path"),
                "relevance": relevance,
                "snippet": truncate(str(page.get("markdown") or ""), max_chars),
            }
        )
    return contexts


def canon_text(entry: dict[str, Any]) -> str:
    fields = [
        entry.get("id"),
        entry.get("finance_domain"),
        entry.get("decision_question"),
        entry.get("good_example"),
        entry.get("bad_example"),
    ]
    for key in ["recommended_charts", "avoid_charts", "interactions", "d3_observable_hooks", "accessibility", "rubric"]:
        value = entry.get(key)
        if isinstance(value, list):
            fields.extend(str(item) for item in value)
    return "\n".join(str(field) for field in fields if field)


def viz_canon_contexts(query: str, canon: list[dict[str, Any]], top_k: int, max_chars: int, pillar: str | None = None) -> list[dict[str, Any]]:
    if not visual_routing_allowed(query, pillar):
        return []
    contexts: list[dict[str, Any]] = []
    query_tokens = set(retrieval_manifest.tokenize(query))
    for entry in canon:
        text = canon_text(entry)
        relevance = token_overlap(query, text)
        if relevance["overlap_count"] < 2:
            continue
        score = 0.0
        entry_tokens = Counter(retrieval_manifest.tokenize(text))
        for token in query_tokens:
            if token in entry_tokens:
                score += 1.0 + entry_tokens[token] ** 0.5
        summary_bits = []
        if entry.get("decision_question"):
            summary_bits.append(str(entry["decision_question"]))
        if entry.get("recommended_charts"):
            summary_bits.append("Recommended: " + ", ".join(str(item) for item in entry["recommended_charts"]))
        if entry.get("avoid_charts"):
            summary_bits.append("Avoid: " + ", ".join(str(item) for item in entry["avoid_charts"]))
        if entry.get("interactions"):
            summary_bits.append("Interactions: " + ", ".join(str(item) for item in entry["interactions"]))
        contexts.append(
            {
                "context_id": f"viz:{entry.get('id')}",
                "source_type": "viz_canon",
                "retriever": "viz_canon_token_overlap",
                "score": round(score, 6),
                "citation": f"[[viz:{entry.get('id')}]]",
                "finance_domain": entry.get("finance_domain"),
                "relevance": relevance,
                "snippet": truncate(" ".join(summary_bits), max_chars),
            }
        )
    contexts.sort(key=lambda item: (-float(item.get("score") or 0.0), str(item.get("context_id"))))
    return contexts[:top_k]


def route_query(
    query: str,
    manifest: dict[str, Any],
    official_pages: list[dict[str, Any]],
    viz_canon: list[dict[str, Any]] | None = None,
    pillar: str | None = None,
    top_k: int = 6,
    max_chars: int = 700,
) -> list[dict[str, Any]]:
    per_retriever = max(top_k, 1)
    contexts = evidence_contexts(query, manifest, top_k=per_retriever, max_chars=max_chars, pillar=pillar)
    contexts.extend(filing_contexts(query, official_pages, top_k=per_retriever, max_chars=max_chars))
    contexts.extend(viz_canon_contexts(query, viz_canon or [], top_k=per_retriever, max_chars=max_chars, pillar=pillar))
    source_rank = {"evidence_span": 0, "viz_canon": 1, "official_filing_page": 2}
    contexts.sort(
        key=lambda item: (
            -float(item.get("score") or 0.0),
            source_rank.get(str(item.get("source_type")), 9),
            str(item.get("context_id")),
        )
    )
    return contexts[:top_k]


def build_context_pack(prompt: dict[str, Any], contexts: list[dict[str, Any]]) -> dict[str, Any]:
    lines = []
    for idx, context in enumerate(contexts, start=1):
        lines.append(f"[{idx}] {context['citation']} {context['snippet']}")
    retrieval_context = "\n".join(lines)
    prompt_text = str(prompt["prompt"])
    if retrieval_context:
        augmented = (
            "Use the retrieved context only where it is relevant. For factual claims supported by retrieved context, "
            "copy the exact citation token such as [[span:...]] or [[viz:...]]. Do not cite bracketed item numbers "
            "such as [[1]] or [1].\n\n"
            f"Retrieved context:\n{retrieval_context}\n\nUser prompt:\n{prompt_text}"
        )
    else:
        augmented = prompt_text
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prompt_id": str(prompt["id"]),
        "pillar": prompt.get("pillar"),
        "prompt": prompt_text,
        "context_count": len(contexts),
        "retrieval_context": retrieval_context,
        "augmented_prompt": augmented,
        "contexts": contexts,
    }


def build_report(context_packs: list[dict[str, Any]], min_context_prompts: int) -> dict[str, Any]:
    prompt_count = len(context_packs)
    prompts_with_context = sum(1 for pack in context_packs if pack.get("context_count", 0) > 0)
    source_counts = Counter(
        context.get("source_type")
        for pack in context_packs
        for context in pack.get("contexts", [])
        if context.get("source_type")
    )
    zero_context_prompts = [pack["prompt_id"] for pack in context_packs if pack.get("context_count", 0) == 0]
    metrics = {
        "prompt_count": prompt_count,
        "prompts_with_context": prompts_with_context,
        "total_contexts": sum(int(pack.get("context_count") or 0) for pack in context_packs),
        "source_type_counts": dict(sorted(source_counts.items())),
        "zero_context_prompts": zero_context_prompts,
        "min_context_prompts": min_context_prompts,
    }
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "severity": "pass" if prompts_with_context >= min_context_prompts else "fail",
        "metrics": metrics,
        "interpretation": "Local retrieval router contexts are prompt-augmentation inputs, not semantic judgments.",
    }


def write_html(path: Path, report: dict[str, Any], context_packs: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"report": report, "sample_contexts": context_packs[:5]}
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    rows = "".join(
        "<tr>"
        f"<td>{escape(str(pack['prompt_id']))}</td>"
        f"<td>{escape(str(pack.get('pillar')))}</td>"
        f"<td>{pack.get('context_count', 0)}</td>"
        f"<td>{escape(', '.join(context['citation'] for context in pack.get('contexts', [])[:3]))}</td>"
        "</tr>"
        for pack in context_packs
    )
    metrics = report["metrics"]
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Retrieval Router Context Packs</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1040px)/2))}}main{{max-width:1040px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,48px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px}}
.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}
th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}
</style></head><body><header><div>{escape(report['generated_at'])}</div><h1>Retrieval Router Context Packs</h1><p>Local cited context packs for hard-prompt generation and repair workflows.</p></header>
<main><div class="metrics">
<div class="metric"><b>Severity</b><br>{escape(report['severity'])}</div>
<div class="metric"><b>Prompts</b><br>{metrics['prompt_count']}</div>
<div class="metric"><b>With Context</b><br>{metrics['prompts_with_context']}</div>
<div class="metric"><b>Total Contexts</b><br>{metrics['total_contexts']}</div>
</div><section><h2>Prompt Coverage</h2><table><thead><tr><th>Prompt</th><th>Pillar</th><th>Contexts</th><th>Top Citations</th></tr></thead><tbody>{rows}</tbody></table></section></main>
<script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def build_index_manifest(path: Path, args: argparse.Namespace, report: dict[str, Any]) -> None:
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "retrieval_router": {
            "script": "scripts/retrieval_router.py",
            "context_path": str(args.output_jsonl),
            "report_json": str(args.report_json),
            "report_html": str(args.report_html),
            "severity": report["severity"],
            "metrics": report["metrics"],
        },
        "sources": {
            "evidence_manifest": str(args.manifest_json),
            "official_filing_cache_root": str(args.cache_root),
            "visualization_canon": str(args.viz_canon_json),
            "bm25_index": "data/retrieval/bm25-index-cited-2026-06-01.json",
            "official_filing_index": "data/retrieval/official-filing-exact-index-2026-06-01.json",
        },
        "boundary": "Router uses local lexical/BM25 and exact-term retrieval. It is not a neural embedding/reranker index.",
    }
    write_json(path, payload)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=Path("eval/hard_prompts.jsonl"))
    parser.add_argument("--manifest-json", type=Path, default=Path("data/retrieval/local-evidence-manifest-2026-06-01.json"))
    parser.add_argument("--cache-root", type=Path, default=Path("reports/dataset-candidate-row-cache"))
    parser.add_argument("--viz-canon-json", type=Path, default=Path("data/viz_canon/canon.json"))
    parser.add_argument("--output-jsonl", type=Path, default=Path("data/retrieval/hard-prompt-contexts-2026-06-01.jsonl"))
    parser.add_argument("--report-json", type=Path, default=Path("reports/retrieval-router-hard-prompts-2026-06-01.json"))
    parser.add_argument("--report-html", type=Path, default=Path("reports/retrieval-router-hard-prompts-2026-06-01.html"))
    parser.add_argument("--index-manifest", type=Path, default=Path("data/retrieval/index_manifest.json"))
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--max-context-chars", type=int, default=700)
    parser.add_argument("--min-context-prompts", type=int, default=10)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    prompts = load_jsonl(args.prompts)
    manifest = load_json(args.manifest_json)
    official_pages = official_filing_retrieval_gate.load_cached_corpus_pages(args.cache_root)
    viz_canon = json.loads(args.viz_canon_json.read_text()) if args.viz_canon_json.exists() else []
    context_packs = [
        build_context_pack(
            prompt,
            route_query(
                str(prompt["prompt"]),
                manifest,
                official_pages,
                viz_canon=viz_canon,
                pillar=str(prompt.get("pillar") or ""),
                top_k=args.top_k,
                max_chars=args.max_context_chars,
            ),
        )
        for prompt in prompts
    ]
    report = build_report(context_packs, min_context_prompts=args.min_context_prompts)
    write_jsonl(args.output_jsonl, context_packs)
    write_json(args.report_json, report)
    write_html(args.report_html, report, context_packs)
    build_index_manifest(args.index_manifest, args, report)
    print(json.dumps({"severity": report["severity"], "metrics": report["metrics"]}, indent=2))
    return 0 if report["severity"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
