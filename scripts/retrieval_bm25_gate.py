#!/usr/bin/env python3
"""Build a BM25 evidence index and citation precision gate."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from html import escape
import json
import math
import re
import time
from pathlib import Path
from typing import Any

try:
    from scripts import retrieval_manifest
except ImportError:  # pragma: no cover - direct script execution fallback
    import retrieval_manifest  # type: ignore


SPAN_REF_RE = re.compile(r"\[\[span:([A-Za-z0-9_.:-]+)\]\]")
K1 = 1.5
B = 0.75


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return retrieval_manifest.load_jsonl(path)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def build_bm25_index(manifest: dict[str, Any]) -> dict[str, Any]:
    documents = list(manifest.get("documents", []))
    postings: dict[str, dict[str, int]] = defaultdict(dict)
    doc_lengths: dict[str, int] = {}
    doc_tokens: dict[str, list[str]] = {}
    for doc in documents:
        doc_id = str(doc.get("doc_id"))
        tokens = retrieval_manifest.tokenize(str(doc.get("text") or ""))
        doc_tokens[doc_id] = tokens
        doc_lengths[doc_id] = len(tokens)
        for token, count in Counter(tokens).items():
            postings[token][doc_id] = count
    avg_doc_len = sum(doc_lengths.values()) / len(doc_lengths) if doc_lengths else 0.0
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "retriever": "bm25_local",
        "k1": K1,
        "b": B,
        "doc_count": len(documents),
        "avg_doc_len": round(avg_doc_len, 6),
        "doc_lengths": doc_lengths,
        "doc_tokens": doc_tokens,
        "postings": {token: dict(sorted(docs.items())) for token, docs in sorted(postings.items())},
    }


def bm25_score(query_tokens: list[str], doc_id: str, index: dict[str, Any]) -> float:
    postings = index.get("postings", {})
    doc_lengths = index.get("doc_lengths", {})
    doc_count = int(index.get("doc_count") or 0)
    avg_doc_len = float(index.get("avg_doc_len") or 0.0)
    doc_len = int(doc_lengths.get(doc_id) or 0)
    if not query_tokens or not doc_count or not avg_doc_len or not doc_len:
        return 0.0
    score = 0.0
    for token in query_tokens:
        token_postings = postings.get(token, {})
        tf = int(token_postings.get(doc_id) or 0)
        if tf <= 0:
            continue
        df = len(token_postings)
        idf = math.log(1 + (doc_count - df + 0.5) / (df + 0.5))
        denom = tf + K1 * (1 - B + B * doc_len / avg_doc_len)
        score += idf * (tf * (K1 + 1)) / denom
    return score


def rank_bm25(query_text: str, documents: list[dict[str, Any]], index: dict[str, Any]) -> list[dict[str, Any]]:
    query_tokens = retrieval_manifest.tokenize(query_text)
    ranked: list[dict[str, Any]] = []
    for doc in documents:
        doc_id = str(doc.get("doc_id"))
        score = bm25_score(query_tokens, doc_id, index)
        ranked.append({"doc_id": doc_id, "score": round(score, 6), "source_id": doc.get("source_id")})
    ranked.sort(key=lambda item: (-item["score"], str(item["doc_id"])))
    return ranked


def evaluate_bm25(manifest: dict[str, Any], index: dict[str, Any], recall10_threshold: float = 0.95) -> dict[str, Any]:
    documents = list(manifest.get("documents", []))
    queries = list(manifest.get("queries", []))
    hits = {1: 0, 5: 0, 10: 0}
    reciprocal_ranks: list[float] = []
    results: list[dict[str, Any]] = []
    for query in queries:
        ranked = rank_bm25(str(query.get("query_text") or ""), documents, index)
        gold = {str(doc_id) for doc_id in query.get("gold_doc_ids", [])}
        gold_ranks = [idx for idx, item in enumerate(ranked, start=1) if item["doc_id"] in gold]
        best_rank = min(gold_ranks) if gold_ranks else None
        if best_rank:
            reciprocal_ranks.append(1.0 / best_rank)
        else:
            reciprocal_ranks.append(0.0)
        for k in hits:
            if best_rank is not None and best_rank <= k:
                hits[k] += 1
        results.append(
            {
                "query_id": query.get("query_id"),
                "row_id": query.get("row_id"),
                "source_id": query.get("source_id"),
                "gold_doc_ids": sorted(gold),
                "gold_best_rank": best_rank,
                "top_docs": ranked[:10],
            }
        )
    query_count = len(queries)
    metrics = {
        "recall_at_1": round(hits[1] / query_count, 6) if query_count else 0.0,
        "recall_at_5": round(hits[5] / query_count, 6) if query_count else 0.0,
        "recall_at_10": round(hits[10] / query_count, 6) if query_count else 0.0,
        "mrr": round(sum(reciprocal_ranks) / query_count, 6) if query_count else 0.0,
    }
    return {
        "severity": "pass" if query_count and metrics["recall_at_10"] >= recall10_threshold else "fail",
        "retriever": "bm25_local",
        "recall10_threshold": recall10_threshold,
        "document_count": len(documents),
        "query_count": query_count,
        "metrics": metrics,
        "results": results,
    }


def row_id(row: dict[str, Any], index: int = 0) -> str:
    return str(row.get("id") or row.get("row_id") or f"row-{index:06d}")


def assistant_text(row: dict[str, Any]) -> str:
    parts: list[str] = []
    for message in row.get("messages", []):
        if isinstance(message, dict) and message.get("role") == "assistant" and isinstance(message.get("content"), str):
            parts.append(message["content"])
    return "\n".join(parts)


def evaluate_citation_precision(
    manifest: dict[str, Any],
    rows: list[dict[str, Any]],
    precision_threshold: float = 1.0,
    coverage_threshold: float = 0.9,
) -> dict[str, Any]:
    row_by_id = {row_id(row, index): row for index, row in enumerate(rows, start=1)}
    query_rows = list(manifest.get("queries", []))
    results: list[dict[str, Any]] = []
    cited_total = 0
    valid_cited = 0
    invalid: list[dict[str, Any]] = []
    covered = 0
    eligible = 0
    for query in query_rows:
        rid = str(query.get("row_id") or query.get("query_id"))
        gold = {str(doc_id) for doc_id in query.get("gold_doc_ids", [])}
        if not gold:
            continue
        eligible += 1
        row = row_by_id.get(rid, {})
        citations = SPAN_REF_RE.findall(assistant_text(row))
        cited_total += len(citations)
        valid_for_row = [citation for citation in citations if citation in gold]
        valid_cited += len(valid_for_row)
        invalid_for_row = [citation for citation in citations if citation not in gold]
        if valid_for_row:
            covered += 1
        for citation in invalid_for_row:
            invalid.append({"row_id": rid, "citation": citation, "gold_doc_ids": sorted(gold)})
        results.append(
            {
                "row_id": rid,
                "gold_doc_ids": sorted(gold),
                "citations": citations,
                "valid_citations": valid_for_row,
                "invalid_citations": invalid_for_row,
                "gold_cited": bool(valid_for_row),
            }
        )
    precision = valid_cited / cited_total if cited_total else 0.0
    coverage = covered / eligible if eligible else 0.0
    if precision < precision_threshold:
        severity = "fail"
    elif coverage < coverage_threshold:
        severity = "warn"
    else:
        severity = "pass"
    return {
        "severity": severity,
        "precision_threshold": precision_threshold,
        "coverage_threshold": coverage_threshold,
        "eligible_queries": eligible,
        "metrics": {
            "citation_precision": round(precision, 6),
            "gold_citation_coverage": round(coverage, 6),
            "citation_count": cited_total,
            "valid_citation_count": valid_cited,
            "invalid_citation_count": len(invalid),
            "covered_queries": covered,
        },
        "invalid_citations": invalid,
        "results": results,
    }


def combine_severity(*severities: str) -> str:
    if "fail" in severities:
        return "fail"
    if "warn" in severities:
        return "warn"
    return "pass"


def build_report(
    manifest: dict[str, Any],
    rows: list[dict[str, Any]],
    recall10_threshold: float,
    precision_threshold: float,
    coverage_threshold: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    index = build_bm25_index(manifest)
    bm25 = evaluate_bm25(manifest, index, recall10_threshold=recall10_threshold)
    citation = evaluate_citation_precision(
        manifest,
        rows,
        precision_threshold=precision_threshold,
        coverage_threshold=coverage_threshold,
    )
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "severity": combine_severity(bm25["severity"], citation["severity"]),
        "bm25": bm25,
        "citation_precision": citation,
        "interpretation": "BM25 recall is a local retrieval gate; citation coverage must improve before citation-required training scale-up.",
    }
    return index, report


def write_html(path: Path, report: dict[str, Any], index: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"report": report, "index_summary": {k: index.get(k) for k in ["retriever", "doc_count", "avg_doc_len", "k1", "b"]}}
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    bm25 = report["bm25"]
    citation = report["citation_precision"]
    result_rows = "".join(
        "<tr>"
        f"<td>{escape(str(result.get('query_id')))}</td>"
        f"<td>{escape(str(result.get('source_id')))}</td>"
        f"<td>{escape(str(result.get('gold_best_rank')))}</td>"
        f"<td>{escape(', '.join(item['doc_id'] for item in result.get('top_docs', [])[:3]))}</td>"
        "</tr>"
        for result in bm25.get("results", [])
    )
    invalid_rows = "".join(
        "<tr>"
        f"<td>{escape(str(item.get('row_id')))}</td>"
        f"<td>{escape(str(item.get('citation')))}</td>"
        f"<td>{escape(', '.join(item.get('gold_doc_ids', [])))}</td>"
        "</tr>"
        for item in citation.get("invalid_citations", [])
    ) or '<tr><td colspan="3">None</td></tr>'
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>BM25 Citation Gate</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1120px)/2))}}main{{max-width:1120px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,50px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
section{{margin:16px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(str(report['generated_at']))}</div><h1>BM25 Citation Gate</h1><p>Persisted local BM25 index plus citation precision and coverage audit for governed evidence rows.</p></header>
<main>
<div class="metrics">
<div class="metric"><b>Status</b><br>{escape(report['severity'])}</div>
<div class="metric"><b>BM25 Recall@10</b><br>{bm25['metrics']['recall_at_10']:.3f}</div>
<div class="metric"><b>MRR</b><br>{bm25['metrics']['mrr']:.3f}</div>
<div class="metric"><b>Citation Precision</b><br>{citation['metrics']['citation_precision']:.3f}</div>
<div class="metric"><b>Gold Coverage</b><br>{citation['metrics']['gold_citation_coverage']:.3f}</div>
</div>
<section><h2>BM25 Results</h2><table><thead><tr><th>Query</th><th>Source</th><th>Gold Rank</th><th>Top 3 Docs</th></tr></thead><tbody>{result_rows}</tbody></table></section>
<section><h2>Invalid Citations</h2><table><thead><tr><th>Row</th><th>Citation</th><th>Gold Docs</th></tr></thead><tbody>{invalid_rows}</tbody></table></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/retrieval/local-evidence-manifest-2026-06-01.json"))
    parser.add_argument(
        "--source-rows",
        type=Path,
        action="append",
        default=None,
        help="JSONL rows whose assistant citations should be checked. May be supplied multiple times.",
    )
    parser.add_argument("--index-json", type=Path, default=Path("data/retrieval/bm25-index-2026-06-01.json"))
    parser.add_argument("--report-json", type=Path, default=Path("reports/retrieval-bm25-citation-gate-2026-06-01.json"))
    parser.add_argument("--report-html", type=Path, default=Path("reports/retrieval-bm25-citation-gate-2026-06-01.html"))
    parser.add_argument("--recall10-threshold", type=float, default=0.95)
    parser.add_argument("--citation-precision-threshold", type=float, default=1.0)
    parser.add_argument("--citation-coverage-threshold", type=float, default=0.9)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = load_json(args.manifest)
    source_row_paths = args.source_rows or [Path("data/repair_previews/v2_1_hardprompt_candidate_combined_repairs.jsonl")]
    rows = [row for source_row_path in source_row_paths for row in load_jsonl(source_row_path)]
    index, report = build_report(
        manifest,
        rows,
        recall10_threshold=args.recall10_threshold,
        precision_threshold=args.citation_precision_threshold,
        coverage_threshold=args.citation_coverage_threshold,
    )
    write_json(args.index_json, index)
    write_json(args.report_json, report)
    write_html(args.report_html, report, index)
    print(
        json.dumps(
            {
                "severity": report["severity"],
                "bm25_recall_at_10": report["bm25"]["metrics"]["recall_at_10"],
                "bm25_mrr": report["bm25"]["metrics"]["mrr"],
                "citation_precision": report["citation_precision"]["metrics"]["citation_precision"],
                "gold_citation_coverage": report["citation_precision"]["metrics"]["gold_citation_coverage"],
            },
            indent=2,
        )
    )
    return 1 if report["severity"] == "fail" else 0


if __name__ == "__main__":
    raise SystemExit(main())
