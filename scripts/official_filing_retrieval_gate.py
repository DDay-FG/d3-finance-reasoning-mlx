#!/usr/bin/env python3
"""Exact-term retrieval gate over cached official-filing page markdown."""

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


TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[._:-][A-Za-z0-9]+)?")
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "did",
    "do",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "the",
    "to",
    "use",
    "what",
    "when",
    "which",
    "who",
    "with",
}


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text) if token.lower() not in STOPWORDS and len(token) > 1]


def cache_rows(path: Path) -> list[dict[str, Any]]:
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError:
        return []
    rows = payload.get("rows") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return []
    out: list[dict[str, Any]] = []
    for item in rows:
        if isinstance(item, dict) and isinstance(item.get("row"), dict):
            out.append(item["row"])
        elif isinstance(item, dict):
            out.append(item)
    return out


def load_cached_corpus_pages(cache_root: Path) -> list[dict[str, Any]]:
    pages_by_id: dict[str, dict[str, Any]] = {}
    for path in sorted(cache_root.rglob("*.json")):
        for row in cache_rows(path):
            if "corpus_id" not in row or "doc_id" not in row or not isinstance(row.get("markdown"), str):
                continue
            corpus_id = str(row["corpus_id"])
            pages_by_id[corpus_id] = {
                "corpus_id": corpus_id,
                "doc_id": str(row["doc_id"]),
                "page_number_in_doc": row.get("page_number_in_doc"),
                "markdown": row["markdown"],
                "cache_path": str(path),
            }
    return [pages_by_id[key] for key in sorted(pages_by_id, key=lambda item: int(item) if item.isdigit() else item)]


def load_cached_queries(cache_root: Path) -> dict[str, dict[str, Any]]:
    queries: dict[str, dict[str, Any]] = {}
    for path in sorted(cache_root.rglob("*.json")):
        for row in cache_rows(path):
            if "query_id" not in row or not isinstance(row.get("query"), str):
                continue
            query_id = str(row["query_id"])
            queries[query_id] = {"query_id": query_id, "query": row["query"], "cache_path": str(path)}
    return queries


def load_cached_qrels(cache_root: Path) -> list[dict[str, Any]]:
    qrels: list[dict[str, Any]] = []
    for path in sorted(cache_root.rglob("*.json")):
        for row in cache_rows(path):
            if "query_id" not in row or "corpus_id" not in row or "markdown" in row:
                continue
            qrels.append(
                {
                    "query_id": str(row["query_id"]),
                    "corpus_id": str(row["corpus_id"]),
                    "score": row.get("score"),
                    "content_type": row.get("content_type") if isinstance(row.get("content_type"), list) else [],
                    "bounding_boxes": row.get("bounding_boxes") if isinstance(row.get("bounding_boxes"), list) else [],
                    "cache_path": str(path),
                }
            )
    return qrels


def build_exact_index(pages: list[dict[str, Any]]) -> dict[str, Any]:
    postings: dict[str, dict[str, int]] = defaultdict(dict)
    token_counts: dict[str, dict[str, int]] = {}
    page_records: list[dict[str, Any]] = []
    for page in pages:
        corpus_id = str(page["corpus_id"])
        counts = Counter(tokenize(str(page.get("markdown") or "")))
        token_counts[corpus_id] = dict(sorted(counts.items()))
        for token, count in counts.items():
            postings[token][corpus_id] = count
        text = str(page.get("markdown") or "")
        page_records.append(
            {
                "corpus_id": corpus_id,
                "doc_id": page.get("doc_id"),
                "page_number_in_doc": page.get("page_number_in_doc"),
                "markdown_chars": len(text),
                "token_count": sum(counts.values()),
                "cache_path": page.get("cache_path"),
            }
        )
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "retriever": "official_filing_exact_terms",
        "page_count": len(page_records),
        "filing_doc_count": len({str(page.get("doc_id")) for page in page_records}),
        "pages": page_records,
        "token_counts": token_counts,
        "postings": {token: dict(sorted(docs.items())) for token, docs in sorted(postings.items())},
    }


def page_score(query_tokens: list[str], corpus_id: str, index: dict[str, Any]) -> float:
    if not query_tokens:
        return 0.0
    postings = index.get("postings", {})
    page_count = int(index.get("page_count") or 0)
    score = 0.0
    for token in set(query_tokens):
        token_postings = postings.get(token, {})
        tf = int(token_postings.get(corpus_id) or 0)
        if tf <= 0:
            continue
        idf = math.log((page_count + 1) / (len(token_postings) + 1)) + 1.0
        score += idf * (1.0 + math.log(tf))
    return score


def rank_pages(query: str, index: dict[str, Any]) -> list[dict[str, Any]]:
    query_tokens = tokenize(query)
    ranked: list[dict[str, Any]] = []
    for page in index.get("pages", []):
        corpus_id = str(page["corpus_id"])
        score = page_score(query_tokens, corpus_id, index)
        ranked.append(
            {
                "corpus_id": corpus_id,
                "score": round(score, 6),
                "doc_id": page.get("doc_id"),
                "page_number_in_doc": page.get("page_number_in_doc"),
            }
        )
    ranked.sort(key=lambda item: (-item["score"], str(item["corpus_id"])))
    return ranked


def evaluate_gate(
    pages: list[dict[str, Any]],
    queries: dict[str, dict[str, Any]],
    qrels: list[dict[str, Any]],
    index: dict[str, Any],
    recall10_threshold: float = 0.95,
    min_eligible_queries: int = 3,
    min_visual_qrels: int = 1,
) -> dict[str, Any]:
    cached_page_ids = {str(page["corpus_id"]) for page in pages}
    qrels_by_query: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for qrel in qrels:
        qrels_by_query[str(qrel["query_id"])].append(qrel)

    hits = {1: 0, 5: 0, 10: 0}
    reciprocal_ranks: list[float] = []
    results: list[dict[str, Any]] = []
    skipped_missing_cached_gold = 0
    visual_qrel_count = 0
    visual_query_ids: set[str] = set()
    content_type_counts: Counter[str] = Counter()

    for query_id, query_qrels in sorted(qrels_by_query.items(), key=lambda item: int(item[0]) if item[0].isdigit() else item[0]):
        query = queries.get(query_id)
        if not query:
            continue
        cached_gold_qrels = [qrel for qrel in query_qrels if str(qrel.get("corpus_id")) in cached_page_ids]
        if not cached_gold_qrels:
            skipped_missing_cached_gold += 1
            continue
        for qrel in cached_gold_qrels:
            for content_type in qrel.get("content_type") or []:
                content_type_counts[str(content_type)] += 1
            if qrel.get("bounding_boxes"):
                visual_qrel_count += 1
                visual_query_ids.add(query_id)
        ranked = rank_pages(str(query.get("query") or ""), index)
        gold = {str(qrel["corpus_id"]) for qrel in cached_gold_qrels}
        gold_ranks = [idx for idx, item in enumerate(ranked, start=1) if item["corpus_id"] in gold]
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
                "query_id": query_id,
                "query": query.get("query"),
                "gold_corpus_ids": sorted(gold, key=lambda item: int(item) if item.isdigit() else item),
                "gold_best_rank": best_rank,
                "top_pages": ranked[:10],
            }
        )

    eligible = len(results)
    metrics = {
        "page_count": len(pages),
        "filing_doc_count": len({str(page.get("doc_id")) for page in pages}),
        "query_count": len(queries),
        "qrel_count": len(qrels),
        "eligible_query_count": eligible,
        "skipped_missing_cached_gold": skipped_missing_cached_gold,
        "recall_at_1": round(hits[1] / eligible, 6) if eligible else 0.0,
        "recall_at_5": round(hits[5] / eligible, 6) if eligible else 0.0,
        "recall_at_10": round(hits[10] / eligible, 6) if eligible else 0.0,
        "mrr": round(sum(reciprocal_ranks) / eligible, 6) if eligible else 0.0,
        "visual_qrel_count": visual_qrel_count,
        "visual_query_count": len(visual_query_ids),
        "content_type_counts": dict(sorted(content_type_counts.items())),
    }
    pass_conditions = {
        "enough_cached_qrel_queries": eligible >= min_eligible_queries,
        "recall_at_10": metrics["recall_at_10"] >= recall10_threshold,
        "visual_qrels_present": visual_qrel_count >= min_visual_qrels,
    }
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "severity": "pass" if all(pass_conditions.values()) else "fail",
        "retriever": "official_filing_exact_terms",
        "recall10_threshold": recall10_threshold,
        "min_eligible_queries": min_eligible_queries,
        "min_visual_qrels": min_visual_qrels,
        "pass_conditions": pass_conditions,
        "metrics": metrics,
        "results": results,
        "interpretation": (
            "Exact-term retrieval over cached annual-report page markdown is a local official-filing gate; "
            "uncached qrel targets are counted but not evaluated."
        ),
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def write_html(path: Path, report: dict[str, Any], index: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps({"report": report, "index_summary": {k: index.get(k) for k in ["retriever", "page_count", "filing_doc_count"]}}, ensure_ascii=False).replace("</", "<\\/")
    rows = "".join(
        "<tr>"
        f"<td>{escape(str(result.get('query_id')))}</td>"
        f"<td>{escape(str(result.get('gold_best_rank')))}</td>"
        f"<td>{escape(', '.join(result.get('gold_corpus_ids', [])))}</td>"
        f"<td>{escape(', '.join(page['corpus_id'] for page in result.get('top_pages', [])[:3]))}</td>"
        "</tr>"
        for result in report.get("results", [])
    )
    metrics = report["metrics"]
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Official Filing Retrieval Gate</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1040px)/2))}}main{{max-width:1040px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,48px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px}}
.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}
th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}
</style></head><body><header><div>{escape(report['generated_at'])}</div><h1>Official Filing Retrieval Gate</h1><p>Exact-term retrieval over cached annual-report page markdown and ViDoRe qrels.</p></header>
<main><div class="metrics">
<div class="metric"><b>Severity</b><br>{escape(report['severity'])}</div>
<div class="metric"><b>Pages</b><br>{metrics['page_count']}</div>
<div class="metric"><b>Eligible Queries</b><br>{metrics['eligible_query_count']}</div>
<div class="metric"><b>Recall@10</b><br>{metrics['recall_at_10']}</div>
<div class="metric"><b>Visual Qrels</b><br>{metrics['visual_qrel_count']}</div>
</div><section><h2>Query Results</h2><table><thead><tr><th>Query</th><th>Gold Rank</th><th>Gold Corpus</th><th>Top Pages</th></tr></thead><tbody>{rows}</tbody></table></section></main>
<script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, default=Path("reports/dataset-candidate-row-cache"))
    parser.add_argument("--index-json", type=Path, default=Path("data/retrieval/official-filing-exact-index-2026-06-01.json"))
    parser.add_argument("--report-json", type=Path, default=Path("reports/official-filing-retrieval-gate-2026-06-01.json"))
    parser.add_argument("--report-html", type=Path, default=Path("reports/official-filing-retrieval-gate-2026-06-01.html"))
    parser.add_argument("--recall10-threshold", type=float, default=0.95)
    parser.add_argument("--min-eligible-queries", type=int, default=3)
    parser.add_argument("--min-visual-qrels", type=int, default=1)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    pages = load_cached_corpus_pages(args.cache_root)
    queries = load_cached_queries(args.cache_root)
    qrels = load_cached_qrels(args.cache_root)
    index = build_exact_index(pages)
    report = evaluate_gate(
        pages,
        queries,
        qrels,
        index,
        recall10_threshold=args.recall10_threshold,
        min_eligible_queries=args.min_eligible_queries,
        min_visual_qrels=args.min_visual_qrels,
    )
    write_json(args.index_json, index)
    write_json(args.report_json, report)
    write_html(args.report_html, report, index)
    print(json.dumps({"severity": report["severity"], "metrics": report["metrics"]}, indent=2))
    return 0 if report["severity"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
