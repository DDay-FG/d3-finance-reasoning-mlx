#!/usr/bin/env python3
"""Build a local evidence manifest and lexical retrieval recall gate."""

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


EVIDENCE_SPAN_RE = re.compile(
    r"Evidence span\s+([A-Za-z0-9_.:-]+):\s*\n(?P<text>.*?)(?=\n\n(?:Question|Evidence span|Document):|\Z)",
    re.DOTALL,
)
QUESTION_RE = re.compile(r"Question:\s*(.*?)(?=\n\nEvidence span|\Z)", re.DOTALL)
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
    "do",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "show",
    "the",
    "to",
    "use",
    "what",
    "when",
    "which",
    "who",
    "with",
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text().splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        value = json.loads(stripped)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_no} is not a JSON object")
        rows.append(value)
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def row_id(row: dict[str, Any], index: int = 0) -> str:
    return str(row.get("id") or row.get("row_id") or f"row-{index:06d}")


def user_text(row: dict[str, Any]) -> str:
    parts: list[str] = []
    for message in row.get("messages", []):
        if isinstance(message, dict) and message.get("role") == "user" and isinstance(message.get("content"), str):
            parts.append(message["content"])
    return "\n".join(parts)


def source_id(row: dict[str, Any]) -> str:
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    return str(row.get("source_id") or meta.get("source_id") or row.get("source") or "unknown")


def metadata(row: dict[str, Any]) -> dict[str, Any]:
    value = row.get("metadata")
    return value if isinstance(value, dict) else {}


def curriculum(row: dict[str, Any]) -> dict[str, Any]:
    value = row.get("curriculum")
    return value if isinstance(value, dict) else {}


def extract_question(text: str) -> str:
    match = QUESTION_RE.search(text)
    if match:
        return " ".join(match.group(1).split())
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    return first_line


def explicit_supporting_spans(row: dict[str, Any]) -> list[dict[str, str]]:
    evidence = row.get("evidence")
    if not isinstance(evidence, dict):
        return []
    spans = evidence.get("supporting_spans")
    if not isinstance(spans, list):
        return []
    out: list[dict[str, str]] = []
    for span in spans:
        if not isinstance(span, dict):
            continue
        span_id = span.get("span_id")
        text = span.get("text")
        if span_id and isinstance(text, str) and text.strip():
            out.append({"span_id": str(span_id), "text": text.strip()})
    return out


def regex_evidence_spans(text: str) -> list[dict[str, str]]:
    spans: list[dict[str, str]] = []
    for match in EVIDENCE_SPAN_RE.finditer(text):
        span_id = match.group(1)
        span_text = match.group("text").strip()
        if span_text:
            spans.append({"span_id": span_id, "text": span_text})
    return spans


def evidence_spans(row: dict[str, Any]) -> list[dict[str, str]]:
    spans = explicit_supporting_spans(row)
    if spans:
        return spans
    return regex_evidence_spans(user_text(row))


def build_manifest(rows: list[dict[str, Any]], source_path: Path | str) -> dict[str, Any]:
    documents: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    seen_doc_ids: set[str] = set()
    for index, row in enumerate(rows, start=1):
        rid = row_id(row, index)
        text = user_text(row)
        spans = evidence_spans(row)
        if not spans:
            skipped.append({"row_id": rid, "reason": "no evidence span"})
            continue
        gold_ids: list[str] = []
        for span in spans:
            raw_doc_id = span["span_id"]
            doc_id = raw_doc_id if raw_doc_id not in seen_doc_ids else f"{rid}:{raw_doc_id}"
            seen_doc_ids.add(doc_id)
            gold_ids.append(doc_id)
            meta = metadata(row)
            cur = curriculum(row)
            documents.append(
                {
                    "doc_id": doc_id,
                    "row_id": rid,
                    "source_id": source_id(row),
                    "pillar": row.get("pillar") or cur.get("pillar"),
                    "distribution_bucket": cur.get("distribution_bucket"),
                    "as_of_date": meta.get("as_of_date"),
                    "source_hash": meta.get("source_hash"),
                    "text": span["text"],
                }
            )
        queries.append(
            {
                "query_id": rid,
                "row_id": rid,
                "source_id": source_id(row),
                "query_text": extract_question(text),
                "gold_doc_ids": gold_ids,
            }
        )
    by_source = Counter(doc["source_id"] for doc in documents)
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source_path": str(source_path),
        "row_count": len(rows),
        "document_count": len(documents),
        "query_count": len(queries),
        "skipped_rows": skipped,
        "documents_by_source": dict(sorted(by_source.items())),
        "documents": documents,
        "queries": queries,
    }


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text) if token.lower() not in STOPWORDS and len(token) > 1]


def document_frequencies(documents: list[dict[str, Any]]) -> dict[str, int]:
    freqs: dict[str, int] = defaultdict(int)
    for doc in documents:
        for token in set(tokenize(str(doc.get("text") or ""))):
            freqs[token] += 1
    return dict(freqs)


def score_document(query_tokens: list[str], doc_tokens: list[str], dfs: dict[str, int], doc_count: int) -> float:
    if not query_tokens or not doc_tokens:
        return 0.0
    doc_tf = Counter(doc_tokens)
    score = 0.0
    for token in query_tokens:
        if token not in doc_tf:
            continue
        idf = math.log((doc_count + 1) / (dfs.get(token, 0) + 1)) + 1.0
        score += (1.0 + math.log(doc_tf[token])) * idf
    return score


def rank_documents(query_text: str, documents: list[dict[str, Any]], dfs: dict[str, int]) -> list[dict[str, Any]]:
    q_tokens = tokenize(query_text)
    doc_count = len(documents)
    ranked: list[dict[str, Any]] = []
    for doc in documents:
        score = score_document(q_tokens, tokenize(str(doc.get("text") or "")), dfs, doc_count)
        ranked.append({"doc_id": doc["doc_id"], "score": round(score, 6), "source_id": doc.get("source_id")})
    ranked.sort(key=lambda item: (-item["score"], str(item["doc_id"])))
    return ranked


def evaluate_recall(manifest: dict[str, Any], recall10_threshold: float = 0.95) -> dict[str, Any]:
    documents = list(manifest.get("documents", []))
    queries = list(manifest.get("queries", []))
    dfs = document_frequencies(documents)
    results: list[dict[str, Any]] = []
    hits = {1: 0, 5: 0, 10: 0}
    for query in queries:
        ranked = rank_documents(str(query.get("query_text") or ""), documents, dfs)
        gold = {str(doc_id) for doc_id in query.get("gold_doc_ids", [])}
        gold_ranks = [idx for idx, item in enumerate(ranked, start=1) if item["doc_id"] in gold]
        best_rank = min(gold_ranks) if gold_ranks else None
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
    }
    severity = "pass" if query_count and metrics["recall_at_10"] >= recall10_threshold else "fail"
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "severity": severity,
        "retriever": "local_lexical_tfidf",
        "recall10_threshold": recall10_threshold,
        "document_count": len(documents),
        "query_count": query_count,
        "skipped_rows": manifest.get("skipped_rows", []),
        "documents_by_source": manifest.get("documents_by_source", {}),
        "metrics": metrics,
        "results": results,
    }


def write_html(path: Path, report: dict[str, Any], manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"report": report, "manifest_summary": {k: manifest.get(k) for k in ["source_path", "row_count", "document_count", "query_count", "documents_by_source"]}}
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    result_rows = "".join(
        "<tr>"
        f"<td>{escape(str(result.get('query_id')))}</td>"
        f"<td>{escape(str(result.get('source_id')))}</td>"
        f"<td>{escape(str(result.get('gold_best_rank')))}</td>"
        f"<td>{escape(', '.join(doc['doc_id'] for doc in result.get('top_docs', [])[:3]))}</td>"
        "</tr>"
        for result in report.get("results", [])
    )
    source_rows = "".join(
        "<tr>"
        f"<td>{escape(str(source))}</td>"
        f"<td>{count}</td>"
        "</tr>"
        for source, count in sorted(report.get("documents_by_source", {}).items())
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Retrieval Recall Gate</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1120px)/2))}}main{{max-width:1120px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,50px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
section{{margin:16px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(str(report['generated_at']))}</div><h1>Retrieval Recall Gate</h1><p>First local evidence-retrieval gate for governed finance repair rows.</p></header>
<main>
<div class="metrics">
<div class="metric"><b>Status</b><br>{escape(report['severity'])}</div>
<div class="metric"><b>Docs</b><br>{report['document_count']}</div>
<div class="metric"><b>Queries</b><br>{report['query_count']}</div>
<div class="metric"><b>Recall@10</b><br>{report['metrics']['recall_at_10']:.3f}</div>
</div>
<section><h2>Source Coverage</h2><table><thead><tr><th>Source</th><th>Documents</th></tr></thead><tbody>{source_rows}</tbody></table></section>
<section><h2>Query Results</h2><table><thead><tr><th>Query</th><th>Source</th><th>Gold Rank</th><th>Top 3 Docs</th></tr></thead><tbody>{result_rows}</tbody></table></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        action="append",
        default=None,
        help="JSONL rows to index. May be supplied multiple times.",
    )
    parser.add_argument("--manifest-json", type=Path, default=Path("data/retrieval/local-evidence-manifest-2026-06-01.json"))
    parser.add_argument("--report-json", type=Path, default=Path("reports/retrieval-recall-gate-2026-06-01.json"))
    parser.add_argument("--report-html", type=Path, default=Path("reports/retrieval-recall-gate-2026-06-01.html"))
    parser.add_argument("--recall10-threshold", type=float, default=0.95)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    input_paths = args.input or [Path("data/repair_previews/v2_1_hardprompt_candidate_combined_repairs.jsonl")]
    rows = [row for input_path in input_paths for row in load_jsonl(input_path)]
    source_path = str(input_paths[0]) if len(input_paths) == 1 else " + ".join(str(path) for path in input_paths)
    manifest = build_manifest(rows, source_path=source_path)
    report = evaluate_recall(manifest, recall10_threshold=args.recall10_threshold)
    write_json(args.manifest_json, manifest)
    write_json(args.report_json, report)
    write_html(args.report_html, report, manifest)
    print(
        json.dumps(
            {
                "severity": report["severity"],
                "documents": report["document_count"],
                "queries": report["query_count"],
                "recall_at_10": report["metrics"]["recall_at_10"],
                "skipped_rows": len(report["skipped_rows"]),
            },
            indent=2,
        )
    )
    return 0 if report["severity"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
