#!/usr/bin/env python3
"""Semantic data-quality gate audit for distill-tutor training rows."""

from __future__ import annotations

import argparse
from datetime import date, datetime
from html import escape
import json
import re
import time
from pathlib import Path
from typing import Any

try:
    from scripts import source_registry
except ImportError:  # pragma: no cover - direct script execution fallback
    import source_registry  # type: ignore


SPAN_REF_RE = re.compile(r"\[\[span:([A-Za-z0-9_.:-]+)\]\]")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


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


def metadata(row: dict[str, Any]) -> dict[str, Any]:
    value = row.get("metadata")
    return value if isinstance(value, dict) else {}


def validation(row: dict[str, Any]) -> dict[str, Any]:
    value = row.get("validation")
    return value if isinstance(value, dict) else {}


def curriculum(row: dict[str, Any]) -> dict[str, Any]:
    value = row.get("curriculum")
    return value if isinstance(value, dict) else {}


def row_id(row: dict[str, Any], index: int) -> str:
    return str(row.get("id") or row.get("row_id") or row.get("uid") or f"row-{index:06d}")


def source_id(row: dict[str, Any]) -> str:
    meta = metadata(row)
    return str(row.get("source_id") or meta.get("source_id") or row.get("source") or "")


def use_mode(row: dict[str, Any], default_mode: str) -> str:
    meta = metadata(row)
    return str(row.get("use_mode") or meta.get("use_mode") or default_mode)


def message_text(row: dict[str, Any], role: str | None = None) -> str:
    parts: list[str] = []
    messages = row.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict):
                continue
            if role is not None and message.get("role") != role:
                continue
            content = message.get("content")
            if isinstance(content, str):
                parts.append(content)
    return "\n".join(parts)


def parse_date(value: Any) -> date | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip().replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(text).date()
    except ValueError:
        try:
            return date.fromisoformat(text[:10])
        except ValueError:
            return None


def has_point_in_time(row: dict[str, Any]) -> bool:
    meta = metadata(row)
    required = ["as_of_date", "release_date", "available_at", "source_hash"]
    if any(not meta.get(key) for key in required):
        return False
    as_of = parse_date(meta.get("as_of_date"))
    release = parse_date(meta.get("release_date"))
    available = parse_date(meta.get("available_at"))
    if not as_of or not release or not available:
        return False
    return release <= as_of and available <= as_of


def has_deterministic_validation(row: dict[str, Any]) -> bool:
    val = validation(row)
    if val.get("deterministic_answer_validated") is True:
        return True
    checks = val.get("deterministic_checks")
    if not isinstance(checks, list) or not checks:
        return False
    return all(isinstance(check, dict) and check.get("passed") is True for check in checks)


def has_benchmark_leakage_clearance(row: dict[str, Any]) -> bool:
    meta = metadata(row)
    return (
        meta.get("benchmark_leakage_checked") is True
        and meta.get("native_benchmark_row") is not True
        and not meta.get("benchmark_row_id")
    )


def has_semantic_quality(row: dict[str, Any]) -> bool:
    val = validation(row)
    quality = row.get("quality") if isinstance(row.get("quality"), dict) else {}
    return val.get("semantic_quality_passed") is True or quality.get("semantic_review_passed") is True


def has_distribution_balance(row: dict[str, Any]) -> bool:
    cur = curriculum(row)
    meta = metadata(row)
    pillar = cur.get("pillar") or row.get("pillar") or meta.get("pillar")
    bucket = cur.get("distribution_bucket") or row.get("distribution_bucket") or meta.get("distribution_bucket")
    return bool(pillar and bucket)


def supporting_spans(row: dict[str, Any]) -> list[dict[str, Any]]:
    evidence = row.get("evidence")
    if not isinstance(evidence, dict):
        return []
    spans = evidence.get("supporting_spans")
    if not isinstance(spans, list):
        return []
    return [span for span in spans if isinstance(span, dict)]


def rough_token_count(text: str) -> int:
    return len(text.split())


def has_evidence_retention(row: dict[str, Any], max_seq_length: int) -> bool:
    spans = supporting_spans(row)
    if not spans:
        return False
    user_text = message_text(row, role="user")
    if rough_token_count(user_text) > max_seq_length:
        return False
    required = [span for span in spans if span.get("required") is True] or spans
    for span in required:
        text = span.get("text")
        if not isinstance(text, str) or not text.strip():
            return False
        if text.strip() not in user_text:
            return False
    return True


def citation_span_ids(row: dict[str, Any]) -> set[str]:
    ids = set(SPAN_REF_RE.findall(message_text(row, role="assistant")))
    citations = row.get("citations")
    if isinstance(citations, list):
        for citation in citations:
            if isinstance(citation, dict):
                candidate = citation.get("span_id") or citation.get("source_span_id") or citation.get("id")
                if candidate:
                    ids.add(str(candidate))
            elif citation:
                ids.add(str(citation))
    return ids


def has_citation_span(row: dict[str, Any]) -> bool:
    span_ids = {str(span.get("span_id")) for span in supporting_spans(row) if span.get("span_id")}
    if not span_ids:
        return False
    return bool(span_ids & citation_span_ids(row))


def has_synthetic_provenance(row: dict[str, Any]) -> bool:
    provenance = metadata(row).get("synthetic_provenance")
    if not isinstance(provenance, dict):
        return False
    return bool(provenance.get("generator") and provenance.get("method") and provenance.get("allowed_for_training") is not False)


def manual_gate_evidence(row: dict[str, Any]) -> set[str]:
    evidence = row.get("gate_evidence")
    if isinstance(evidence, dict):
        return {str(gate) for gate, passed in evidence.items() if passed is True}
    if isinstance(evidence, list):
        return {str(gate) for gate in evidence if gate}
    return set()


def passed_gates_for_row(row: dict[str, Any], max_seq_length: int) -> list[str]:
    checks = {
        "point_in_time": has_point_in_time(row),
        "deterministic_answer_validation": has_deterministic_validation(row),
        "benchmark_leakage": has_benchmark_leakage_clearance(row),
        "semantic_quality": has_semantic_quality(row),
        "distribution_balance": has_distribution_balance(row),
        "evidence_retention_1152": has_evidence_retention(row, max_seq_length),
        "citation_span": has_citation_span(row),
        "synthetic_provenance": has_synthetic_provenance(row),
    }
    gates = {gate for gate, passed in checks.items() if passed}
    gates.update(manual_gate_evidence(row))
    return sorted(gates)


def audit_rows(
    rows: list[dict[str, Any]],
    registry: dict[str, Any],
    default_mode: str = "derived_task",
    max_seq_length: int = 1152,
) -> dict[str, Any]:
    violations: list[dict[str, Any]] = []
    row_results: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        rid = row_id(row, index)
        sid = source_id(row)
        mode = use_mode(row, default_mode)
        passed_gates = passed_gates_for_row(row, max_seq_length)
        gate_report = source_registry.check_training_request(registry, [sid], mode, passed_gates)
        row_violations = []
        for violation in gate_report.get("violations", []):
            enriched = dict(violation)
            enriched["row_id"] = rid
            enriched["source_id"] = sid or enriched.get("source_id", "")
            enriched["mode"] = mode
            row_violations.append(enriched)
        violations.extend(row_violations)
        row_results.append(
            {
                "id": rid,
                "source_id": sid,
                "mode": mode,
                "passed_gates": passed_gates,
                "severity": "fail" if row_violations else "pass",
            }
        )
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "severity": "fail" if violations else "pass",
        "rows": len(rows),
        "mode": default_mode,
        "max_seq_length": max_seq_length,
        "row_results": row_results,
        "violations": violations,
    }


def write_html(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = "".join(
        "<tr>"
        f"<td>{escape(str(row.get('id', '')))}</td>"
        f"<td>{escape(str(row.get('source_id', '')))}</td>"
        f"<td>{escape(str(row.get('mode', '')))}</td>"
        f"<td>{escape(str(row.get('severity', '')))}</td>"
        f"<td>{escape(', '.join(row.get('passed_gates', [])))}</td>"
        "</tr>"
        for row in report.get("row_results", [])
    )
    violations = "".join(
        "<tr>"
        f"<td>{escape(str(v.get('row_id', '')))}</td>"
        f"<td>{escape(str(v.get('source_id', '')))}</td>"
        f"<td>{escape(str(v.get('mode', '')))}</td>"
        f"<td>{escape(str(v.get('reason', '')))}</td>"
        "</tr>"
        for v in report.get("violations", [])
    )
    data = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Semantic Gate Audit</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#152235;color:#f8fafc;padding:28px max(24px,calc((100vw - 1120px)/2))}}main{{max-width:1120px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,50px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;vertical-align:top;text-align:left}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}code{{background:#edf1f5;padding:1px 4px;border-radius:4px}}@media(max-width:760px){{table{{font-size:12px}}}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(str(report.get('generated_at', '')))}</div><h1>Semantic Gate Audit</h1><p>Fail-closed audit for source status, training mode, and per-row semantic evidence.</p></header>
<main>
<div class="metrics"><div class="metric"><b>Severity</b><br>{escape(str(report.get('severity', '')))}</div><div class="metric"><b>Rows</b><br>{report.get('rows', 0)}</div><div class="metric"><b>Mode</b><br>{escape(str(report.get('mode', '')))}</div><div class="metric"><b>Max sequence</b><br>{report.get('max_seq_length', '')}</div></div>
<section><h2>Violations</h2><table><thead><tr><th>Row</th><th>Source</th><th>Mode</th><th>Reason</th></tr></thead><tbody>{violations or '<tr><td colspan="4">None</td></tr>'}</tbody></table></section>
<section><h2>Rows</h2><table><thead><tr><th>Row</th><th>Source</th><th>Mode</th><th>Severity</th><th>Passed Gates</th></tr></thead><tbody>{rows}</tbody></table></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="JSONL rows to audit")
    parser.add_argument("--registry", type=Path, required=True, help="source registry JSON")
    parser.add_argument("--mode", default="derived_task", help="default use mode for rows that do not declare one")
    parser.add_argument("--max-seq-length", type=int, default=1152)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-html", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = audit_rows(load_jsonl(args.input), load_json(args.registry), args.mode, args.max_seq_length)
    write_json(args.output_json, report)
    if args.output_html:
        write_html(report, args.output_html)
    print(json.dumps({"severity": report["severity"], "rows": report["rows"], "violations": len(report["violations"])}, indent=2))
    return 0 if report["severity"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
