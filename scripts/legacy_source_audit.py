#!/usr/bin/env python3
"""Audit legacy distill-tutor source labels before v2.1 governed reuse."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from html import escape
import hashlib
import json
import time
from pathlib import Path
from typing import Any

try:
    from scripts import package_dataset
except ImportError:  # pragma: no cover - direct script execution fallback
    import package_dataset  # type: ignore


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


def sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonl_count(path: Path) -> int | None:
    if not path.exists() or not path.is_file():
        return None
    return sum(1 for line in path.read_text().splitlines() if line.strip())


def source_label(row: dict[str, Any]) -> str:
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    return str(row.get("source") or row.get("source_id") or meta.get("source") or meta.get("source_id") or "")


def has_governed_source_id(row: dict[str, Any]) -> bool:
    return bool(row.get("source_id") or (isinstance(row.get("metadata"), dict) and row["metadata"].get("source_id")))


def has_semantic_gate_evidence(row: dict[str, Any]) -> bool:
    if row.get("gate_evidence"):
        return True
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    val = row.get("validation") if isinstance(row.get("validation"), dict) else {}
    evidence = row.get("evidence") if isinstance(row.get("evidence"), dict) else {}
    return bool(meta.get("as_of_date") and val and (row.get("gate_evidence") or evidence or meta.get("benchmark_leakage_checked")))


def normalize_catalog(catalog: list[Any]) -> dict[str, list[dict[str, Any]]]:
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in catalog:
        if isinstance(item, dict):
            entry = {
                "file": str(item.get("file") or item.get("fname") or item.get("path") or ""),
                "label": str(item.get("label") or item.get("source") or ""),
                "pillar": str(item.get("pillar") or ""),
                "method": str(item.get("method") or ""),
            }
        else:
            fname, label, pillar, method = item
            entry = {"file": str(fname), "label": str(label), "pillar": str(pillar), "method": str(method)}
        if entry["label"]:
            by_label[entry["label"]].append(entry)
    return by_label


def default_catalog() -> list[Any]:
    return list(package_dataset.SOURCES)


def audit_rows(rows: list[dict[str, Any]], catalog: list[Any], data_dir: Path) -> dict[str, Any]:
    by_catalog = normalize_catalog(catalog)
    counts = Counter(source_label(row) for row in rows)
    sources: list[dict[str, Any]] = []
    for label, row_count in sorted(counts.items()):
        entries = by_catalog.get(label, [])
        known = bool(entries)
        source_files = [entry["file"] for entry in entries]
        file_details = []
        for entry in entries:
            path = data_dir / entry["file"]
            file_details.append(
                {
                    "file": entry["file"],
                    "exists": path.exists(),
                    "rows": jsonl_count(path),
                    "sha256": sha256_file(path),
                    "pillar": entry["pillar"],
                    "method": entry["method"],
                }
            )
        source_files_exist = known and all(detail["exists"] for detail in file_details)
        source_rows = [row for row in rows if source_label(row) == label]
        governed_ids = sum(1 for row in source_rows if has_governed_source_id(row))
        gate_evidence_rows = sum(1 for row in source_rows if has_semantic_gate_evidence(row))
        blocking: list[str] = []
        if not known:
            blocking.append("not declared in package_dataset.SOURCES")
        if known and not source_files_exist:
            blocking.append("declared source file missing")
        if governed_ids != row_count:
            blocking.append("missing governed source_id")
        if gate_evidence_rows != row_count:
            blocking.append("missing semantic gate evidence")
        eligible = known and source_files_exist and governed_ids == row_count and gate_evidence_rows == row_count
        sources.append(
            {
                "label": label,
                "row_count": row_count,
                "known_to_package": known,
                "source_files": source_files,
                "source_files_exist": source_files_exist,
                "file_details": file_details,
                "governed_source_id_rows": governed_ids,
                "semantic_gate_evidence_rows": gate_evidence_rows,
                "v2_1_eligible": eligible,
                "recommended_status": "train_candidate_reaudit" if eligible else ("legacy_internal_reaudit" if known else "quarantine"),
                "blocking_reasons": blocking,
            }
        )
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "severity": "pass" if all(source["v2_1_eligible"] for source in sources) else "fail",
        "rows": len(rows),
        "source_count": len(sources),
        "sources": sources,
    }


def write_html(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    source_rows = "\n".join(
        "<tr>"
        f"<td>{escape(str(source.get('label', '')))}</td>"
        f"<td>{source.get('row_count', 0)}</td>"
        f"<td>{escape(str(source.get('known_to_package', '')))}</td>"
        f"<td>{escape(str(source.get('source_files_exist', '')))}</td>"
        f"<td>{escape(str(source.get('v2_1_eligible', '')))}</td>"
        f"<td>{escape(str(source.get('recommended_status', '')))}</td>"
        f"<td>{escape(', '.join(source.get('blocking_reasons', [])))}</td>"
        "</tr>"
        for source in report.get("sources", [])
    )
    data = json.dumps(report, ensure_ascii=False, indent=2).replace("</", "<\\/")
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Legacy Source Audit</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1120px)/2))}}main{{max-width:1120px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,50px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;vertical-align:top;text-align:left}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}@media(max-width:760px){{table{{font-size:12px}}}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(str(report.get('generated_at', '')))}</div><h1>Legacy Source Audit</h1><p>Known local provenance is separated from eligibility for governed v2.1 training rows.</p></header>
<main>
<div class="metrics"><div class="metric"><b>Severity</b><br>{escape(str(report.get('severity', '')))}</div><div class="metric"><b>Rows</b><br>{report.get('rows', 0)}</div><div class="metric"><b>Sources</b><br>{report.get('source_count', 0)}</div></div>
<section><h2>Source Labels</h2><table><thead><tr><th>Label</th><th>Rows</th><th>Known</th><th>Files Exist</th><th>v2.1 Eligible</th><th>Status</th><th>Blocking Reasons</th></tr></thead><tbody>{source_rows}</tbody></table></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-html", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = audit_rows(load_jsonl(args.input), default_catalog(), args.data_dir)
    write_json(args.output_json, report)
    if args.output_html:
        write_html(report, args.output_html)
    print(json.dumps({"severity": report["severity"], "rows": report["rows"], "sources": report["source_count"]}, indent=2))
    return 0 if report["severity"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
