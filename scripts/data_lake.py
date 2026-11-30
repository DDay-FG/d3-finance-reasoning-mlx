#!/usr/bin/env python3
"""Initialize and audit the local finance-workstation data lake schema."""

from __future__ import annotations

import argparse
from contextlib import closing
from html import escape
import json
import sqlite3
import time
from pathlib import Path
from typing import Any


REQUIRED_TABLES = [
    "source_registry",
    "sec_filings",
    "xbrl_facts",
    "macro_vintages",
    "rates_curves",
    "market_data_pit",
    "trace_fixed_income",
    "portfolio_cases",
    "doc_pages",
    "visualization_tasks",
    "deliverable_tasks",
    "audit_logs",
]

POINT_IN_TIME_COLUMNS = [
    "as_of_date",
    "release_date",
    "available_at",
    "ingested_at",
    "source_revision",
    "source_hash",
]

POINT_IN_TIME_TABLES = [
    "sec_filings",
    "xbrl_facts",
    "macro_vintages",
    "rates_curves",
    "market_data_pit",
    "trace_fixed_income",
    "portfolio_cases",
    "doc_pages",
    "visualization_tasks",
    "deliverable_tasks",
]


def json_dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def pit_columns_sql() -> str:
    return """
    as_of_date TEXT,
    release_date TEXT,
    available_at TEXT,
    ingested_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    source_revision TEXT,
    source_hash TEXT
    """.strip()


SCHEMA_SQL = [
    """
    CREATE TABLE IF NOT EXISTS source_registry (
        source_id TEXT PRIMARY KEY,
        source_type TEXT,
        url TEXT,
        license TEXT,
        hard_status TEXT NOT NULL,
        allowed_modes_json TEXT NOT NULL,
        required_gates_json TEXT NOT NULL,
        commercial_allowed INTEGER,
        acquired_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        source_hash TEXT,
        metadata_json TEXT NOT NULL DEFAULT '{}'
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS sec_filings (
        id INTEGER PRIMARY KEY,
        cik TEXT,
        accession_number TEXT,
        form_type TEXT,
        filing_date TEXT,
        acceptance_timestamp TEXT,
        sections_json TEXT NOT NULL DEFAULT '{{}}',
        tables_json TEXT NOT NULL DEFAULT '{{}}',
        exhibits_json TEXT NOT NULL DEFAULT '{{}}',
        {pit_columns_sql()},
        UNIQUE(cik, accession_number)
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS xbrl_facts (
        id INTEGER PRIMARY KEY,
        entity TEXT,
        taxonomy TEXT,
        concept TEXT,
        value REAL,
        unit TEXT,
        period_start TEXT,
        period_end TEXT,
        filing_accession TEXT,
        restatement_flag INTEGER NOT NULL DEFAULT 0,
        {pit_columns_sql()}
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS macro_vintages (
        id INTEGER PRIMARY KEY,
        series_id TEXT,
        observation_date TEXT,
        vintage_date TEXT,
        realtime_start TEXT,
        realtime_end TEXT,
        value REAL,
        {pit_columns_sql()},
        UNIQUE(series_id, observation_date, vintage_date)
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS rates_curves (
        id INTEGER PRIMARY KEY,
        curve_date TEXT,
        maturity TEXT,
        par_yield REAL,
        real_yield REAL,
        interpolation_method TEXT,
        {pit_columns_sql()},
        UNIQUE(curve_date, maturity, source_hash)
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS market_data_pit (
        id INTEGER PRIMARY KEY,
        symbol TEXT,
        security_id TEXT,
        trade_date TEXT,
        open REAL,
        high REAL,
        low REAL,
        close REAL,
        volume REAL,
        corporate_actions_json TEXT NOT NULL DEFAULT '{{}}',
        adjusted_fields_json TEXT NOT NULL DEFAULT '{{}}',
        vendor TEXT,
        {pit_columns_sql()}
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS trace_fixed_income (
        id INTEGER PRIMARY KEY,
        cusip TEXT,
        security_id TEXT,
        trade_datetime TEXT,
        price REAL,
        yield REAL,
        size REAL,
        side TEXT,
        flags_json TEXT NOT NULL DEFAULT '{{}}',
        license_scope TEXT,
        {pit_columns_sql()}
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS portfolio_cases (
        id INTEGER PRIMARY KEY,
        case_id TEXT UNIQUE,
        holdings_json TEXT NOT NULL,
        constraints_json TEXT NOT NULL DEFAULT '{{}}',
        benchmark TEXT,
        return_window TEXT,
        stress_window TEXT,
        expected_output_json TEXT NOT NULL DEFAULT '{{}}',
        {pit_columns_sql()}
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS doc_pages (
        id INTEGER PRIMARY KEY,
        document_hash TEXT,
        page_number INTEGER,
        image_path TEXT,
        ocr_spans_json TEXT NOT NULL DEFAULT '[]',
        bounding_boxes_json TEXT NOT NULL DEFAULT '[]',
        tables_json TEXT NOT NULL DEFAULT '[]',
        charts_json TEXT NOT NULL DEFAULT '[]',
        layout_json TEXT NOT NULL DEFAULT '{{}}',
        {pit_columns_sql()},
        UNIQUE(document_hash, page_number)
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS visualization_tasks (
        id INTEGER PRIMARY KEY,
        task_id TEXT UNIQUE,
        chart_type TEXT,
        data_schema_json TEXT NOT NULL DEFAULT '{{}}',
        finance_use_case TEXT,
        accepted_answer_json TEXT NOT NULL DEFAULT '{{}}',
        d3_implementation_path TEXT,
        validation_results_json TEXT NOT NULL DEFAULT '{{}}',
        {pit_columns_sql()}
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS deliverable_tasks (
        id INTEGER PRIMARY KEY,
        task_id TEXT UNIQUE,
        artifact_type TEXT,
        prompt TEXT,
        source_bundle_json TEXT NOT NULL DEFAULT '{{}}',
        expected_checks_json TEXT NOT NULL DEFAULT '{{}}',
        rubric_json TEXT NOT NULL DEFAULT '{{}}',
        generated_artifact_path TEXT,
        validation_results_json TEXT NOT NULL DEFAULT '{{}}',
        {pit_columns_sql()}
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS audit_logs (
        id INTEGER PRIMARY KEY,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        model_version TEXT,
        prompt_hash TEXT,
        prompt TEXT,
        retrieved_chunks_json TEXT NOT NULL DEFAULT '[]',
        tool_calls_json TEXT NOT NULL DEFAULT '[]',
        generated_files_json TEXT NOT NULL DEFAULT '[]',
        validation_status TEXT,
        validation_log_json TEXT NOT NULL DEFAULT '{}',
        final_response_hash TEXT,
        metadata_json TEXT NOT NULL DEFAULT '{}'
    )
    """,
]


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def create_schema(conn: sqlite3.Connection) -> None:
    for statement in SCHEMA_SQL:
        conn.execute(statement)
    conn.commit()


def load_registry(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    payload = json.loads(path.read_text())
    return list(payload.get("sources", []))


def import_source_registry(conn: sqlite3.Connection, sources: list[dict[str, Any]]) -> int:
    for source in sources:
        metadata = {
            key: value
            for key, value in source.items()
            if key
            not in {
                "source_id",
                "source_type",
                "url",
                "license",
                "hard_status",
                "allowed_modes",
                "required_gates",
                "commercial_allowed",
                "source_hash",
            }
        }
        conn.execute(
            """
            INSERT OR REPLACE INTO source_registry (
                source_id, source_type, url, license, hard_status, allowed_modes_json,
                required_gates_json, commercial_allowed, source_hash, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                source.get("source_id"),
                source.get("source_type"),
                source.get("url"),
                source.get("license"),
                source.get("hard_status", "unknown"),
                json_dumps(source.get("allowed_modes", {})),
                json_dumps(source.get("required_gates", [])),
                None if "commercial_allowed" not in source else int(bool(source.get("commercial_allowed"))),
                source.get("source_hash"),
                json_dumps(metadata),
            ),
        )
    conn.commit()
    return len(sources)


def table_names(conn: sqlite3.Connection) -> list[str]:
    return sorted(
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        )
    )


def table_columns(conn: sqlite3.Connection, table: str) -> list[str]:
    return [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]


def audit_database(db_path: Path, registry_rows_imported: int = 0) -> dict[str, Any]:
    with closing(sqlite3.connect(db_path)) as conn:
        tables = table_names(conn)
        missing_tables = [table for table in REQUIRED_TABLES if table not in tables]
        pit_missing: dict[str, list[str]] = {}
        for table in POINT_IN_TIME_TABLES:
            columns = set(table_columns(conn, table)) if table in tables else set()
            missing_columns = [column for column in POINT_IN_TIME_COLUMNS if column not in columns]
            if missing_columns:
                pit_missing[table] = missing_columns
        source_registry_rows = conn.execute("SELECT COUNT(*) FROM source_registry").fetchone()[0]

    severity = "fail" if missing_tables or pit_missing else "pass"
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "severity": severity,
        "db": str(db_path),
        "tables": tables,
        "required_tables": REQUIRED_TABLES,
        "missing_tables": missing_tables,
        "point_in_time_tables": POINT_IN_TIME_TABLES,
        "point_in_time_columns": POINT_IN_TIME_COLUMNS,
        "pit_missing_columns": pit_missing,
        "source_registry_rows": source_registry_rows,
        "registry_rows_imported": registry_rows_imported,
    }


def init_database(db_path: Path, registry_path: Path | None = None) -> dict[str, Any]:
    sources = load_registry(registry_path)
    with closing(connect(db_path)) as conn:
        with conn:
            create_schema(conn)
            imported = import_source_registry(conn, sources)
    return audit_database(db_path, registry_rows_imported=imported)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def write_html(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    table_rows = "".join(
        "<tr>"
        f"<td>{escape(table)}</td>"
        f"<td>{'yes' if table in report['tables'] else 'no'}</td>"
        f"<td>{escape(', '.join(report['pit_missing_columns'].get(table, [])) or 'none')}</td>"
        "</tr>"
        for table in report["required_tables"]
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Local Data Lake Foundation</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1100px)/2))}}main{{max-width:1100px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,50px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
section{{margin:16px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(str(report['generated_at']))}</div><h1>Local Data Lake Foundation</h1><p>SQLite schema bootstrap for the local finance workstation data lake, source registry, and point-in-time controls.</p></header>
<main>
<div class="metrics">
<div class="metric"><b>Status</b><br>{escape(report['severity'])}</div>
<div class="metric"><b>Tables</b><br>{len(report['tables'])} present</div>
<div class="metric"><b>Registry Rows</b><br>{report['source_registry_rows']}</div>
<div class="metric"><b>PIT Failures</b><br>{len(report['pit_missing_columns'])}</div>
</div>
<section><h2>Schema Coverage</h2><table><thead><tr><th>Table</th><th>Present</th><th>Missing PIT Columns</th></tr></thead><tbody>{table_rows}</tbody></table></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init")
    init.add_argument("--db", type=Path, default=Path("data/lake/distill_tutor.db"))
    init.add_argument("--registry", type=Path, default=Path("data/governance/source_registry.json"))
    init.add_argument("--report-json", type=Path, default=Path("reports/data-lake-foundation-2026-06-01.json"))
    init.add_argument("--report-html", type=Path, default=Path("reports/data-lake-foundation-2026-06-01.html"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "init":
        report = init_database(args.db, registry_path=args.registry)
        write_json(args.report_json, report)
        write_html(args.report_html, report)
        print(json.dumps({"severity": report["severity"], "db": report["db"], "tables": len(report["tables"]), "source_registry_rows": report["source_registry_rows"]}, indent=2))
        return 0 if report["severity"] == "pass" else 1
    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
