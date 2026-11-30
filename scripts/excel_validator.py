#!/usr/bin/env python3
"""Deterministic structural checks for spreadsheet deliverables."""

from __future__ import annotations

import argparse
import csv
import json
import zipfile
from pathlib import Path
from typing import Any


def _base_report(path: Path) -> dict[str, Any]:
    return {"validator": "excel_validator", "path": str(path), "severity": "fail", "checks": [], "errors": []}


def _check(report: dict[str, Any], name: str, passed: bool, error: str | None = None) -> None:
    report["checks"].append({"name": name, "passed": passed})
    if not passed and error:
        report["errors"].append(error)


def validate_csv(path: Path | str) -> dict[str, Any]:
    path = Path(path)
    report = _base_report(path)
    if not path.exists():
        _check(report, "exists", False, "file does not exist")
        return report
    _check(report, "exists", True)
    try:
        with path.open(newline="") as f:
            rows = list(csv.reader(f))
    except UnicodeDecodeError as exc:
        _check(report, "readable_csv", False, f"csv decode failed: {exc}")
        return report
    _check(report, "readable_csv", True)
    _check(report, "has_rows", bool(rows), "csv has no rows")
    report["row_count"] = len(rows)
    report["column_count"] = max((len(row) for row in rows), default=0)
    report["severity"] = "pass" if not report["errors"] else "fail"
    return report


def validate_excel(path: Path | str) -> dict[str, Any]:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return validate_csv(path)

    report = _base_report(path)
    if not path.exists():
        _check(report, "exists", False, "file does not exist")
        return report
    _check(report, "exists", True)
    try:
        with zipfile.ZipFile(path) as zf:
            names = set(zf.namelist())
    except zipfile.BadZipFile:
        _check(report, "zip_container", False, "xlsx is not a readable zip container")
        return report

    _check(report, "zip_container", True)
    required = ["[Content_Types].xml", "xl/workbook.xml"]
    for name in required:
        _check(report, f"has_{name}", name in names, f"missing {name}")
    sheets = sorted(name for name in names if name.startswith("xl/worksheets/sheet") and name.endswith(".xml"))
    _check(report, "has_worksheet", bool(sheets), "missing worksheet XML")
    report["sheet_count"] = len(sheets)
    report["severity"] = "pass" if not report["errors"] else "fail"
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args(argv)
    report = validate_excel(args.path)
    print(json.dumps(report, indent=2))
    return 0 if report["severity"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
