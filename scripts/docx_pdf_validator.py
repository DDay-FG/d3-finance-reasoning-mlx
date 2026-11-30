#!/usr/bin/env python3
"""Deterministic structural checks for Word and PDF deliverables."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Any


def validate_docx(path: Path) -> dict[str, Any]:
    report: dict[str, Any] = {"validator": "docx_pdf_validator", "kind": "docx", "path": str(path), "severity": "fail", "checks": [], "errors": []}
    if not path.exists():
        report["checks"].append({"name": "exists", "passed": False})
        report["errors"].append("file does not exist")
        return report
    report["checks"].append({"name": "exists", "passed": True})
    try:
        with zipfile.ZipFile(path) as zf:
            names = set(zf.namelist())
    except zipfile.BadZipFile:
        report["checks"].append({"name": "zip_container", "passed": False})
        report["errors"].append("docx is not a readable zip container")
        return report
    report["checks"].append({"name": "zip_container", "passed": True})
    for name in ["[Content_Types].xml", "word/document.xml"]:
        passed = name in names
        report["checks"].append({"name": f"has_{name}", "passed": passed})
        if not passed:
            report["errors"].append(f"missing {name}")
    report["severity"] = "pass" if not report["errors"] else "fail"
    return report


def validate_pdf(path: Path) -> dict[str, Any]:
    report: dict[str, Any] = {"validator": "docx_pdf_validator", "kind": "pdf", "path": str(path), "severity": "fail", "checks": [], "errors": []}
    if not path.exists():
        report["checks"].append({"name": "exists", "passed": False})
        report["errors"].append("file does not exist")
        return report
    report["checks"].append({"name": "exists", "passed": True})
    data = path.read_bytes()
    starts_pdf = data.startswith(b"%PDF-")
    has_eof = b"%%EOF" in data[-2048:]
    report["checks"].append({"name": "pdf_header", "passed": starts_pdf})
    report["checks"].append({"name": "pdf_eof", "passed": has_eof})
    if not starts_pdf:
        report["errors"].append("missing PDF header")
    if not has_eof:
        report["errors"].append("missing PDF EOF marker")
    report["byte_count"] = len(data)
    report["severity"] = "pass" if not report["errors"] else "fail"
    return report


def validate_docx_pdf(path: Path | str) -> dict[str, Any]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".docx":
        return validate_docx(path)
    if suffix == ".pdf":
        return validate_pdf(path)
    return {
        "validator": "docx_pdf_validator",
        "path": str(path),
        "severity": "fail",
        "checks": [{"name": "supported_extension", "passed": False}],
        "errors": ["expected .docx or .pdf"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args(argv)
    report = validate_docx_pdf(args.path)
    print(json.dumps(report, indent=2))
    return 0 if report["severity"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
