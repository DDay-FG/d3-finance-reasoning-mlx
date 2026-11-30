#!/usr/bin/env python3
"""Deterministic structural checks for PowerPoint deliverables."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Any


def validate_pptx(path: Path | str) -> dict[str, Any]:
    path = Path(path)
    report: dict[str, Any] = {"validator": "pptx_validator", "path": str(path), "severity": "fail", "checks": [], "errors": []}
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
        report["errors"].append("pptx is not a readable zip container")
        return report

    report["checks"].append({"name": "zip_container", "passed": True})
    for name in ["[Content_Types].xml", "ppt/presentation.xml"]:
        passed = name in names
        report["checks"].append({"name": f"has_{name}", "passed": passed})
        if not passed:
            report["errors"].append(f"missing {name}")
    slides = sorted(name for name in names if name.startswith("ppt/slides/slide") and name.endswith(".xml"))
    report["checks"].append({"name": "has_slide", "passed": bool(slides)})
    if not slides:
        report["errors"].append("missing slide XML")
    report["slide_count"] = len(slides)
    report["severity"] = "pass" if not report["errors"] else "fail"
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args(argv)
    report = validate_pptx(args.path)
    print(json.dumps(report, indent=2))
    return 0 if report["severity"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
