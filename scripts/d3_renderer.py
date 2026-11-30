#!/usr/bin/env python3
"""Static render-contract checks for D3/HTML chart artifacts."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def validate_d3_html(path: Path | str) -> dict[str, Any]:
    path = Path(path)
    report: dict[str, Any] = {"validator": "d3_renderer", "path": str(path), "severity": "fail", "checks": [], "errors": []}
    if not path.exists():
        report["checks"].append({"name": "exists", "passed": False})
        report["errors"].append("file does not exist")
        return report
    report["checks"].append({"name": "exists", "passed": True})
    text = path.read_text(errors="replace")
    lower = text.lower()
    checks = {
        "has_render_target": bool(re.search(r"<(svg|canvas)\b|data-chart-root\b|role=['\"]img['\"]", lower)),
        "uses_d3": "d3." in text or "d3js.org" in lower or "from \"d3\"" in text or "from 'd3'" in text,
        "has_accessible_name": any(token in lower for token in ["aria-label", "<title", "<figcaption", "aria-labelledby"]),
    }
    errors = {
        "has_render_target": "missing svg/canvas/chart render target",
        "uses_d3": "missing D3 reference or D3 API usage",
        "has_accessible_name": "missing accessible chart name",
    }
    for name, passed in checks.items():
        report["checks"].append({"name": name, "passed": passed})
        if not passed:
            report["errors"].append(errors[name])
    report["severity"] = "pass" if not report["errors"] else "fail"
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args(argv)
    report = validate_d3_html(args.path)
    print(json.dumps(report, indent=2))
    return 0 if report["severity"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
