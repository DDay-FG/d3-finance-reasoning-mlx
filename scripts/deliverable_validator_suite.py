#!/usr/bin/env python3
"""Run local self-checks for deliverable validators and emit audit reports."""

from __future__ import annotations

import argparse
from html import escape
import json
import tempfile
import time
from pathlib import Path
from typing import Any
import zipfile

from scripts import code_sandbox, d3_renderer, docx_pdf_validator, excel_validator, pptx_validator


def _write_zip(path: Path, files: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)


def build_suite_report() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        xlsx = root / "sample.xlsx"
        pptx = root / "sample.pptx"
        docx = root / "sample.docx"
        html = root / "chart.html"
        _write_zip(
            xlsx,
            {
                "[Content_Types].xml": "<Types/>",
                "xl/workbook.xml": "<workbook><sheets><sheet name='Sheet1'/></sheets></workbook>",
                "xl/worksheets/sheet1.xml": "<worksheet><sheetData><row><c><v>1</v></c></row></sheetData></worksheet>",
            },
        )
        _write_zip(
            pptx,
            {
                "[Content_Types].xml": "<Types/>",
                "ppt/presentation.xml": "<presentation/>",
                "ppt/slides/slide1.xml": "<sld><cSld><spTree/></cSld></sld>",
            },
        )
        _write_zip(
            docx,
            {
                "[Content_Types].xml": "<Types/>",
                "word/document.xml": "<document><body><p><r><t>Hello</t></r></p></body></document>",
            },
        )
        html.write_text(
            "<!doctype html><html><body><figure><svg aria-label='sample chart'></svg>"
            "<script>const svg = d3.select('svg'); svg.append('rect');</script></figure></body></html>"
        )
        validators = [
            {"id": "excel_validator", **excel_validator.validate_excel(xlsx)},
            {"id": "pptx_validator", **pptx_validator.validate_pptx(pptx)},
            {"id": "docx_pdf_validator", **docx_pdf_validator.validate_docx_pdf(docx)},
            {"id": "d3_renderer", **d3_renderer.validate_d3_html(html)},
            {"id": "code_sandbox", **code_sandbox.run_code("print('validator-ok')", language="python", timeout_sec=2)},
        ]
    passing = sum(1 for item in validators if item.get("severity") == "pass")
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "severity": "pass" if passing == len(validators) else "fail",
        "metrics": {"validator_count": len(validators), "passing_validators": passing},
        "validators": validators,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def write_html(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    rows = "".join(
        "<tr>"
        f"<td>{escape(item['id'])}</td>"
        f"<td>{escape(item.get('severity', 'unknown'))}</td>"
        f"<td>{escape('; '.join(item.get('errors') or []) or item.get('reason', 'ok'))}</td>"
        "</tr>"
        for item in report["validators"]
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Deliverable Validator Suite</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 960px)/2))}}main{{max-width:960px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,48px);margin:8px 0;letter-spacing:0}}section{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px}}
table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}
</style></head><body><header><div>{escape(report['generated_at'])}</div><h1>Deliverable Validator Suite</h1><p>Local self-checks for deterministic artifact validators.</p></header>
<main><section><table><thead><tr><th>Validator</th><th>Status</th><th>Details</th></tr></thead><tbody>{rows}</tbody></table></section></main>
<script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-json", type=Path, default=Path("reports/deliverable-validators-2026-06-01.json"))
    parser.add_argument("--output-html", type=Path, default=Path("reports/deliverable-validators-2026-06-01.html"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_suite_report()
    write_json(args.output_json, report)
    write_html(args.output_html, report)
    print(json.dumps({"severity": report["severity"], "metrics": report["metrics"]}, indent=2))
    return 0 if report["severity"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
