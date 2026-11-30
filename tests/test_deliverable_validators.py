import json
import tempfile
import unittest
import zipfile
from pathlib import Path


def make_zip(path: Path, files: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)


class DeliverableValidatorTests(unittest.TestCase):
    def test_excel_validator_accepts_minimal_xlsx_and_rejects_corrupt_file(self):
        from scripts import excel_validator

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            good = root / "good.xlsx"
            bad = root / "bad.xlsx"
            make_zip(
                good,
                {
                    "[Content_Types].xml": "<Types/>",
                    "xl/workbook.xml": "<workbook><sheets><sheet name='Sheet1'/></sheets></workbook>",
                    "xl/worksheets/sheet1.xml": "<worksheet><sheetData><row><c><v>1</v></c></row></sheetData></worksheet>",
                },
            )
            bad.write_text("not a zip")

            self.assertEqual(excel_validator.validate_excel(good)["severity"], "pass")
            self.assertEqual(excel_validator.validate_excel(bad)["severity"], "fail")

    def test_pptx_validator_accepts_minimal_pptx_and_requires_slides(self):
        from scripts import pptx_validator

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            good = root / "good.pptx"
            bad = root / "bad.pptx"
            make_zip(
                good,
                {
                    "[Content_Types].xml": "<Types/>",
                    "ppt/presentation.xml": "<presentation/>",
                    "ppt/slides/slide1.xml": "<sld><cSld><spTree/></cSld></sld>",
                },
            )
            make_zip(bad, {"ppt/presentation.xml": "<presentation/>"})

            self.assertEqual(pptx_validator.validate_pptx(good)["severity"], "pass")
            self.assertEqual(pptx_validator.validate_pptx(bad)["severity"], "fail")

    def test_docx_pdf_validator_accepts_docx_and_pdf_and_rejects_bad_pdf(self):
        from scripts import docx_pdf_validator

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            docx = root / "good.docx"
            pdf = root / "good.pdf"
            bad_pdf = root / "bad.pdf"
            make_zip(
                docx,
                {
                    "[Content_Types].xml": "<Types/>",
                    "word/document.xml": "<document><body><p><r><t>Hello</t></r></p></body></document>",
                },
            )
            pdf.write_bytes(b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF\n")
            bad_pdf.write_text("not pdf")

            self.assertEqual(docx_pdf_validator.validate_docx_pdf(docx)["severity"], "pass")
            self.assertEqual(docx_pdf_validator.validate_docx_pdf(pdf)["severity"], "pass")
            self.assertEqual(docx_pdf_validator.validate_docx_pdf(bad_pdf)["severity"], "fail")

    def test_d3_renderer_static_contract_requires_d3_and_render_target(self):
        from scripts import d3_renderer

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            good = root / "chart.html"
            bad = root / "bad.html"
            good.write_text(
                "<!doctype html><html><body><svg aria-label='chart'></svg>"
                "<script>const svg = d3.select('svg'); svg.append('rect');</script></body></html>"
            )
            bad.write_text("<html><body><script>console.log('no chart')</script></body></html>")

            self.assertEqual(d3_renderer.validate_d3_html(good)["severity"], "pass")
            self.assertEqual(d3_renderer.validate_d3_html(bad)["severity"], "fail")

    def test_code_sandbox_runs_python_and_reports_timeout(self):
        from scripts import code_sandbox

        ok = code_sandbox.run_code("print('ok')", language="python", timeout_sec=2)
        timeout = code_sandbox.run_code("while True:\n    pass\n", language="python", timeout_sec=0.1)

        self.assertEqual(ok["severity"], "pass")
        self.assertIn("ok", ok["stdout"])
        self.assertEqual(timeout["severity"], "fail")
        self.assertEqual(timeout["reason"], "timeout")

    def test_validator_suite_writes_json_and_html_report(self):
        from scripts import deliverable_validator_suite

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            report_json = root / "reports/deliverable-validators-2026-06-01.json"
            report_html = root / "reports/deliverable-validators-2026-06-01.html"
            rc = deliverable_validator_suite.main(
                [
                    "--output-json",
                    str(report_json),
                    "--output-html",
                    str(report_html),
                ]
            )

            self.assertEqual(rc, 0)
            payload = json.loads(report_json.read_text())
            self.assertEqual(payload["severity"], "pass")
            self.assertEqual(payload["metrics"]["validator_count"], 5)
            self.assertEqual(payload["metrics"]["passing_validators"], 5)
            self.assertIn("report-data", report_html.read_text())


if __name__ == "__main__":
    unittest.main()
