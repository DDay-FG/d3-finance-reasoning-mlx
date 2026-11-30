#!/usr/bin/env python3
"""Small local code runner with timeouts for generated artifact checks."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def _command_for(language: str, code: str) -> list[str] | None:
    language = language.lower()
    if language in {"py", "python"}:
        return [sys.executable, "-c", code]
    if language in {"js", "javascript", "node"}:
        node = shutil.which("node")
        return [node, "-e", code] if node else None
    return None


def run_code(code: str, language: str = "python", timeout_sec: float = 5.0) -> dict[str, Any]:
    cmd = _command_for(language, code)
    if not cmd:
        return {
            "validator": "code_sandbox",
            "severity": "fail",
            "language": language,
            "reason": "unsupported_language",
            "stdout": "",
            "stderr": f"unsupported or unavailable language: {language}",
        }
    try:
        completed = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout_sec, check=False)
    except subprocess.TimeoutExpired as exc:
        return {
            "validator": "code_sandbox",
            "severity": "fail",
            "language": language,
            "reason": "timeout",
            "stdout": exc.stdout or "",
            "stderr": exc.stderr or "",
            "timeout_sec": timeout_sec,
        }
    return {
        "validator": "code_sandbox",
        "severity": "pass" if completed.returncode == 0 else "fail",
        "language": language,
        "reason": "ok" if completed.returncode == 0 else "nonzero_exit",
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--language", default="python")
    parser.add_argument("--timeout-sec", type=float, default=5.0)
    args = parser.parse_args(argv)
    report = run_code(args.path.read_text(), language=args.language, timeout_sec=args.timeout_sec)
    report["path"] = str(args.path)
    print(json.dumps(report, indent=2))
    return 0 if report["severity"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
