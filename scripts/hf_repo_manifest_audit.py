#!/usr/bin/env python3
"""Clone Hugging Face dataset repos with LFS smudge disabled and audit file manifests."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from scripts.audit_dataset_sources import extract_dataset_links


DATA_EXTENSIONS = {
    ".jsonl",
    ".json",
    ".parquet",
    ".csv",
    ".tsv",
    ".txt",
    ".arrow",
    ".gz",
    ".zip",
    ".zst",
    ".tar",
    ".xml",
}


def safe_repo_dir(repo_id: str) -> str:
    return repo_id.replace("/", "__")


def run(cmd: list[str], cwd: Path | None = None, timeout: int = 600) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, timeout=timeout)


def clone_repo(repo_id: str, target_dir: Path, refresh: bool = False) -> dict[str, Any]:
    target = target_dir / safe_repo_dir(repo_id)
    if target.exists() and refresh:
        shutil.rmtree(target)
    if target.exists():
        return {"status": "exists", "path": str(target), "returncode": 0, "stderr": ""}
    target.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["GIT_LFS_SKIP_SMUDGE"] = "1"
    proc = subprocess.run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            f"https://huggingface.co/datasets/{repo_id}",
            str(target),
        ],
        text=True,
        capture_output=True,
        env=env,
        timeout=900,
    )
    return {
        "status": "cloned" if proc.returncode == 0 else "clone_failed",
        "path": str(target),
        "returncode": proc.returncode,
        "stderr": proc.stderr[-4000:],
        "stdout": proc.stdout[-1000:],
    }


def parse_lfs_pointer(path: Path) -> int | None:
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if len(raw) > 2048 or b"version https://git-lfs.github.com/spec/v1" not in raw[:200]:
        return None
    try:
        text = raw.decode("utf-8", errors="replace")
    except UnicodeDecodeError:
        return None
    for line in text.splitlines():
        if line.startswith("size "):
            try:
                return int(line.split()[1])
            except (IndexError, ValueError):
                return None
    return None


def manifest_files(repo_path: Path) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    for path in sorted(repo_path.rglob("*")):
        if not path.is_file() or ".git" in path.parts:
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        lfs_size = parse_lfs_pointer(path)
        rel = path.relative_to(repo_path).as_posix()
        files.append(
            {
                "path": rel,
                "size_bytes": stat.st_size,
                "extension": path.suffix.lower(),
                "is_lfs_pointer": lfs_size is not None,
                "lfs_size_bytes": lfs_size,
                "is_data_file": path.suffix.lower() in DATA_EXTENSIONS or any(
                    rel.endswith(suffix) for suffix in [".csv.gz", ".jsonl.gz", ".parquet", ".zst"]
                ),
            }
        )
    return files


def summarize_files(files: list[dict[str, Any]]) -> dict[str, Any]:
    extensions: dict[str, int] = {}
    lfs_total = 0
    lfs_count = 0
    working_total = 0
    data_files = 0
    for item in files:
        ext = str(item.get("extension") or Path(str(item.get("path", ""))).suffix.lower() or "")
        extensions[ext] = extensions.get(ext, 0) + 1
        working_total += int(item.get("size_bytes") or 0)
        if item.get("is_lfs_pointer"):
            lfs_count += 1
            lfs_total += int(item.get("lfs_size_bytes") or 0)
        if item.get("is_data_file"):
            data_files += 1
    return {
        "file_count": len(files),
        "data_file_count": data_files,
        "lfs_file_count": lfs_count,
        "working_tree_bytes": working_total,
        "lfs_total_bytes": lfs_total,
        "extensions": dict(sorted(extensions.items(), key=lambda kv: (-kv[1], kv[0]))),
        "largest_lfs_files": sorted(
            [f for f in files if f.get("is_lfs_pointer")],
            key=lambda f: int(f.get("lfs_size_bytes") or 0),
            reverse=True,
        )[:20],
        "sample_data_files": [f for f in files if f.get("is_data_file")][:40],
    }


def audit_repos(html_path: Path, clone_dir: Path, refresh: bool = False, limit: int | None = None) -> dict[str, Any]:
    links = extract_dataset_links(html_path.read_text(errors="replace"))
    if limit is not None:
        links = links[:limit]
    records: list[dict[str, Any]] = []
    for link in links:
        repo_id = link["repo_id"]
        clone = clone_repo(repo_id, clone_dir, refresh=refresh)
        files: list[dict[str, Any]] = []
        summary: dict[str, Any] = {}
        if clone["returncode"] == 0:
            repo_path = Path(clone["path"])
            files = manifest_files(repo_path)
            summary = summarize_files(files)
        records.append(
            {
                "repo_id": repo_id,
                "url": link["url"],
                "clone": clone,
                "summary": summary,
                "files": files[:250],
            }
        )
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "html_path": str(html_path),
        "clone_dir": str(clone_dir),
        "clone_policy": "git clone --depth 1 with GIT_LFS_SKIP_SMUDGE=1; LFS payloads are represented by pointer files until explicitly pulled.",
        "repo_count": len(records),
        "records": records,
    }


def write_html(report: dict[str, Any], path: Path) -> None:
    rows: list[str] = []
    for idx, record in enumerate(report["records"], 1):
        summary = record.get("summary") or {}
        clone = record["clone"]
        rows.append(
            "<tr>"
            f"<td>{idx}</td>"
            f"<td>{record['repo_id']}</td>"
            f"<td>{clone['status']}</td>"
            f"<td>{summary.get('file_count', 0)}</td>"
            f"<td>{summary.get('data_file_count', 0)}</td>"
            f"<td>{summary.get('lfs_file_count', 0)}</td>"
            f"<td>{round((summary.get('lfs_total_bytes', 0) or 0) / (1024**3), 2)}</td>"
            f"<td>{', '.join(list((summary.get('extensions') or {}).keys())[:8])}</td>"
            f"<td>{clone.get('stderr', '')[:300]}</td>"
            "</tr>"
        )
    data = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>HF Dataset Repo Manifest Audit</title>
<style>
body{{margin:0;background:#f6f3ec;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}header{{background:#182638;color:#f8fafc;padding:30px max(24px,calc((100vw - 1180px)/2))}}main{{max-width:1180px;margin:auto;padding:24px}}h1{{font-size:clamp(30px,5vw,54px);margin:8px 0}}section{{background:white;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;vertical-align:top;text-align:left}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}@media(max-width:800px){{table{{font-size:12px}}}}@media(prefers-reduced-motion:reduce){{html{{scroll-behavior:auto}}}}@media print{{section{{box-shadow:none}}}}
</style></head><body><header><div>{report['generated_at']}</div><h1>HF Dataset Repo Manifest Audit</h1><p>{report['clone_policy']}</p></header><main><section><table><thead><tr><th>#</th><th>Repo</th><th>Clone</th><th>Files</th><th>Data Files</th><th>LFS Files</th><th>LFS GiB</th><th>Ext</th><th>Error</th></tr></thead><tbody>{''.join(rows)}</tbody></table></section></main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--html", type=Path, required=True)
    parser.add_argument("--clone-dir", type=Path, default=Path("external/hf_dataset_repos"))
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-html", type=Path, required=True)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    report = audit_repos(args.html, args.clone_dir, refresh=args.refresh, limit=args.limit)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    write_html(report, args.output_html)
    failed = [r["repo_id"] for r in report["records"] if r["clone"]["returncode"] != 0]
    print(json.dumps({"repos": report["repo_count"], "failed": failed, "json": str(args.output_json), "html": str(args.output_html)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
