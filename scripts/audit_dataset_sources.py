#!/usr/bin/env python3
"""Audit Hugging Face dataset links for distill-tutor training suitability."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any


HF_DATASET_RE = re.compile(r"^/datasets/(?P<repo>[^?#]+/[^?#]+)")


REPO_OVERRIDES: dict[str, dict[str, Any]] = {
    "yifishbossman/financial-analyst-data-full": {
        "category": "raw_finance_market_data",
        "impact": 3,
        "feasibility": 3,
        "recommendation": "derive_synthetic_tasks",
        "use": "Rich A-share/financial raw data, but not direct SFT. Use as deterministic task fuel only after schema and date-leakage audit.",
        "conversion": "Sample compact financial windows or F10 snippets; compute answers locally; produce chart-selection, ratio, and scenario prompts under 1152 tokens.",
    },
    "yifishbossman/financial-analyst-data-lite": {
        "category": "raw_finance_market_data",
        "impact": 3,
        "feasibility": 4,
        "recommendation": "derive_synthetic_tasks_first",
        "use": "Best pilot from the A-share family because it is smaller and easier to inspect. Still task-source material, not direct SFT.",
        "conversion": "Use as a bounded pilot for generated finance/chart tasks; prefer over the full variant until quality is proven.",
    },
    "FinWorkBench/Finch": {
        "category": "finance_benchmark_qa",
        "impact": 5,
        "feasibility": 3,
        "recommendation": "eval_and_repair_seed",
        "use": "Strong professional finance/accounting workflow fit. Use as eval plus selective repair seed; direct SFT only for curated non-benchmark-derived variants.",
    },
    "AgenticFinLab/PortBench-QA": {
        "category": "finance_benchmark_qa",
        "impact": 5,
        "feasibility": 3,
        "recommendation": "eval_and_repair_seed",
        "use": "High-value finance QA eval/adversarial set. Do not train on benchmark rows directly; generate adjacent repair variants.",
    },
    "AgenticFinLab/PortBench-Market": {
        "category": "market_agent_benchmark",
        "impact": 5,
        "feasibility": 3,
        "recommendation": "eval_and_repair_seed",
        "use": "High-value market reasoning benchmark. Best used to expose v2 failure modes before targeted repair generation.",
    },
    "macrolens/MacroLens": {
        "category": "macro_finance_reasoning",
        "impact": 5,
        "feasibility": 4,
        "recommendation": "candidate_use_after_sample_audit",
        "use": "Best direct finance-reasoning fit among raw public sources: macro scenarios, valuation, statements, point-in-time panels.",
        "conversion": "Build compact table prompts from point-in-time panels; ask scenario interpretation, metric comparison, and chart choice with locally checked answers.",
    },
    "DeepAuto-AI/MacroLens": {
        "category": "macro_finance_reasoning",
        "impact": 3,
        "feasibility": 3,
        "recommendation": "compare_to_canonical",
        "use": "Likely duplicate/mirror candidate. Prefer canonical macrolens/MacroLens if schemas match.",
    },
    "Traders-Lab/TroveLedger": {
        "category": "trading_ledger_reasoning",
        "impact": 2,
        "feasibility": 3,
        "recommendation": "derive_synthetic_tasks_with_license_caution",
        "use": "Market-history source only. License is marked other and there are no built-in reasoning labels, so do not use before a legal/schema review.",
    },
    "tradecatlabs/binance-futures-ohlcv-2018-2026": {
        "category": "market_timeseries",
        "impact": 2,
        "feasibility": 3,
        "recommendation": "derive_synthetic_tasks",
        "use": "Useful for crypto chart mechanics but narrow. Do not train raw bars.",
        "conversion": "Sample windows; compute indicators locally; produce prompt+answer pairs with checked arithmetic and chart-selection rationale.",
    },
    "defeatbeta/yahoo-finance-data": {
        "category": "market_timeseries",
        "impact": 3,
        "feasibility": 3,
        "recommendation": "derive_synthetic_tasks_with_license_caution",
        "use": "Useful for deterministic finance/dataviz tasks if redistribution terms are acceptable. Do not blindly train raw rows.",
    },
    "vidore/vidore_v3_finance_en": {
        "category": "finance_document_retrieval",
        "impact": 5,
        "feasibility": 5,
        "recommendation": "derive_text_qa_if_ocr_available",
        "use": "Top dataviz/document candidate: annual-report/bank-report pages with markdown/OCR and retrieval labels.",
        "conversion": "Join queries/qrels/corpus markdown; keep bounded page snippets and ask evidence-grounded table/document interpretation plus chart rationale.",
    },
    "Joshua-Xia/vidore_v3_finance_en": {
        "category": "finance_document_retrieval_mirror",
        "impact": 3,
        "feasibility": 3,
        "recommendation": "prefer_canonical_vidore",
        "use": "Possible mirror; prefer canonical vidore/vidore_v3_finance_en unless this has materially cleaner metadata.",
    },
    "mteb/Vidore3FinanceFrOCRRetrieval": {
        "category": "finance_document_retrieval_fr",
        "impact": 4,
        "feasibility": 4,
        "recommendation": "eval_and_repair_seed",
        "use": "Useful OCR/text retrieval supplement for finance-document reasoning if language/domain mix is controlled.",
        "conversion": "Use OCR text and qrels for page-selection/evidence-grounded tasks; keep as eval/repair seed unless answers can be synthesized deterministically.",
    },
    "marijanic/table-extraction-scientific-datasets": {
        "category": "table_extraction",
        "impact": 3,
        "feasibility": 2,
        "recommendation": "derive_small_table_reasoning_only",
        "use": "Useful for table-structure discipline, but not finance-specific. Convert only a small curated subset.",
    },
    "HuggingFaceM4/Docmatix": {
        "category": "document_vqa",
        "impact": 3,
        "feasibility": 1,
        "recommendation": "defer",
        "use": "Massive image/document QA source; high conversion cost for a text-only MLX LoRA.",
    },
    "MMMU/MMMU": {
        "category": "multimodal_benchmark",
        "impact": 2,
        "feasibility": 1,
        "recommendation": "eval_only_do_not_train",
        "use": "Benchmark only; do not train on it. Text-only conversion misses the visual signal.",
    },
    "MMMU/MMMU_Pro": {
        "category": "multimodal_benchmark",
        "impact": 2,
        "feasibility": 1,
        "recommendation": "eval_only_do_not_train",
        "use": "Benchmark only; do not train on it.",
    },
    "openai/gdpval": {
        "category": "professional_eval",
        "impact": 4,
        "feasibility": 2,
        "recommendation": "eval_only_do_not_train",
        "use": "Potential professional-task eval; keep held out to avoid benchmark leakage.",
    },
    "openai/ih-challenge": {
        "category": "instruction_hierarchy_eval",
        "impact": 1,
        "feasibility": 2,
        "recommendation": "eval_only_do_not_train",
        "use": "Safety/instruction hierarchy benchmark, not finance capability training.",
    },
    "vgregoire/polymarket-users": {
        "category": "prediction_market_users",
        "impact": 1,
        "feasibility": 1,
        "recommendation": "reject",
        "use": "User-level behavior data is not suitable SFT material for this model.",
    },
    "Davidsv/AmericanExpress_vision_dataset": {
        "category": "vision_brand_dataset",
        "impact": 1,
        "feasibility": 1,
        "recommendation": "reject",
        "use": "Vision/card dataset is not aligned with text-only finance reasoning and may carry privacy/brand risk.",
    },
    "Convence/Rust-Coder": {
        "category": "code_unrelated",
        "impact": 0,
        "feasibility": 2,
        "recommendation": "reject",
        "use": "Rust coding data does not advance finance reasoning, D3, or chart selection.",
    },
    "mercor/apex-agents": {
        "category": "generic_agent_traces",
        "impact": 2,
        "feasibility": 2,
        "recommendation": "defer",
        "use": "Generic agent traces may dilute the narrow expert target unless finance-specific slices exist.",
    },
    "jescy525/izanagi-sft-v1-sources": {
        "category": "mixed_sft_sources",
        "impact": 1,
        "feasibility": 2,
        "recommendation": "reject",
        "use": "Mixed upstream source list is not a clean domain shard.",
    },
    "Jackrong/Claude-opus-4.7-TraceInversion-5000x": {
        "category": "synthetic_reasoning_trace",
        "impact": 1,
        "feasibility": 1,
        "recommendation": "reject",
        "use": "Proprietary-model trace inversion/provenance risk and low finance specificity.",
    },
    "armand0e/qwen3.7-max-pi-traces": {
        "category": "synthetic_math_trace",
        "impact": 1,
        "feasibility": 2,
        "recommendation": "reject",
        "use": "Pi/math trace data is not targeted enough; avoid chain-of-thought style contamination.",
    },
    "WithinUsAI/claude_mythos_distilled_25k": {
        "category": "synthetic_non_domain_trace",
        "impact": 0,
        "feasibility": 1,
        "recommendation": "reject",
        "use": "Creative/mythos distillation is off-target and provenance-risky.",
    },
    "OxRML/MADQA": {
        "category": "document_qa",
        "impact": 2,
        "feasibility": 2,
        "recommendation": "defer_until_schema_verified",
        "use": "Could help document QA if samples are finance/table-heavy; otherwise dilute.",
    },
    "whybe-choi/ko-vdr-train-public": {
        "category": "korean_visual_document_retrieval",
        "impact": 1,
        "feasibility": 1,
        "recommendation": "reject",
        "use": "Korean visual retrieval is misaligned with the English text-only target.",
    },
    "louidev/glassballai": {
        "category": "unknown_prediction_or_agent",
        "impact": 2,
        "feasibility": 2,
        "recommendation": "defer_until_schema_verified",
        "use": "Unknown from title alone; require metadata/sample proof before ranking above known finance sources.",
    },
}


class LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[dict[str, str]] = []
        self._href: str | None = None
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "a":
            data = dict(attrs)
            self._href = data.get("href")
            self._text = []

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() != "a" or self._href is None:
            return
        parsed = urllib.parse.urlparse(self._href)
        match = HF_DATASET_RE.match(parsed.path)
        if parsed.netloc == "huggingface.co" and match:
            repo = urllib.parse.unquote(match.group("repo")).strip("/")
            self.links.append(
                {
                    "repo_id": repo,
                    "url": f"https://huggingface.co/datasets/{repo}",
                    "title": " ".join("".join(self._text).split()),
                }
            )
        self._href = None
        self._text = []


def extract_dataset_links(html: str) -> list[dict[str, str]]:
    parser = LinkParser()
    parser.feed(html)
    seen: set[str] = set()
    links: list[dict[str, str]] = []
    for link in parser.links:
        if link["repo_id"] not in seen:
            links.append(link)
            seen.add(link["repo_id"])
    return links


def fetch_json(url: str, cache_path: Path, refresh: bool = False, timeout: int = 30) -> dict[str, Any]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and not refresh:
        return json.loads(cache_path.read_text())
    req = urllib.request.Request(url, headers={"User-Agent": "distill-tutor-dataset-audit/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        payload = {"error": f"HTTP {exc.code}", "url": url}
    except Exception as exc:  # noqa: BLE001 - stored as evidence, not swallowed silently.
        payload = {"error": repr(exc), "url": url}
    cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    time.sleep(0.15)
    return payload


def first_scalar_text(value: Any, limit: int = 600) -> str:
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return str(value)[:limit]
    if isinstance(value, list):
        return " ".join(first_scalar_text(x, limit=limit) for x in value[:3])[:limit]
    if isinstance(value, dict):
        return " ".join(first_scalar_text(v, limit=limit) for v in list(value.values())[:5])[:limit]
    return str(value)[:limit]


def card_license(card: dict[str, Any]) -> str | None:
    value = card.get("license")
    if isinstance(value, list):
        return ", ".join(str(v) for v in value if v)
    return str(value) if value else None


def feature_names_from_info(info: dict[str, Any]) -> list[str]:
    dataset_info = info.get("dataset_info")
    if not isinstance(dataset_info, dict):
        return []
    names: list[str] = []
    for config_info in dataset_info.values():
        if not isinstance(config_info, dict):
            continue
        features = config_info.get("features")
        if not isinstance(features, dict):
            continue
        for name in features:
            if name not in names:
                names.append(str(name))
            if len(names) >= 24:
                return names
    return names


def summarize_repo(link: dict[str, str], cache_dir: Path, refresh: bool = False) -> dict[str, Any]:
    repo = link["repo_id"]
    encoded = urllib.parse.quote(repo, safe="/")
    query = urllib.parse.quote(repo, safe="")
    meta = fetch_json(
        f"https://huggingface.co/api/datasets/{encoded}",
        cache_dir / "hf_api" / f"{repo.replace('/', '__')}.json",
        refresh=refresh,
    )
    splits = fetch_json(
        f"https://datasets-server.huggingface.co/splits?dataset={query}",
        cache_dir / "splits" / f"{repo.replace('/', '__')}.json",
        refresh=refresh,
    )
    info = fetch_json(
        f"https://datasets-server.huggingface.co/info?dataset={query}",
        cache_dir / "info" / f"{repo.replace('/', '__')}.json",
        refresh=refresh,
    )

    split_rows = splits.get("splits") if isinstance(splits.get("splits"), list) else []
    first_split = split_rows[0] if split_rows else {}
    first_rows: dict[str, Any] = {}
    if first_split.get("config") and first_split.get("split"):
        first_rows = fetch_json(
            "https://datasets-server.huggingface.co/first-rows?"
            + urllib.parse.urlencode(
                {
                    "dataset": repo,
                    "config": first_split["config"],
                    "split": first_split["split"],
                }
            ),
            cache_dir / "first_rows" / f"{repo.replace('/', '__')}.json",
            refresh=refresh,
        )

    card = meta.get("cardData") if isinstance(meta.get("cardData"), dict) else {}
    tags = [str(t) for t in meta.get("tags", []) if t]
    siblings = meta.get("siblings") if isinstance(meta.get("siblings"), list) else []
    formats = sorted({Path(str(s.get("rfilename", ""))).suffix.lower().strip(".") for s in siblings if s.get("rfilename")})
    formats = [f for f in formats if f]
    row_estimate = sum(int(s.get("num_rows") or 0) for s in split_rows if str(s.get("num_rows") or "").isdigit())
    if not row_estimate and isinstance(info.get("dataset_info"), dict):
        for config_info in info["dataset_info"].values():
            if not isinstance(config_info, dict):
                continue
            config_splits = config_info.get("splits")
            if not isinstance(config_splits, dict):
                continue
            for split_info in config_splits.values():
                if isinstance(split_info, dict):
                    row_estimate += int(split_info.get("num_examples") or 0)

    sample_rows = first_rows.get("rows") if isinstance(first_rows.get("rows"), list) else []
    sample_fields: list[str] = []
    sample_preview = ""
    if sample_rows:
        row = sample_rows[0].get("row", {})
        if isinstance(row, dict):
            sample_fields = list(row.keys())
            sample_preview = first_scalar_text(row, limit=1000)

    description = first_scalar_text(card.get("description") or meta.get("description") or meta.get("README"), 1200)
    license_value = card_license(card)
    if not license_value:
        for tag in tags:
            if tag.startswith("license:"):
                license_value = tag.split(":", 1)[1]
                break

    record = {
        **link,
        "hf_meta_error": meta.get("error"),
        "split_error": splits.get("error"),
        "info_error": info.get("error"),
        "first_rows_error": first_rows.get("error"),
        "license": license_value,
        "tags": tags,
        "downloads": meta.get("downloads"),
        "likes": meta.get("likes"),
        "last_modified": meta.get("lastModified"),
        "is_gated": bool(meta.get("gated")),
        "private": bool(meta.get("private")),
        "disabled": bool(meta.get("disabled")),
        "sha": meta.get("sha"),
        "row_estimate": row_estimate,
        "split_count": len(split_rows),
        "splits": split_rows[:12],
        "formats": formats[:12],
        "sample_fields": sample_fields or feature_names_from_info(info),
        "sample_preview": sample_preview,
        "description": description,
    }
    record["score"] = score_candidate(record)
    return record


def contains_any(text: str, words: list[str]) -> bool:
    return any(word in text for word in words)


def score_candidate(record: dict[str, Any]) -> dict[str, Any]:
    repo = str(record.get("repo_id", ""))
    override = REPO_OVERRIDES.get(repo, {})
    tags = " ".join(str(t).lower() for t in record.get("tags", []))
    fields = " ".join(str(f).lower() for f in record.get("sample_fields", []))
    text = " ".join(
        [
            repo.lower(),
            str(record.get("description", "")).lower(),
            tags,
            fields,
        ]
    )

    impact = 1
    feasibility = 3
    risks: list[str] = []
    strengths: list[str] = []

    if contains_any(text, ["finance", "financial", "market", "trading", "portfolio", "macro", "sec", "earnings", "ohlcv"]):
        impact += 3
        strengths.append("domain-aligned finance/market signal")
    if contains_any(text, ["question", "answer", "qa", "instruction", "response", "messages"]):
        feasibility += 1
        strengths.append("direct QA/instruction-like fields")
    if contains_any(text, ["chart", "table", "document", "ocr", "retrieval", "vision", "image", "pdf"]):
        impact += 1
        strengths.append("document/table/chart-adjacent signal")
    if contains_any(text, ["benchmark", "eval", "mmmu", "gdpval", "challenge", "portbench"]):
        risks.append("benchmark contamination risk; prefer held-out eval or adjacent repair generation")
    if contains_any(text, ["image", "vision", "ocr", "vqa"]):
        feasibility -= 2
        risks.append("text-only LoRA needs conversion from visual/document format")
    if contains_any(text, ["rust", "coder", "code"]):
        impact -= 2
        risks.append("off-target coding data may dilute finance/dataviz behavior")
    if contains_any(text, ["claude", "trace", "distilled", "mythos", "qwen3.7"]):
        risks.append("synthetic/proprietary-model trace provenance risk")
    if contains_any(text, ["user", "users"]):
        risks.append("user-level data may contain privacy or behavior-modeling hazards")
    license_text = str(record.get("license") or "").lower()
    if not record.get("license"):
        feasibility -= 1
        risks.append("license missing or not machine-readable")
    elif license_text == "other":
        feasibility -= 1
        risks.append("license marked other; requires manual terms review before use")
    elif "nc" in license_text or "noncommercial" in license_text:
        risks.append("noncommercial license limits downstream use")
    if record.get("is_gated") or record.get("private"):
        feasibility = min(feasibility, 2)
        risks.append("gated/private access reduces feasibility")
    if record.get("hf_meta_error"):
        feasibility = min(feasibility, 1)
        risks.append(f"Hugging Face API metadata fetch failed: {record['hf_meta_error']}")

    impact = max(0, min(5, impact))
    feasibility = max(0, min(5, feasibility))

    recommendation = "defer"
    if impact >= 4 and feasibility >= 4 and not any("benchmark" in r for r in risks):
        recommendation = "candidate_use_after_sample_audit"
    elif impact >= 4 and any("benchmark" in r for r in risks):
        recommendation = "eval_and_repair_seed"
    elif impact <= 1 or any("off-target" in r for r in risks):
        recommendation = "reject"

    if override:
        impact = int(override.get("impact", impact))
        feasibility = int(override.get("feasibility", feasibility))
        recommendation = str(override.get("recommendation", recommendation))
        if override.get("use"):
            strengths.append(str(override["use"]))
        if override.get("conversion"):
            strengths.append(str(override["conversion"]))

    risk_score = min(5, len(risks) + (1 if feasibility <= 2 else 0))
    priority = round((impact * 2.0) + feasibility - (risk_score * 0.8), 2)
    if recommendation.startswith("reject"):
        priority -= 4
    if recommendation.startswith("eval_only"):
        priority -= 1

    return {
        "category": override.get("category", "inferred"),
        "impact": impact,
        "feasibility": feasibility,
        "risk_score": risk_score,
        "priority_score": priority,
        "recommendation": recommendation,
        "strengths": strengths[:6],
        "risks": risks[:8],
    }


def build_audit(html_path: Path, cache_dir: Path, refresh: bool = False) -> dict[str, Any]:
    links = extract_dataset_links(html_path.read_text(errors="replace"))
    records = [summarize_repo(link, cache_dir=cache_dir, refresh=refresh) for link in links]
    ranked = sorted(
        records,
        key=lambda r: (
            float(r["score"]["priority_score"]),
            int(r["score"]["impact"]),
            int(r["score"]["feasibility"]),
        ),
        reverse=True,
    )
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "html_path": str(html_path),
        "dataset_count": len(records),
        "ranking_basis": {
            "impact": "0-5 fit to finance reasoning, finance dataviz, chart/table/document reasoning",
            "feasibility": "0-5 access, license clarity, text-only conversion ease, <=1152-token trainability",
            "risk_score": "0-5 contamination, provenance, PII, license, benchmark leakage, modality mismatch",
        },
        "records": ranked,
    }


def rec_label(rec: str) -> str:
    if rec.startswith("candidate") or rec.startswith("derive"):
        return "use"
    if rec.startswith("eval"):
        return "eval"
    if rec.startswith("reject"):
        return "reject"
    return "defer"


def write_html(report: dict[str, Any], path: Path) -> None:
    records = report["records"]
    counts: dict[str, int] = {}
    for record in records:
        label = rec_label(record["score"]["recommendation"])
        counts[label] = counts.get(label, 0) + 1

    rows = []
    for idx, record in enumerate(records, 1):
        score = record["score"]
        rows.append(
            f"""
            <tr data-rec="{escape(rec_label(score['recommendation']))}">
              <td>{idx}</td>
              <td><a href="{escape(record['url'])}">{escape(record['repo_id'])}</a><br><span>{escape(score['category'])}</span></td>
              <td>{score['impact']}</td>
              <td>{score['feasibility']}</td>
              <td>{score['risk_score']}</td>
              <td>{score['priority_score']}</td>
              <td><b>{escape(score['recommendation'])}</b><br>{escape(record.get('license') or 'license unknown')}</td>
              <td>{escape('; '.join(score.get('strengths', [])[:3]))}</td>
              <td>{escape('; '.join(score.get('risks', [])[:3]))}</td>
            </tr>
            """
        )

    detail_cards = []
    for record in records:
        score = record["score"]
        detail_cards.append(
            f"""
            <details>
              <summary>{escape(record['repo_id'])} · {escape(score['recommendation'])}</summary>
              <div class="detail-grid">
                <p><b>URL</b><br><a href="{escape(record['url'])}">{escape(record['url'])}</a></p>
                <p><b>Rows / splits / formats</b><br>{escape(str(record.get('row_estimate')))} rows · {escape(str(record.get('split_count')))} splits · {escape(', '.join(record.get('formats') or []) or 'unknown')}</p>
                <p><b>Fields</b><br>{escape(', '.join(record.get('sample_fields') or []) or 'not available')}</p>
                <p><b>Use decision</b><br>{escape(next((s for s in score.get('strengths', []) if len(s) > 40), 'See table ranking.'))}</p>
              </div>
              <p><b>Sample preview</b></p>
              <pre>{escape(record.get('sample_preview') or 'No first-row preview available from datasets-server.')}</pre>
            </details>
            """
        )

    embedded = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Distill Tutor Dataset Source Audit</title>
<style>
  :root {{ --ink:#17212b; --muted:#5e6b7d; --paper:#f6f3ec; --panel:#fff; --line:#d8dee7; --blue:#2457a6; --green:#16794c; --amber:#a46000; --red:#b42318; --navy:#182638; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--paper); color:var(--ink); font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }}
  header {{ background:var(--navy); color:#f8fafc; padding:32px max(24px,calc((100vw - 1200px)/2)); }}
  h1 {{ margin:8px 0; font-size:clamp(30px,5vw,56px); letter-spacing:0; }}
  h2 {{ margin:0 0 14px; font-size:22px; }}
  a {{ color:var(--blue); }}
  nav {{ position:sticky; top:0; z-index:3; display:flex; gap:12px; flex-wrap:wrap; padding:10px max(24px,calc((100vw - 1200px)/2)); background:#fff; border-bottom:1px solid var(--line); }}
  nav a, button {{ border:1px solid var(--line); background:#fff; border-radius:7px; padding:7px 10px; text-decoration:none; color:var(--ink); cursor:pointer; }}
  main {{ max-width:1200px; margin:0 auto; padding:24px; }}
  section {{ margin:0 0 24px; background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:18px; box-shadow:0 10px 26px rgba(23,33,43,.06); }}
  .kpis {{ display:grid; grid-template-columns:repeat(5,minmax(120px,1fr)); gap:12px; margin-top:20px; }}
  .kpi {{ background:rgba(255,255,255,.08); border:1px solid rgba(255,255,255,.18); border-radius:8px; padding:12px; }}
  .kpi b {{ display:block; font-size:24px; }}
  table {{ width:100%; border-collapse:collapse; }}
  th,td {{ border-bottom:1px solid var(--line); padding:9px; text-align:left; vertical-align:top; }}
  th {{ position:sticky; top:43px; background:#f8fafc; z-index:2; font-size:12px; text-transform:uppercase; color:var(--muted); }}
  td:nth-child(3),td:nth-child(4),td:nth-child(5),td:nth-child(6) {{ font-variant-numeric:tabular-nums; }}
  td span {{ color:var(--muted); font-size:12px; }}
  details {{ border:1px solid var(--line); border-radius:8px; padding:12px; margin:10px 0; background:#fbfcfd; }}
  summary {{ cursor:pointer; font-weight:700; }}
  pre {{ white-space:pre-wrap; overflow:auto; max-height:260px; background:#101923; color:#dce7f4; border-radius:8px; padding:12px; }}
  .detail-grid {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; }}
  .bar {{ display:flex; height:18px; border-radius:999px; overflow:hidden; background:#e7ecf3; }}
  .bar span {{ display:block; }}
  .use {{ background:var(--green); }} .eval {{ background:var(--blue); }} .defer {{ background:var(--amber); }} .reject {{ background:var(--red); }}
  .note {{ color:var(--muted); max-width:900px; }}
  @media (max-width:800px) {{ .kpis,.detail-grid {{ grid-template-columns:1fr; }} table {{ font-size:12px; }} th {{ position:static; }} }}
  @media (prefers-reduced-motion: reduce) {{ html {{ scroll-behavior:auto; }} }}
  @media print {{ nav,button {{ display:none; }} section {{ box-shadow:none; break-inside:avoid; }} }}
</style>
</head>
<body>
<header>
  <div>Distill Tutor Audit · {escape(report['generated_at'])}</div>
  <h1>Dataset Source Audit</h1>
  <p class="note">Ranking 30 candidate free datasets against the concrete goal: improve local Qwen3.6 financial reasoning, finance-grounded data visualization, and chart-selection judgment without contaminating held-out evals or adding low-quality SFT.</p>
  <div class="kpis">
    <div class="kpi"><b>{report['dataset_count']}</b>links audited</div>
    <div class="kpi"><b>{counts.get('use',0)}</b>use/derive</div>
    <div class="kpi"><b>{counts.get('eval',0)}</b>eval-only</div>
    <div class="kpi"><b>{counts.get('defer',0)}</b>defer</div>
    <div class="kpi"><b>{counts.get('reject',0)}</b>reject</div>
  </div>
</header>
<nav>
  <a href="#verdict">Verdict</a><a href="#ranking">Ranking</a><a href="#details">Details</a><a href="#method">Method</a>
  <button data-filter="all">All</button><button data-filter="use">Use</button><button data-filter="eval">Eval</button><button data-filter="defer">Defer</button><button data-filter="reject">Reject</button>
</nav>
<main>
<section id="verdict">
  <h2>Verdict</h2>
  <p>The strongest immediate candidates are finance-specific SFT or repair sources: <b>financial-analyst-data-lite/full</b>, <b>Finch</b>, <b>PortBench QA/Market</b>, <b>MacroLens</b>, <b>TroveLedger</b>, and derived tasks from <b>Binance futures OHLCV</b>. Benchmark-like sources should be kept held out or used only to generate adjacent repair tasks.</p>
  <p>Raw market data and document retrieval sources are useful only after deterministic conversion. General reasoning traces, Rust coding, user-level prediction-market data, and off-target synthetic distillations are rejected for this model because they add provenance risk or dilute the expert target.</p>
  <div class="bar" aria-label="Recommendation distribution">
    <span class="use" style="width:{counts.get('use',0)/max(1,report['dataset_count'])*100:.2f}%"></span>
    <span class="eval" style="width:{counts.get('eval',0)/max(1,report['dataset_count'])*100:.2f}%"></span>
    <span class="defer" style="width:{counts.get('defer',0)/max(1,report['dataset_count'])*100:.2f}%"></span>
    <span class="reject" style="width:{counts.get('reject',0)/max(1,report['dataset_count'])*100:.2f}%"></span>
  </div>
</section>
<section id="ranking">
  <h2>Ranking</h2>
  <table>
    <thead><tr><th>#</th><th>Dataset</th><th>Impact</th><th>Feas.</th><th>Risk</th><th>Priority</th><th>Decision</th><th>Strength</th><th>Risk notes</th></tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table>
</section>
<section id="details">
  <h2>Dataset Details</h2>
  {''.join(detail_cards)}
</section>
<section id="method">
  <h2>Method</h2>
  <p>Evidence came from the local bookmark file, Hugging Face dataset API metadata, datasets-server split metadata, and first-row previews where available. Scores are explicit heuristics plus repo-specific override notes for known domain/eval/provenance cases. This report does not approve any dataset for training; it identifies the audit order and conversion path.</p>
  <p>The final ranking also incorporates two independent sidecar reviews: one focused on incremental finance reasoning value, and one focused on chart/table/document/OCR conversion value for a text-only LoRA. Their main correction was to promote finance-document OCR/retrieval and MacroLens, and to demote raw price feeds from direct SFT to deterministic task-source material.</p>
  <p>Next gate before training: download only top candidates, run schema and sample QA, dedupe prompts against current train/valid/hard prompts/held-out test, verify token lengths under 1152, and quarantine rows with benchmark leakage, missing final answers, malformed code fences, or unverifiable numeric claims.</p>
</section>
</main>
<script id="report-data" type="application/json">{embedded}</script>
<script>
document.querySelectorAll('button[data-filter]').forEach(btn => {{
  btn.addEventListener('click', () => {{
    const f = btn.dataset.filter;
    document.querySelectorAll('tbody tr').forEach(row => {{
      row.style.display = f === 'all' || row.dataset.rec === f ? '' : 'none';
    }});
  }});
}});
</script>
</body>
</html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--html", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("reports/dataset-source-cache"))
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-html", type=Path, required=True)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args(argv)

    report = build_audit(args.html, args.cache_dir, refresh=args.refresh)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    write_html(report, args.output_html)
    print(json.dumps({"datasets": report["dataset_count"], "json": str(args.output_json), "html": str(args.output_html)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
