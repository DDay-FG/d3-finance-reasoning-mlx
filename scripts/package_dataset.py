#!/usr/bin/env python3
"""Package the distillation corpus into a versioned, industry-convention dataset release.

Produces a self-contained, immutable release directory following accepted ML-dataset
practice: HuggingFace Dataset Card (README.md + YAML front-matter), Datasheets-for-Datasets
(Gebru et al. 2018), MLCommons Croissant metadata, SHA-256 manifest, stratified
train/validation/test splits, per-record provenance labels, dedup, and a statistics report.

Pure-local, deterministic (seed=7), idempotent, $0 (no API).

    python3 scripts/package_dataset.py --dry-run        # compute + print stats, write nothing
    python3 scripts/package_dataset.py --version v1.0.0  # write the release
"""
import argparse, json, hashlib, pathlib, random, shutil, datetime, statistics as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SEED = 7

# source file -> (provenance label, pillar, generation method)
SOURCES = [
    ("seed.jsonl",            "finance-reasoning-handwritten",      "1-2", "hand-authored (Claude Opus 4.8, human-curated)"),
    ("seed_extra.jsonl",      "finance-reasoning-handwritten",      "1-2", "hand-authored (Claude Opus 4.8, human-curated)"),
    ("generated.jsonl",       "finance-reasoning-synthetic",        "1-2", "Claude Opus 4.8, synthetic"),
    ("generated_boost.jsonl", "finance-reasoning-synthetic-boost",  "1",   "Claude Opus 4.8, synthetic (gap-weighted)"),
    ("charts_facts.jsonl",    "chart-facts",                        "3",   "extracted from visualizing.org (paraphrased)"),
    ("charts_reasoning.jsonl","chart-reasoning-synthetic",          "3",   "Claude Opus 4.8, synthetic (grounded in visualizing.org)"),
]
PILLARS = {
    "1": "Advanced financial reasoning (PE/LBO, fixed income, derivatives, structured finance, "
         "equity research, financial engineering, applied ML, statistics, portfolio construction)",
    "2": "Finance-grounded interactive data visualization (D3 / Observable narratives anchored in analysis)",
    "1-2": "Financial reasoning + finance-grounded data visualization",
    "3": "Chart-selection mastery (strengths, ideal use-cases, and pitfalls of ~177 chart types)",
}


def msg_hash(messages):
    h = hashlib.sha256()
    for m in messages:
        h.update((m.get("role", "") + "\x1f" + m.get("content", "") + "\x1e").encode("utf-8"))
    return h.hexdigest()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_sources():
    records, per_source = [], {}
    for fname, label, pillar, method in SOURCES:
        p = DATA / fname
        n = 0
        if p.exists():
            for ln in p.open():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                msgs = obj.get("messages")
                if not msgs:
                    continue
                records.append({"source": label, "pillar": pillar, "method": method, "messages": msgs})
                n += 1
        per_source[fname] = (label, pillar, method, n)
    return records, per_source


def dedup(records):
    seen, out, dropped = set(), [], 0
    for r in records:
        k = msg_hash(r["messages"])
        if k in seen:
            dropped += 1
            continue
        seen.add(k)
        out.append(r)
    return out, dropped


def stratified_split(records):
    """90/5/5 train/val/test, stratified by source, deterministic."""
    rng = random.Random(SEED)
    by_src = {}
    for r in records:
        by_src.setdefault(r["source"], []).append(r)
    train, val, test = [], [], []
    for src, rows in sorted(by_src.items()):
        rows = rows[:]
        rng.shuffle(rows)
        n = len(rows)
        if n < 3:
            train += rows
            continue
        n_test = max(1, round(n * 0.05))
        n_val = max(1, round(n * 0.05))
        test += rows[:n_test]
        val += rows[n_test:n_test + n_val]
        train += rows[n_test + n_val:]
    rng.shuffle(train); rng.shuffle(val); rng.shuffle(test)
    return train, val, test


def stamp(records, split):
    """Assign stable ids; return list of fully-formed release records."""
    out = []
    for i, r in enumerate(records):
        out.append({
            "id": f"fgfdv-{split}-{i:06d}",
            "source": r["source"],
            "pillar": r["pillar"],
            "messages": r["messages"],
        })
    return out


def char_stats(records):
    lens = []
    for r in records:
        a = next((m["content"] for m in r["messages"] if m["role"] == "assistant"), "")
        lens.append(len(a))
    if not lens:
        return {}
    lens.sort()
    return {
        "assistant_chars_mean": int(st.mean(lens)),
        "assistant_chars_median": int(st.median(lens)),
        "assistant_chars_p10": lens[int(0.10 * (len(lens) - 1))],
        "assistant_chars_p90": lens[int(0.90 * (len(lens) - 1))],
        "assistant_chars_max": lens[-1],
        "est_tokens_total": int(sum(lens) / 4),  # ~4 chars/token (estimate)
    }


def composition(records):
    from collections import Counter
    by_src = Counter(r["source"] for r in records)
    by_pillar = Counter(r["pillar"] for r in records)
    return dict(by_src), dict(by_pillar)


def ledger_summary():
    p = ROOT / "cost_ledger.jsonl"
    if not p.exists():
        return {"calls": 0, "cost_usd": 0.0}
    rows = [json.loads(l) for l in p.open() if l.strip()]
    return {"calls": len(rows), "cost_usd": round(sum(x.get("cost_usd", 0) for x in rows), 4)}


# ---------- writers ----------

def write_jsonl(path, records):
    with path.open("w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def data_card(meta):
    c, s = meta["counts"], meta["stats"]
    src_rows = "\n".join(f"| `{k}` | {v} |" for k, v in sorted(meta["by_source"].items()))
    return f"""---
license: other
language:
- en
task_categories:
- text-generation
tags:
- finance
- financial-reasoning
- data-visualization
- chain-of-thought
- synthetic
- distillation
- mlx
- instruction-tuning
size_categories:
- 1K<n<10K
pretty_name: FG Finance + DataViz Distillation Set
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.jsonl
  - split: validation
    path: data/validation.jsonl
  - split: test
    path: data/test.jsonl
---

# FG Finance + Data-Visualization Distillation Set — {meta['version']}

A chat-format, instruction-tuning dataset that distills **Claude Opus 4.8** reasoning into a
local open-weights model (target: Qwen3.6-27B / MLX). Three pillars:

1. **Advanced financial reasoning** — PE/LBO, fixed income, derivatives, structured finance &
   securitization, equity research, financial engineering, applied ML, statistics, portfolios.
2. **Finance-grounded interactive data visualization** — purposeful D3 / Observable narratives.
3. **Chart-selection mastery** — strengths, ideal use-cases, and pitfalls of ~177 chart types.

- **Records:** {c['total']:,}  (train {c['train']:,} / validation {c['val']:,} / test {c['test']:,})
- **Format:** JSONL, one object per line: `{{"id", "source", "pillar", "messages": [...]}}` (OpenAI chat schema).
- **Splits:** stratified by source, seed={SEED}, ~90/5/5. Exact duplicates removed ({meta['dropped']} dropped).
- **Generated:** {meta['date']}

## Composition (by source)
| source | records |
|---|---|
{src_rows}

## Intended use
Supervised fine-tuning / LoRA distillation of a local assistant specialized in financial
analysis and finance-oriented data visualization. The assistant turns contain explicit
`<think>...</think>` chain-of-thought followed by an answer.

## ⚠️ Limitations & honest disclosures
- **Synthetic & not human-verified.** Most reasoning is model-generated (Claude Opus 4.8). Despite
  accuracy-focused prompting, examples may contain errors. **Do not treat as ground-truth financial
  advice.** Spot-check before relying on any specific figure or method.
- **Chart content** derives from visualizing.org (paraphrased/transformed). See LICENSE.md.
- **Provenance of generation** (token usage + cost per call) is preserved in
  `provenance/cost_ledger.jsonl`. Total generation: {meta['ledger']['calls']} API calls,
  ${meta['ledger']['cost_usd']:.2f}.
- Assistant length (depth proxy): mean {s.get('assistant_chars_mean',0):,} chars,
  median {s.get('assistant_chars_median',0):,}, p90 {s.get('assistant_chars_p90',0):,}.

## Licensing
See `LICENSE.md`. This is **internal/personal** material; review Anthropic's Usage Policies before
any redistribution or use of the synthetic outputs, and visualizing.org's terms for the chart-derived
content. Provided "as is", no warranty.

## Provenance & reproducibility
Generation scripts are snapshotted under `provenance/scripts/`. The scraped chart corpus is in
`provenance/charts_corpus.jsonl`. See `DATASHEET.md` for the full datasheet, `croissant.json` for
MLCommons Croissant metadata, and `MANIFEST.sha256` for integrity hashes.

## How to publish to a registry (optional)
This release is a local, versioned artifact. To push to a real registry:
```sh
# Hugging Face Hub (private):
huggingface-cli upload <user>/fg-finance-dataviz-distill {meta['version']} . --repo-type dataset --private
# or version with DVC against an S3/GCS remote:
dvc add datasets/fg-finance-dataviz-distill/{meta['version']} && dvc push
```
"""


def datasheet(meta):
    c = meta["counts"]
    return f"""# Datasheet — FG Finance + DataViz Distillation Set ({meta['version']})

Following *Datasheets for Datasets* (Gebru et al., 2018).

## Motivation
- **Purpose:** distill structured financial reasoning into a local open-weights model specialized in
  graduate-level financial analysis and finance-grounded data visualization, plus chart-selection
  mastery. Created for personal/internal research use.
- **Created by:** generated via an automated pipeline (see `provenance/scripts/`).

## Composition
- **Instances:** chat-format reasoning examples; each is a (system, user, assistant) turn where the
  assistant contains `<think>` chain-of-thought + answer.
- **Count:** {c['total']:,} after exact-duplicate removal ({meta['dropped']} dropped).
- **Pillars:** {", ".join(sorted(set(p for p in meta['by_pillar'])))} (see README).
- **Splits:** train {c['train']:,} / validation {c['val']:,} / test {c['test']:,}, stratified by source.
- **Labels:** each record carries `source` and `pillar` provenance fields.

## Collection process
- **Financial reasoning & chart reasoning:** synthesized by Claude Opus 4.8 (`claude-opus-4-8`) via the
  Messages API with prompt caching; streamed; salvage-parsed; flushed per example; hard-capped on spend.
- **Chart facts:** extracted and paraphrased from visualizing.org's ~177 chart guides (scraped corpus in
  `provenance/charts_corpus.jsonl`).
- **Hand-authored seed:** a small curated set written to anchor tone/format.

## Preprocessing / cleaning
- Exact-duplicate removal by SHA-256 of message contents.
- Stratified split (seed={SEED}) prevents source leakage across train/val/test.

## Uses
- **Intended:** SFT/LoRA distillation of a local finance+dataviz assistant.
- **Out of scope:** production financial advice; any use assuming the content is human-verified fact.

## Distribution & maintenance
- Local immutable release directory; optional push to HF Hub / DVC remote (see README).
- Versioned (`{meta['version']}`); regenerate via `scripts/package_dataset.py` after dataset changes.

## Ethical & legal
- Synthetic outputs are subject to the generating model's provider terms (Anthropic Usage Policies).
- Chart-derived text is subject to visualizing.org's terms. Review before redistribution.
- No personal data; no PII collected.
"""


def license_text(meta):
    return f"""# LICENSE & USE TERMS — FG Finance + DataViz Distillation Set ({meta['version']})

**Status:** internal / personal research use. Not licensed for public redistribution
without review of the considerations below.

## Components & their considerations
1. **Synthetic reasoning (Claude Opus 4.8 outputs)** — generated content. Use is subject to
   **Anthropic's Usage Policies and Commercial Terms**. Distilling model outputs into another model
   may have contractual implications; review Anthropic's current terms before any external use or
   redistribution. Treat as internal material by default.
2. **Chart-derived facts (visualizing.org)** — paraphrased/transformed from a third-party website.
   Subject to that site's terms and applicable copyright. Do not redistribute the derived text
   without confirming permission.
3. **Hand-authored seed & pipeline code** — authored by the project owner.

## Warranty
Provided **"AS IS", without warranty of any kind**. The content is **synthetic and not
human-verified**; it may contain factual or analytical errors and must not be relied upon as
financial advice.

## Recommendation
Keep this release private/internal. Before any external release, (a) review Anthropic's terms for the
synthetic portion, (b) confirm visualizing.org's terms for the chart portion, and (c) consider a
human expert review pass over a sample for correctness.
"""


def croissant(meta, files):
    """MLCommons Croissant 1.0 metadata (JSON-LD), best-effort."""
    dist = [{
        "@type": "cr:FileObject",
        "@id": f["name"],
        "name": f["name"],
        "contentSize": f"{f['bytes']} B",
        "sha256": f["sha256"],
        "encodingFormat": "application/jsonlines",
    } for f in files]
    return {
        "@context": {
            "@language": "en", "@vocab": "https://schema.org/",
            "cr": "http://mlcommons.org/croissant/",
            "sc": "https://schema.org/", "data": {"@id": "cr:data", "@type": "@json"},
        },
        "@type": "sc:Dataset",
        "conformsTo": "http://mlcommons.org/croissant/1.0",
        "name": "fg-finance-dataviz-distill",
        "version": meta["version"].lstrip("v"),
        "description": "Chat-format distillation set: financial reasoning + finance-grounded data "
                       "visualization + chart-selection mastery. Synthetic (Claude Opus 4.8) + scraped "
                       "(visualizing.org) + hand-authored seed.",
        "datePublished": meta["date"],
        "license": "Internal/personal — see LICENSE.md",
        "keywords": ["finance", "financial-reasoning", "data-visualization", "chain-of-thought",
                     "synthetic", "distillation", "instruction-tuning"],
        "distribution": dist,
        "recordSet": [{
            "@type": "cr:RecordSet", "@id": "examples", "name": "examples",
            "field": [
                {"@type": "cr:Field", "@id": "examples/id", "name": "id", "dataType": "sc:Text"},
                {"@type": "cr:Field", "@id": "examples/source", "name": "source", "dataType": "sc:Text"},
                {"@type": "cr:Field", "@id": "examples/pillar", "name": "pillar", "dataType": "sc:Text"},
                {"@type": "cr:Field", "@id": "examples/messages", "name": "messages", "dataType": "sc:Text"},
            ],
        }],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1.0.0")
    ap.add_argument("--dry-run", action="store_true", help="compute + print stats, write nothing")
    ap.add_argument("--max-chart-facts", type=int, default=0,
                    help="downsample pure chart-facts to this many (0=keep all) to lift finance ratio")
    ap.add_argument("--finance-plurality", action="store_true",
                    help="auto-downsample chart-facts just enough that finance >= chart records")
    args = ap.parse_args()

    raw, per_source = load_sources()
    deduped, dropped = dedup(raw)

    def is_finance(r):
        return r["pillar"] in ("1", "1-2")

    # Auto-plurality: trim ONLY the rote chart-facts until finance records >= chart records.
    if args.finance_plurality:
        fin = sum(1 for r in deduped if is_finance(r))
        chart_reason = sum(1 for r in deduped if r["source"] == "chart-reasoning-synthetic")
        # keep all chart-reasoning; cap facts so (chart_reason + facts_kept) <= fin
        target_facts = max(0, fin - chart_reason)
        args.max_chart_facts = target_facts
        print(f"  finance-plurality: finance={fin}, chart-reasoning={chart_reason} "
              f"-> cap chart-facts at {target_facts}")

    if args.max_chart_facts:
        rng = random.Random(SEED)
        facts = [r for r in deduped if r["source"] == "chart-facts"]
        other = [r for r in deduped if r["source"] != "chart-facts"]
        if len(facts) > args.max_chart_facts:
            rng.shuffle(facts)
            kept = facts[:args.max_chart_facts]
            print(f"  downsampled chart-facts {len(facts)} -> {len(kept)} (lifts finance ratio)")
            deduped = other + kept
    train, val, test = stratified_split(deduped)
    train, val, test = stamp(train, "train"), stamp(val, "validation"), stamp(test, "test")
    all_stamped = train + val + test
    by_source, by_pillar = composition(all_stamped)
    s = char_stats(all_stamped)
    counts = {"total": len(all_stamped), "train": len(train), "val": len(val), "test": len(test)}

    print(f"=== package_dataset {args.version} {'(DRY RUN)' if args.dry_run else ''} ===")
    print(f"  loaded {len(raw)} records; dropped {dropped} exact dupes; kept {len(deduped)}")
    print(f"  splits: train {counts['train']} / val {counts['val']} / test {counts['test']}")
    print(f"  by source: {by_source}")
    print(f"  by pillar: {by_pillar}")
    print(f"  assistant chars: mean {s.get('assistant_chars_mean')} median {s.get('assistant_chars_median')} "
          f"p90 {s.get('assistant_chars_p90')}  (~{s.get('est_tokens_total',0):,} tokens est)")
    for fn, (label, pillar, method, n) in per_source.items():
        print(f"    {fn:24s} {n:5d}  [{label}]")
    if args.dry_run:
        print("  (dry run — nothing written)")
        return

    date = datetime.date.today().isoformat()
    rel = ROOT / "datasets" / "fg-finance-dataviz-distill" / args.version
    (rel / "data").mkdir(parents=True, exist_ok=True)
    (rel / "provenance" / "scripts").mkdir(parents=True, exist_ok=True)

    write_jsonl(rel / "data" / "train.jsonl", train)
    write_jsonl(rel / "data" / "validation.jsonl", val)
    write_jsonl(rel / "data" / "test.jsonl", test)

    # provenance copies
    for fn in ("cost_ledger.jsonl",):
        if (ROOT / fn).exists():
            shutil.copy2(ROOT / fn, rel / "provenance" / fn)
    if (DATA / "charts_corpus.jsonl").exists():
        shutil.copy2(DATA / "charts_corpus.jsonl", rel / "provenance" / "charts_corpus.jsonl")
    for sc in ("gen_dataset.py", "charts_to_reasoning.py", "charts_to_facts.py", "scrape_charts.py",
               "build_seed.py", "seed_extra.py", "topics_finance_boost.py", "prepare_data.py",
               "costtracker.py", "package_dataset.py"):
        if (ROOT / "scripts" / sc).exists():
            shutil.copy2(ROOT / "scripts" / sc, rel / "provenance" / "scripts" / sc)

    # manifest (sha256 over the data files)
    files = []
    for rel_path in ("data/train.jsonl", "data/validation.jsonl", "data/test.jsonl"):
        p = rel / rel_path
        files.append({"name": rel_path, "bytes": p.stat().st_size,
                      "lines": sum(1 for _ in p.open()), "sha256": sha256_file(p)})
    (rel / "MANIFEST.sha256").write_text(
        "\n".join(f"{f['sha256']}  {f['name']}  ({f['lines']} lines, {f['bytes']} B)" for f in files) + "\n")

    meta = {"version": args.version, "date": date, "counts": counts, "dropped": dropped,
            "by_source": by_source, "by_pillar": by_pillar, "stats": s, "ledger": ledger_summary()}

    (rel / "statistics.json").write_text(json.dumps({
        **meta, "per_source_files": {k: v[3] for k, v in per_source.items()}, "files": files,
    }, indent=2))
    (rel / "README.md").write_text(data_card(meta))
    (rel / "DATASHEET.md").write_text(datasheet(meta))
    (rel / "LICENSE.md").write_text(license_text(meta))
    (rel / "croissant.json").write_text(json.dumps(croissant(meta, files), indent=2))
    (rel / "CHANGELOG.md").write_text(
        f"# Changelog\n\n## {args.version} — {date}\n- Initial release. "
        f"{counts['total']} records (train {counts['train']}/val {counts['val']}/test {counts['test']}); "
        f"{dropped} exact dupes removed. Generation: {meta['ledger']['calls']} calls, "
        f"${meta['ledger']['cost_usd']:.2f}.\n")

    print(f"\n  ✓ wrote release -> {rel}")
    for f in files:
        print(f"    {f['name']}: {f['lines']} lines, {f['bytes']:,} B")
    print(f"  ✓ README.md, DATASHEET.md, LICENSE.md, croissant.json, MANIFEST.sha256, statistics.json, CHANGELOG.md")


if __name__ == "__main__":
    main()
