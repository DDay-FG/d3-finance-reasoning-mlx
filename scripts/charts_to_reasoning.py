#!/usr/bin/env python3
"""Generate Opus-4.8 *reasoning* examples grounded in the scraped chart corpus. METERED.

For each chart, Opus 4.8 reads the site's real guidance (passed in the prompt) and writes
chart-SELECTION reasoning examples in our <think> format — e.g. a realistic scenario, the
chain-of-thought that weighs this chart vs alternatives, and the recommendation. This teaches
judgement, not just recall, and is grounded so the model doesn't hallucinate chart advice.

Every call is logged to cost_ledger.jsonl via costtracker.record (watch with cost_monitor.py).
Run under varlock so the key is injected safely:

    varlock run -- .venv/bin/python scripts/charts_to_reasoning.py --per-chart 2
    # finance lens (recommended for this project):
    varlock run -- .venv/bin/python scripts/charts_to_reasoning.py --per-chart 2 --finance
"""
import argparse, json, pathlib, re, sys, time

from costtracker import record

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "charts_corpus.jsonl"
OUT = ROOT / "data" / "charts_reasoning.jsonl"
MODEL = "claude-opus-4-8"

SYSTEM = (
    "You are a data-visualization expert and patient tutor. Reason step by step inside "
    "<think>...</think>, weighing the candidate chart against alternatives for the specific "
    "scenario, then give a clear recommendation with concrete guidance. Be accurate; ground "
    "your reasoning in the chart's genuine strengths, use-cases, and limitations."
)

INSTR = """You are given the AUTHORITATIVE reference guidance for ONE chart type. Using ONLY facts
consistent with this guidance, write {k} TRAINING EXAMPLES that teach *chart selection reasoning*.

Each example must be a realistic scenario where someone is choosing how to visualize specific data,
where this chart type ({name}) is the focus of the decision (sometimes the right answer, sometimes
NOT — show the model how to reject it for a better alternative when appropriate).

Return ONLY a JSON array; each object: {{"question": ..., "think": ..., "answer": ...}}
- "question": the scenario + what they want to show (concrete data, audience, medium).
- "think": rigorous chain-of-thought weighing THIS chart vs named alternatives, citing the real
  strengths/limits/data-requirements from the guidance. This is the reasoning we distill.
- "answer": the recommendation + specific, correct how-to (and the better alternative if applicable).
{finance}
Accuracy over flourish — wrong guidance teaches the model wrong things. Output the raw JSON array only.

=== {name} — REFERENCE GUIDANCE ===
{guidance}"""

FINANCE_LINE = ("EVERY scenario must be set in an advanced FINANCE/investing context (markets, "
                "portfolios, deals, risk, fundamentals) so the chart guidance is grounded in real "
                "financial analysis.")


def extract_json(text):
    start = text.find("[")
    if start == -1:
        return []
    frag = text[start:]
    try:
        return json.loads(frag)
    except json.JSONDecodeError:
        pass
    objs, depth, st, in_s, esc = [], 0, None, False, False
    for i, ch in enumerate(frag):
        if esc: esc = False; continue
        if ch == "\\": esc = True; continue
        if ch == '"': in_s = not in_s; continue
        if in_s: continue
        if ch == "{":
            if depth == 0: st = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and st is not None:
                try: objs.append(json.loads(frag[st:i+1]))
                except json.JSONDecodeError: pass
                st = None
    return objs


def guidance_text(chart, budget=6000):
    parts = [f"{h}: {b}" for h, b in chart.get("sections", {}).items()]
    return (chart.get("ld_description", "") + "\n\n" + "\n\n".join(parts))[:budget]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-chart", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--limit", type=int, default=0, help="only first N charts (0=all)")
    ap.add_argument("--finance", action="store_true", help="force a finance context on every scenario")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--hard-cap", type=float, default=0.0,
                    help="absolute USD ceiling on cumulative ledger spend; stop before exceeding it (0=off)")
    args = ap.parse_args()

    if not SRC.exists():
        raise SystemExit("Run scripts/scrape_charts.py first.")
    try:
        from anthropic import Anthropic
    except ImportError:
        sys.exit("Install the SDK first:  uv pip install anthropic")

    charts = [json.loads(l) for l in SRC.open() if l.strip()]
    if args.limit:
        charts = charts[:args.limit]
    done = set()
    if OUT.exists():
        for l in OUT.open():
            try: done.add(json.loads(l).get("_slug"))
            except Exception: pass

    # Hard spend ceiling: read the live ledger total and stop before crossing --hard-cap.
    LEDGER = ROOT / "cost_ledger.jsonl"
    def ledger_total():
        if not LEDGER.exists():
            return 0.0
        t = 0.0
        for l in LEDGER.open():
            l = l.strip()
            if l:
                try: t += json.loads(l).get("cost_usd", 0.0)
                except json.JSONDecodeError: pass
        return t
    # headroom guard: refuse a call if we're within one worst-case call ($0.45) of the cap
    WORST_CALL = 0.45

    client = Anthropic()
    written = 0
    with OUT.open("a") as f:
        for ci, c in enumerate(charts, 1):
            if c["slug"] in done:
                continue
            if args.hard_cap:
                spent = ledger_total()
                if spent + WORST_CALL > args.hard_cap:
                    print(f"HARD CAP: ledger ${spent:.2f} + one call would exceed "
                          f"${args.hard_cap:.2f}; stopping cleanly with {written} new examples.",
                          file=sys.stderr)
                    break
            name = c["slug"].replace("-", " ")
            prompt = INSTR.format(k=args.per_chart, name=name,
                                  finance=(FINANCE_LINE if args.finance else ""),
                                  guidance=guidance_text(c))
            try:
                with client.messages.stream(
                    model=args.model, max_tokens=args.max_tokens,
                    system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
                    messages=[{"role": "user", "content": prompt}],
                ) as stream:
                    final = stream.get_final_message()
                record(args.model, final.usage, note=f"chart:{c['slug']}")
                text = "".join(b.text for b in final.content if getattr(b, "type", None) == "text")
                items = extract_json(text)
            except Exception as e:
                print(f"warn {c['slug']}: {e}; backing off", file=sys.stderr)
                time.sleep(5); continue
            for it in items:
                if not all(k in it for k in ("question", "think", "answer")):
                    continue
                f.write(json.dumps({"_slug": c["slug"], "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": str(it["question"]).strip()},
                    {"role": "assistant", "content": f"<think>\n{str(it['think']).strip()}\n</think>\n\n{str(it['answer']).strip()}"},
                ]}, ensure_ascii=False) + "\n")
                f.flush(); written += 1
            print(f"[{ci}/{len(charts)}] {c['slug']}: +{len(items)} (total {written})")
    print(f"done -> {OUT}  ({written} reasoning examples)")


if __name__ == "__main__":
    main()
