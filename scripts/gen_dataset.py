#!/usr/bin/env python3
"""Scale the distillation dataset with Claude Opus 4.8.

Generates more finance + finance-dataviz reasoning examples in the SAME format as the seed,
appending to data/generated.jsonl. Then re-run prepare_data.py to fold them into train/valid.

Auth: the Anthropic SDK reads your API key from the environment automatically — set it in
your shell (e.g. via the `varlock` workflow) before running; this script never names it.

Usage:
  python3 scripts/gen_dataset.py --n 300            # ~300 examples, default 5/call
  python3 scripts/gen_dataset.py --n 1000 --per-call 6
"""
import argparse, json, pathlib, re, sys, time

from build_seed import SYSTEM  # reuse the exact system prompt the model is trained against
from costtracker import record  # log every call's tokens + cost to the live cost ledger

MODEL = "claude-opus-4-8"

TOPICS = [
    "Private equity / LBO: returns attribution, debt schedules & covenants, dividend recaps, entry/exit",
    "Fixed income: curve construction, duration/convexity, OAS vs Z-spread, credit spreads, relative value",
    "Derivatives: option Greeks, vol surface/skew, swaps & futures, delta/vega hedging, exotics",
    "Structured finance & securitization: ABS/MBS/CLO tranching, credit enhancement, cash-flow waterfalls, OC/IC tests",
    "Equity research: valuation bridges, EV/EBITDA vs P/E, DCF/WACC nuances, quality of earnings",
    "Financial engineering: replication & no-arbitrage, put-call parity, term-structure models, payoff design",
    "Applied ML in finance: data leakage, purged/embargoed CV, backtest pitfalls, feature & label design, evaluation",
    "Advanced statistics for finance: time-series, cointegration/stationarity, risk models (VaR/ES), Bayesian methods",
    "Portfolio construction: mean-variance instability, Black-Litterman, risk parity, factor models, optimization",
    "Finance-grounded interactive dataviz: D3/Observable narratives (efficient frontiers, yield curves, LBO sensitivity, "
    "attribution waterfalls, scenario surfaces) — enthralling and interactive, always anchored in rigorous analysis",
]

INSTRUCTIONS = """You generate TRAINING EXAMPLES that distill elite financial reasoning and data-visualization
design into an open-weights model. The target is graduate / practitioner level (MD-quality).

Return ONLY a JSON array of objects, each: {"question": ..., "think": ..., "answer": ...}
- "question": a realistic, non-trivial prompt in the given topic (varied difficulty & subtopic).
- "think": a rigorous, quantitative step-by-step chain-of-thought — the REASONING we want to distill.
  Show the actual logic (formulas, decompositions, trade-offs), not a summary.
- "answer": a precise, correct, concise expert answer; include formulas and minimal idiomatic code where useful.

For data-visualization topics, designs must be ENTHRALLING and INTERACTIVE (D3 / Observable Plot / SVG) yet
ALWAYS grounded in robust, enterprise-grade financial analysis — every visual element tied to a real number.

Be accurate above all (this is training signal — errors teach the model wrong things). Vary across subtopics.
No preamble, no markdown code fences around the array — output the raw JSON array only."""


def extract_json(text):
    """Parse a JSON array of example objects, SALVAGING complete objects even if the
    array is truncated (so a hit max_tokens never costs us every example in the call)."""
    start = text.find("[")
    if start == -1:
        return []
    frag = text[start:]
    try:
        return json.loads(frag, strict=False)  # fast path (strict=False tolerates stray control chars)
    except json.JSONDecodeError:
        pass
    # Salvage: walk the fragment, collecting each balanced top-level {...} object.
    objs, depth, obj_start = [], 0, None
    in_str, esc = False, False
    for idx, ch in enumerate(frag):
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            if depth == 0:
                obj_start = idx
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and obj_start is not None:
                try:
                    objs.append(json.loads(frag[obj_start:idx + 1], strict=False))
                except json.JSONDecodeError:
                    pass
                obj_start = None
    return objs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="total examples to generate")
    ap.add_argument("--per-call", type=int, default=3, help="examples requested per API call (keep small so each call finishes cleanly)")
    ap.add_argument("--max-tokens", type=int, default=16000, help="output ceiling per call (streamed)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parents[1] / "data" / "generated.jsonl"))
    ap.add_argument("--boost", action="store_true",
                    help="use the gap-weighted finance topic list (topics_finance_boost.WEIGHTED)")
    ap.add_argument("--hard-cap", type=float, default=0.0,
                    help="absolute USD ceiling on cumulative ledger spend; stop before exceeding it (0=off)")
    args = ap.parse_args()

    if args.boost:
        from topics_finance_boost import WEIGHTED as ACTIVE_TOPICS
    else:
        ACTIVE_TOPICS = TOPICS

    # Hard spend ceiling: read the live ledger before each call; stop before crossing --hard-cap.
    LEDGER = pathlib.Path(__file__).resolve().parents[1] / "cost_ledger.jsonl"
    def ledger_total():
        if not LEDGER.exists():
            return 0.0
        t = 0.0
        for ln in LEDGER.open():
            ln = ln.strip()
            if ln:
                try: t += json.loads(ln).get("cost_usd", 0.0)
                except json.JSONDecodeError: pass
        return t
    WORST_CALL = 0.45  # headroom: refuse a call if within one worst-case call of the cap

    try:
        from anthropic import Anthropic
    except ImportError:
        sys.exit("Install the SDK first:  uv pip install anthropic   (or pip install anthropic)")

    client = Anthropic()  # API key is read from the environment by the SDK
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    written, i, empties = 0, 0, 0
    with out.open("a") as f:
        while written < args.n:
            if args.hard_cap:
                spent = ledger_total()
                if spent + WORST_CALL > args.hard_cap:
                    print(f"HARD CAP: ledger ${spent:.2f} + one call would exceed "
                          f"${args.hard_cap:.2f}; stopping cleanly with {written} new examples.",
                          file=sys.stderr)
                    break
            topic = ACTIVE_TOPICS[i % len(ACTIVE_TOPICS)]
            i += 1
            before = written
            try:
                # Stream long outputs (avoids HTTP timeouts at high max_tokens).
                with client.messages.stream(
                    model=args.model,
                    max_tokens=args.max_tokens,
                    system=[{"type": "text", "text": INSTRUCTIONS, "cache_control": {"type": "ephemeral"}}],
                    messages=[{"role": "user", "content": f"Generate {args.per_call} examples for this topic:\n{topic}"}],
                ) as stream:
                    final = stream.get_final_message()
                record(args.model, final.usage)  # -> cost_ledger.jsonl (watch via cost_monitor.py)
                text = "".join(b.text for b in final.content if getattr(b, "type", None) == "text")
                items = extract_json(text)
                if final.stop_reason == "max_tokens":
                    print(f"note: hit max_tokens; salvaged {len(items)} example(s). "
                          f"Lower --per-call or raise --max-tokens.", file=sys.stderr)
            except Exception as e:  # transient API/rate errors — back off and retry
                print(f"warn: {e}; backing off", file=sys.stderr)
                time.sleep(5)
                continue
            for it in items:
                if not all(k in it for k in ("question", "think", "answer")):
                    continue
                rec = {"messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": str(it["question"]).strip()},
                    {"role": "assistant", "content": f"<think>\n{str(it['think']).strip()}\n</think>\n\n{str(it['answer']).strip()}"},
                ]}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()  # visible on disk immediately + survives a kill (no lost buffer)
                written += 1
            print(f"{written}/{args.n}", flush=True)
            # Failure cap: if several consecutive calls yield 0 usable examples, stop —
            # never loop to --n forever burning money on unparseable output.
            if written == before:
                empties += 1
                if empties >= 5:
                    print(f"ERROR: {empties} consecutive empty calls; stopping to avoid "
                          f"runaway spend (got {written}/{args.n}).", file=sys.stderr)
                    break
            else:
                empties = 0
    print(f"done -> {out}\nNext: python3 scripts/prepare_data.py")


if __name__ == "__main__":
    main()
