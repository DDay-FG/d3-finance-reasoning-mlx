#!/usr/bin/env python3
"""Independent, live, realtime cumulative-cost dashboard for Anthropic API usage.

Run it in its OWN terminal (it's fully decoupled from whatever is spending):
    python3 scripts/cost_monitor.py
    COST_BUDGET=25 python3 scripts/cost_monitor.py     # add an alert bar at $25

It watches cost_ledger.jsonl and refreshes every second: cumulative $, call count,
token breakdown, per-model split, session burn rate, and last call. Stdlib only.
Ctrl-C to exit (prints the final total).
"""
import json
import os
import sys
import time
import datetime
import collections
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
LEDGER = ROOT / "cost_ledger.jsonl"
BUDGET = float(os.environ.get("COST_BUDGET", "0") or 0)
REFRESH = float(os.environ.get("COST_REFRESH", "1") or 1)

C = {"g": "\033[32m", "c": "\033[36m", "y": "\033[33m", "r": "\033[31m",
     "b": "\033[1m", "d": "\033[2m", "m": "\033[35m", "x": "\033[0m"}


def read_rows():
    if not LEDGER.exists():
        return []
    rows = []
    with LEDGER.open() as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def usd(x):
    return f"${x:,.4f}"


def render(rows, started):
    total = sum(r.get("cost_usd", 0) for r in rows)
    calls = len(rows)
    by_model = collections.defaultdict(lambda: [0, 0.0])
    tok = collections.Counter()
    for r in rows:
        m = r.get("model", "?")
        by_model[m][0] += 1
        by_model[m][1] += r.get("cost_usd", 0)
        for k in ("input_tokens", "output_tokens",
                  "cache_creation_input_tokens", "cache_read_input_tokens"):
            tok[k] += r.get(k, 0)
    elapsed = max(1e-9, time.time() - started)
    rate_hr = total / elapsed * 3600

    out = []
    out.append(f"{C['b']}{C['m']}╔══ Anthropic API · Live Cost Tracker ══╗{C['x']}  "
               f"{C['d']}{datetime.datetime.now():%Y-%m-%d %H:%M:%S}{C['x']}")
    out.append(f"  {C['d']}ledger: {LEDGER}{C['x']}")
    out.append("")
    out.append(f"  {C['b']}CUMULATIVE{C['x']}   {C['g']}{C['b']}{usd(total)}{C['x']}"
               f"     {C['d']}calls{C['x']} {calls}"
               f"     {C['d']}session rate{C['x']} {usd(rate_hr)}/hr")
    if BUDGET > 0:
        frac = min(1.0, total / BUDGET) if BUDGET else 0
        pct = total / BUDGET * 100
        col = C['r'] if pct >= 90 else (C['y'] if pct >= 70 else C['g'])
        n = int(frac * 30)
        out.append(f"  {C['d']}budget{C['x']} {usd(BUDGET)}  "
                   f"[{col}{'█' * n}{C['d']}{'░' * (30 - n)}{C['x']}] {col}{pct:0.1f}%{C['x']}"
                   + (f"   {C['r']}{C['b']}⚠ OVER BUDGET{C['x']}" if total > BUDGET else ""))
    out.append("")
    out.append(f"  {C['b']}tokens{C['x']}   "
               f"in {tok['input_tokens']:,}   out {tok['output_tokens']:,}   "
               f"cache-write {tok['cache_creation_input_tokens']:,}   "
               f"cache-read {tok['cache_read_input_tokens']:,}")
    out.append("")
    out.append(f"  {C['b']}by model{C['x']}")
    if by_model:
        for m, (n, cst) in sorted(by_model.items(), key=lambda kv: -kv[1][1]):
            out.append(f"    {C['c']}{m:<36}{C['x']} {n:>6} calls   {usd(cst)}")
    else:
        out.append(f"    {C['d']}(waiting for the first API call…){C['x']}")
    if rows:
        last = rows[-1]
        out.append("")
        out.append(f"  {C['d']}last  {last.get('ts','')}  {last.get('model','')}  "
                   f"{usd(last.get('cost_usd', 0))}  {last.get('note','')}{C['x']}")
    out.append("")
    out.append(f"  {C['d']}refresh {REFRESH:g}s · independent of the generator · Ctrl-C to exit{C['x']}")
    return "\n".join(out)


def main():
    started = time.time()
    try:
        while True:
            sys.stdout.write("\033[2J\033[H")  # clear + home
            sys.stdout.write(render(read_rows(), started) + "\n")
            sys.stdout.flush()
            time.sleep(REFRESH)
    except KeyboardInterrupt:
        rows = read_rows()
        total = sum(r.get("cost_usd", 0) for r in rows)
        print(f"\n{C['b']}Final cumulative cost: {usd(total)}{C['x']} over {len(rows)} calls.")


if __name__ == "__main__":
    main()
