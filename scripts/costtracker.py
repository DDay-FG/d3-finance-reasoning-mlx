#!/usr/bin/env python3
"""Append-only cost ledger for Anthropic API usage.

Any script that calls the API imports `record()` and logs each call's token usage +
computed USD cost to ../cost_ledger.jsonl. The independent live dashboard
(cost_monitor.py) reads that ledger. Stdlib only — no dependencies.

    from costtracker import record
    resp = client.messages.create(...)
    record(MODEL, resp.usage)          # one line; that's it

Rates come from config/pricing.json (editable; verify against current Anthropic pricing).
Costs account for input, output, cache-write, and cache-read token classes.
"""
import json
import pathlib
import datetime

ROOT = pathlib.Path(__file__).resolve().parents[1]
LEDGER = ROOT / "cost_ledger.jsonl"
PRICING = ROOT / "config" / "pricing.json"


def _load_pricing():
    try:
        return json.loads(PRICING.read_text())
    except Exception:
        return {"models": {}}


def _get(usage, key):
    """Read a token field from an SDK usage object or a plain dict; default 0."""
    if isinstance(usage, dict):
        val = usage.get(key)
    else:
        val = getattr(usage, key, None)
    return int(val or 0)


def cost_of(model, usage, pricing=None, context_1m=False):
    """USD cost for a single call. Rates are per 1,000,000 tokens."""
    p = pricing or _load_pricing()
    models = p.get("models", {})
    rates = models.get(model) or models.get("default")
    if not rates:
        return 0.0
    mult = rates.get("context_1m_multiplier", 1.0) if context_1m else 1.0
    inp = _get(usage, "input_tokens")
    out = _get(usage, "output_tokens")
    cw = _get(usage, "cache_creation_input_tokens")
    cr = _get(usage, "cache_read_input_tokens")
    rate_cw = rates.get("cache_write", rates["input"] * 1.25)
    rate_cr = rates.get("cache_read", rates["input"] * 0.10)
    cost = (inp * rates["input"] + out * rates["output"] + cw * rate_cw + cr * rate_cr)
    return cost * mult / 1_000_000.0


def record(model, usage, *, context_1m=False, note=""):
    """Append one usage record to the ledger; returns the call's cost."""
    c = cost_of(model, usage, context_1m=context_1m)
    rec = {
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "input_tokens": _get(usage, "input_tokens"),
        "output_tokens": _get(usage, "output_tokens"),
        "cache_creation_input_tokens": _get(usage, "cache_creation_input_tokens"),
        "cache_read_input_tokens": _get(usage, "cache_read_input_tokens"),
        "cost_usd": round(c, 6),
        "context_1m": bool(context_1m),
        "note": note,
    }
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
    return c


if __name__ == "__main__":
    # Self-test: log a synthetic call so you can see the monitor light up.
    demo = {"input_tokens": 1200, "output_tokens": 3400,
            "cache_creation_input_tokens": 800, "cache_read_input_tokens": 5000}
    c = record("claude-opus-4-8", demo, note="self-test")
    print(f"logged synthetic call: ${c:.6f} -> {LEDGER}")
