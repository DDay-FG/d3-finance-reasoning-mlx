#!/usr/bin/env python3
"""Merge seed + generated examples, shuffle, split into mlx_lm's train/valid jsonl.

mlx_lm.lora reads a data dir with train.jsonl + valid.jsonl, one JSON object per line
in chat format: {"messages": [{"role": ..., "content": ...}, ...]}.

Run:  python3 scripts/prepare_data.py   ->   data/mlx/{train,valid}.jsonl
"""
import json, pathlib, random

random.seed(7)

def load(p):
    if not p.exists():
        return []
    with p.open() as f:
        return [json.loads(line) for line in f if line.strip()]

def main():
    root = pathlib.Path(__file__).resolve().parents[1]
    rows = (load(root / "data" / "seed.jsonl")              # pillar 1+2: finance + finance-dataviz (hand)
            + load(root / "data" / "seed_extra.jsonl")       # pillar 1+2: more (hand)
            + load(root / "data" / "generated.jsonl")        # pillar 1+2: Opus-4.8 scaled (metered)
            + load(root / "data" / "generated_boost.jsonl")  # pillar 1: finance-plurality booster (metered)
            + load(root / "data" / "charts_facts.jsonl")     # pillar 3: chart-type facts (free)
            + load(root / "data" / "charts_reasoning.jsonl"))  # pillar 3: chart-selection reasoning (metered)
    if not rows:
        raise SystemExit("No data. Run build_seed.py (and/or gen_dataset.py) first.")
    random.shuffle(rows)
    n_valid = max(1, round(len(rows) * 0.1))
    valid, train = rows[:n_valid], rows[n_valid:]
    out = root / "data" / "mlx"
    out.mkdir(parents=True, exist_ok=True)
    for name, split in (("train", train), ("valid", valid)):
        with (out / f"{name}.jsonl").open("w") as f:
            for r in split:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"train={len(train)}  valid={len(valid)}  -> {out}")

if __name__ == "__main__":
    main()
