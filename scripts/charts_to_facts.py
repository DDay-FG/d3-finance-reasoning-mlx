#!/usr/bin/env python3
"""Convert the scraped chart corpus into instruction->answer training pairs. FREE (no API).

For each chart we emit several focused Q&A pairs straight from the site's own prose, so the
model gets reliable factual recall of each chart's strengths, ideal use-cases, when-not-to-use,
data requirements, common mistakes, and alternatives. Pillar 3 (chart-selection mastery).

    python3 scripts/charts_to_facts.py            ->  data/charts_facts.jsonl
"""
import json, pathlib, re

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "charts_corpus.jsonl"
OUT = ROOT / "data" / "charts_facts.jsonl"

SYSTEM = (
    "You are a data-visualization expert. Give precise, practical guidance on choosing and "
    "using chart types: their strengths, ideal use-cases, pitfalls, and alternatives. Be "
    "accurate and concrete."
)

# (heading-substring, question template) — first matching section is used.
QMAP = [
    (["right call", "when to use"],   "When should I use a {name}? What are its strengths and ideal use-cases?"),
    (["wrong call", "when not"],      "When should I NOT use a {name}? What are its weaknesses?"),
    (["what is"],                     "What is a {name} and what is it for?"),
    (["data needs", "what your data"],"What does my data need to look like to use a {name}?"),
    (["mistakes"],                    "What are the common mistakes to avoid with a {name}?"),
    (["related", "alternative"],      "What are good alternatives to a {name}, and when would I switch?"),
    (["design", "craft"],            "What are best-practice design tips for a {name}?"),
    (["accessibility"],               "How do I make a {name} accessible?"),
]


def clean(txt):
    # drop the site's "// 0X — section" rails and collapse whitespace
    txt = re.sub(r"//\s*\d+\s*[—-][^/]*?(?=[A-Z(]|$)", " ", txt)
    txt = txt.replace("&check;", "✓").replace("&times;", "✗")
    return re.sub(r"\s+", " ", txt).strip()


def pair(system, user, answer):
    return {"messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {"role": "assistant", "content": answer},
    ]}


def main():
    if not SRC.exists():
        raise SystemExit("Run scripts/scrape_charts.py first.")
    charts = [json.loads(l) for l in SRC.open() if l.strip()]
    n = 0
    with OUT.open("w") as f:
        for c in charts:
            name = c["slug"].replace("-", " ")
            secs = c.get("sections", {})
            cat = c.get("category", "")
            # category framing pair (helps the model reason by family)
            if cat:
                f.write(json.dumps(pair(
                    SYSTEM,
                    f"What category of visualization is a {name}, and what question does that family answer?",
                    f"A {name} belongs to the **{cat}** family of charts. "
                    + clean(c.get("ld_description", "") or c.get("meta_description", ""))
                )) + "\n"); n += 1
            used = set()
            for keys, q in QMAP:
                for h, body in secs.items():
                    if id(body) in used:
                        continue
                    if any(k in h.lower() for k in keys):
                        ans = clean(body)
                        if len(ans) >= 60:
                            f.write(json.dumps(pair(SYSTEM, q.format(name=name), ans)) + "\n")
                            n += 1
                            used.add(id(body))
                        break
    print(f"wrote {n} fact pairs from {len(charts)} charts -> {OUT}")


if __name__ == "__main__":
    main()
