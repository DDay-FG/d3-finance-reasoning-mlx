#!/usr/bin/env python3
"""Scrape visualizing.org's 180 chart-type pages into a structured corpus.

FREE (no API). Pulls the sitemap, fetches each chart page (server-rendered HTML),
and extracts: title, category, level, summary, JSON-LD description, and the prose under
each section heading (When right/wrong, data needs, mistakes, vs-other-charts, design,
accessibility, etc.). Writes one JSON object per chart to data/charts_corpus.jsonl.

Polite: small delay between requests, retries, resumable (skips already-scraped slugs).

    python3 scripts/scrape_charts.py                 # all charts
    python3 scripts/scrape_charts.py --limit 5       # quick test
"""
import argparse, json, pathlib, re, sys, time, urllib.request, urllib.error

BASE = "https://www.visualizing.org"
SITEMAP = f"{BASE}/sitemap.xml"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Safari/605.1"
ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "charts_corpus.jsonl"

# Section headings we care about (matched case-insensitively, substring).
WANTED = [
    "what is", "when a", "right call", "wrong call", "when to use", "when not",
    "what your data", "data needs", "parts of", "step-by-step", "how to build",
    "where you", "used", "types of", "vs other", "vs ", "orientation",
    "grouped vs", "mistakes", "accessibility", "design", "craft",
    "related", "alternative", "faq", "frequently asked", "strength", "weak",
]


def fetch(url, tries=3):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read().decode("utf-8", "ignore")
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
            if k == tries - 1:
                print(f"  fail {url}: {e}", file=sys.stderr)
                return ""
            time.sleep(2 * (k + 1))
    return ""


def chart_slugs():
    xml = fetch(SITEMAP)
    locs = re.findall(r"<loc>([^<]+)</loc>", xml)
    slugs = []
    for u in locs:
        path = u.rstrip("/").rsplit("/", 1)[-1]
        if path and path != "visualizing.org" and u.rstrip("/") != BASE:
            slugs.append(path)
    return slugs


def clean(html):
    html = re.sub(r"<script.*?</script>", "", html, flags=re.S)
    html = re.sub(r"<style.*?</style>", "", html, flags=re.S)
    return html


def meta(html, name=None, prop=None):
    if name:
        m = re.search(rf'<meta[^>]+name="{name}"[^>]+content="([^"]*)"', html)
    else:
        m = re.search(rf'<meta[^>]+property="{prop}"[^>]+content="([^"]*)"', html)
    return (m.group(1).strip() if m else "")


def ldjson(html):
    m = re.search(r'<script type="application/ld\+json">(.*?)</script>', html, re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return {}


def strip_tags(s):
    s = re.sub(r"<[^>]+>", " ", s)
    s = (s.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
           .replace("&#39;", "'").replace("&quot;", '"').replace("&nbsp;", " "))
    return re.sub(r"\s+", " ", s).strip()


def sections(html):
    """Split body by h2/h3 headings; return {heading: text} for headings we want."""
    body = clean(html)
    # tokens: (heading_text, following_html_until_next_heading)
    parts = re.split(r"(<h[23][^>]*>.*?</h[23]>)", body, flags=re.S)
    out, cur = {}, None
    for chunk in parts:
        h = re.match(r"<h[23][^>]*>(.*?)</h[23]>", chunk, flags=re.S)
        if h:
            cur = strip_tags(h.group(1))
        elif cur:
            txt = strip_tags(chunk)
            if len(txt) > 40 and any(w in cur.lower() for w in WANTED):
                out[cur] = (out.get(cur, "") + " " + txt).strip()[:4000]
            cur = None
    return out


def breadcrumb_category(html):
    # "Home / Chart Types / Comparison / Bar chart"
    m = re.search(r"Chart Types\s*/?\s*([A-Za-z &-]+?)\s*/", strip_tags(html))
    return m.group(1).strip() if m else ""


def scrape_one(slug):
    html = fetch(f"{BASE}/{slug}")
    if not html or "visualizing.org" not in html:
        return None
    ld = ldjson(html)
    desc = ""
    if isinstance(ld, dict):
        graph = ld.get("@graph", [ld])
        for node in graph:
            if isinstance(node, dict) and node.get("description"):
                desc = node["description"]; break
    secs = sections(html)
    return {
        "slug": slug,
        "url": f"{BASE}/{slug}",
        "title": (re.search(r"<title>([^<|]+)", html) or [None, slug]).__getitem__(1).strip()
                 if re.search(r"<title>([^<|]+)", html) else slug,
        "meta_description": meta(html, name="description"),
        "ld_description": desc,
        "category": breadcrumb_category(html),
        "sections": secs,
        "n_sections": len(secs),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="scrape only the first N charts (0 = all)")
    ap.add_argument("--delay", type=float, default=0.7, help="seconds between requests")
    args = ap.parse_args()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.exists():
        with OUT.open() as f:
            for line in f:
                try:
                    done.add(json.loads(line)["slug"])
                except Exception:
                    pass

    slugs = chart_slugs()
    if args.limit:
        slugs = slugs[:args.limit]
    todo = [s for s in slugs if s not in done]
    print(f"sitemap charts: {len(slugs)} | already scraped: {len(done)} | to fetch: {len(todo)}")

    with OUT.open("a") as f:
        for n, slug in enumerate(todo, 1):
            rec = scrape_one(slug)
            if rec:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                print(f"  [{n}/{len(todo)}] {slug}  ({rec['n_sections']} sections, "
                      f"{sum(len(v) for v in rec['sections'].values())} chars)")
            else:
                print(f"  [{n}/{len(todo)}] {slug}  SKIP (empty)")
            time.sleep(args.delay)
    print(f"done -> {OUT}")


if __name__ == "__main__":
    main()
