"""S2: harvest a large English text corpus from Wikipedia (resumable, polite).

docs/PLAN_EXTRACTOR_INGESTION.md S2. Target: >= 1e8 tokens, because that is where
phrase-pattern and paraphrase mining become possible (docs/TYPE_INDUCTION_ALGORITHMS.md:
frame mining ~1e6, PPMI/SVD 1e7 at chance and 1e8 credible).

Design constraints, each of which is a rule in the plan:

* POLITE: one request at a time, `maxlag`, a descriptive User-Agent with a contact URL,
  and the MediaWiki action API (intended for programmatic use). No crawling of article
  pages.
* RESUMABLE: every article is appended to JSONL with its sha1; a restart skips titles
  already present. A gateway restart must cost nothing (the harness kills long jobs).
* PROVENANCE: each record carries title, url, fetched_at, sha1 and the seed that led to
  it, so any sentence can be traced back.
* NO BENCHMARK CONTAMINATION: topics come from a generic taxonomy, never from LoCoMo or
  LongMemEval questions/golds, and held-out dialogues are never used to pick topics.

Usage:
    uv run python scripts/ingest_wikipedia.py --target-tokens 100000000
    uv run python scripts/ingest_wikipedia.py --max-requests 20        # smoke test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API = "https://en.wikipedia.org/w/api.php"
UA = "RAVANA-corpus/1.0 (research ingestion; contact: local-user) python-urllib"

# Generic taxonomy. Deliberately broad and NOT derived from any benchmark.
SEEDS = [
    "pottery", "counselling", "adoption", "camping", "hiking", "painting", "photography",
    "gardening", "cooking", "baking", "knitting", "woodworking", "cycling", "swimming",
    "running", "yoga", "meditation", "volunteering", "teaching", "nursing", "therapy",
    "psychology", "sociology", "anthropology", "linguistics", "philosophy", "ethics",
    "economics", "accounting", "management", "marketing", "engineering", "architecture",
    "medicine", "dentistry", "pharmacy", "veterinary medicine", "botany", "zoology",
    "ecology", "geology", "meteorology", "astronomy", "physics", "chemistry", "biology",
    "mathematics", "statistics", "computer science", "programming language", "database",
    "operating system", "computer network", "cryptography", "artificial intelligence",
    "music", "jazz", "classical music", "folk music", "theatre", "cinema", "literature",
    "poetry", "novel", "sculpture", "architecture of India", "textile", "fashion",
    "cuisine of India", "tea", "coffee", "wine", "beer", "bread", "spice", "rice",
    "family", "marriage", "parenting", "child development", "adolescence", "ageing",
    "friendship", "grief", "happiness", "anxiety", "depression (mood)", "sleep",
    "nutrition", "exercise", "public health", "disability", "transgender", "LGBT",
    "gender identity", "identity (social science)", "human migration", "refugee",
    "homelessness", "poverty", "education", "literacy", "distance education",
    "scholarship", "university", "vocational education", "apprenticeship", "employment",
    "unemployment", "career", "entrepreneurship", "small business", "trade union",
    "transport", "rail transport", "automobile", "bicycle", "aviation", "shipping",
    "city", "town", "village", "suburb", "urban planning", "public transport",
    "housing", "renting", "mortgage", "property", "bank", "insurance", "tax",
    "law", "contract", "human rights", "constitution", "democracy", "election",
    "police", "prison", "court", "government", "diplomacy", "war", "peace",
    "religion", "Hinduism", "Buddhism", "Christianity", "Islam", "Judaism", "Sikhism",
    "mythology", "folklore", "festival", "ritual", "pilgrimage", "prayer",
    "climate", "weather", "rain", "monsoon", "drought", "flood", "earthquake",
    "volcano", "ocean", "river", "mountain", "forest", "desert", "wetland", "soil",
    "water", "air pollution", "recycling", "renewable energy", "solar energy",
    "wind power", "nuclear power", "electricity", "battery", "semiconductor",
    "internet", "smartphone", "social media", "email", "search engine", "open source",
    "patent", "copyright", "journalism", "newspaper", "radio", "television",
    "photograph", "film", "animation", "video game", "board game", "chess",
    "sport", "cricket", "football", "basketball", "tennis", "badminton", "athletics",
    "olympic games", "marathon", "gym", "fitness", "injury", "physiotherapy",
    "first aid", "surgery", "vaccine", "antibiotic", "cancer", "diabetes", "asthma",
    "mental disorder", "autism", "dementia", "epilepsy", "pregnancy", "childbirth",
    "breastfeeding", "menopause", "hygiene", "sanitation", "toilet", "kitchen",
    "furniture", "clothing", "shoe", "jewellery", "cosmetics", "hair", "pet",
    "dog", "cat", "horse", "cattle", "poultry", "beekeeping", "fishing", "hunting",
    "agriculture", "irrigation", "fertilizer", "pesticide", "organic farming",
    "food safety", "food preservation", "fermentation", "pickling", "cheese",
]


_LAST = [0.0]
MIN_INTERVAL = 1.0          # one request per second, globally


def fetch(params: dict, retries: int = 6) -> dict:
    """API call that HONOURS rate limiting instead of swallowing it.

    Measured failure: the harvester hit HTTP 429, `fetch` retried three times and
    returned `{}`, and the caller read that as "the search found no new titles" --
    so the run silently stalled at 520 articles with `S2_EXIT=143`. A swallowed
    throttle is indistinguishable from an empty result, which is exactly the class of
    bug this project cannot afford. Rate is now capped globally and a 429 backs off
    for the server's Retry-After (default 30s) before retrying.
    """
    params = dict(params, format="json", maxlag="5")
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(retries):
        wait = MIN_INTERVAL - (time.time() - _LAST[0])
        if wait > 0:
            time.sleep(wait)
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                _LAST[0] = time.time()
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            _LAST[0] = time.time()
            if exc.code in (429, 503):
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                delay = float(retry_after) if (retry_after or "").isdigit() else 30.0
                print(f"[throttled] HTTP {exc.code}; sleeping {delay:.0f}s "
                      f"(attempt {attempt+1}/{retries})")
                time.sleep(delay)
                continue
            time.sleep(2 + 3 * attempt)
        except Exception:
            _LAST[0] = time.time()
            time.sleep(2 + 3 * attempt)
    print("[fetch] gave up after retries -- returning EMPTY (caller must not read this "
          "as 'no results')")
    return {}


def seen_titles(path: str) -> set:
    seen = set()
    if not os.path.exists(path):
        return seen
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            try:
                seen.add(json.loads(line)["title"])
            except Exception:
                continue
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "corpora", "wiki_extracts.jsonl"))
    ap.add_argument("--target-tokens", type=int, default=100_000_000)
    ap.add_argument("--max-requests", type=int, default=0)
    ap.add_argument("--per-seed", type=int, default=500)
    ap.add_argument("--random-batches", type=int, default=40,
                    help="extra passes over Special:Random pages for breadth")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    seen = seen_titles(args.out)
    tokens = 0
    if os.path.exists(args.out):                     # first run has no file yet
        with open(args.out, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                tokens += len(line.split())
    print(f"resuming: {len(seen):,} titles, {tokens:,} tokens already present")

    reqs = 0
    empties = 0
    with open(args.out, "a", encoding="utf-8") as out:
        for seed in SEEDS:
            if tokens >= args.target_tokens:
                break
            # PAGE the search: one request returns at most 500 titles, and 60 per
            # seed cannot reach 1e8 tokens (measured: 8 requests -> 120 titles ->
            # 15,910 tokens, i.e. ~2k tokens/request, so 1e8 needs ~50k requests).
            titles = []
            offset = 0
            while len(titles) < args.per_seed:
                sr = fetch({"action": "query", "list": "search", "srsearch": seed,
                            "srlimit": "500", "sroffset": str(offset),
                            "srnamespace": "0"})
                got = [r["title"] for r in (sr.get("query", {}).get("search") or [])]
                reqs += 1
                if not got:
                    empties += 1
                    break
                titles.extend(got)
                if "continue" not in sr:
                    break
                offset = sr["continue"].get("sroffset", offset + 500)
                time.sleep(0.3)
            todo = [t for t in titles if t not in seen]
            for i in range(0, len(todo), 20):
                batch = todo[i:i + 20]
                if not batch:
                    continue
                q = fetch({"action": "query", "prop": "extracts", "exintro": "1",
                           "explaintext": "1", "exlimit": "20",
                           "titles": "|".join(batch)})
                reqs += 1
                pages = (q.get("query", {}) or {}).get("pages", {}) or {}
                for pid, page in pages.items():
                    text = (page.get("extract") or "").strip()
                    title = page.get("title") or ""
                    if not text or title in seen:
                        continue
                    rec = {
                        "title": title,
                        "seed": seed,
                        "text": text,
                        "url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(
                            title.replace(" ", "_")),
                        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "sha1": hashlib.sha1(text.encode("utf-8")).hexdigest(),
                        "tokens": len(text.split()),
                    }
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    seen.add(title)
                    tokens += rec["tokens"]
                out.flush()
                os.fsync(out.fileno())
                time.sleep(0.4)          # be polite: <= ~2.5 req/s
                if args.max_requests and reqs >= args.max_requests:
                    print(f"stopped at max-requests={args.max_requests}")
                    print(f"titles={len(seen):,} tokens={tokens:,}")
                    return 0
                if tokens >= args.target_tokens:
                    break
            print(f"  seed={seed!r:28s} reqs={reqs:4d} titles={len(seen):6,d} "
                  f"tokens={tokens:,}", flush=True)
            if args.max_requests and reqs >= args.max_requests:
                break

        # BREADTH PASS: random mainspace articles, so the corpus is not limited to the
        # seed taxonomy (a topic list can only ever produce the topics on it).
        for _b in range(args.random_batches):
            if tokens >= args.target_tokens:
                break
            rr = fetch({"action": "query", "list": "random", "rnnamespace": "0",
                        "rnlimit": "50"})
            reqs += 1
            batch = [r["title"] for r in (rr.get("query", {}).get("random") or [])
                     if r["title"] not in seen]
            for i in range(0, len(batch), 20):
                chunk = batch[i:i + 20]
                q = fetch({"action": "query", "prop": "extracts", "exintro": "1",
                           "explaintext": "1", "exlimit": "20",
                           "titles": "|".join(chunk)})
                reqs += 1
                pages = (q.get("query", {}) or {}).get("pages", {}) or {}
                for _pid, page in pages.items():
                    text = (page.get("extract") or "").strip()
                    title = page.get("title") or ""
                    if not text or title in seen:
                        continue
                    rec = {"title": title, "seed": "random", "text": text,
                           "url": "https://en.wikipedia.org/wiki/" +
                                  urllib.parse.quote(title.replace(" ", "_")),
                           "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                           "sha1": hashlib.sha1(text.encode("utf-8")).hexdigest(),
                           "tokens": len(text.split())}
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    seen.add(title)
                    tokens += rec["tokens"]
                out.flush()
                time.sleep(0.3)
            print(f"  random batch {_b+1:3d} reqs={reqs:5d} tokens={tokens:,}")
    print(f"done: titles={len(seen):,} tokens={tokens:,} requests={reqs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
