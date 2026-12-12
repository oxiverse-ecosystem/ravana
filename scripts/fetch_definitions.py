"""Widen the definition corpus: fetch Wikipedia summaries for uncovered subjects.

Why: the store's subject coverage is ~33% because the corpus holds only 1,698 definition
lines. Every gate and hypothesis tried on the knowledge path (P58-P64) operated on what
that small set produced. Breadth is a separate lever and the only route to the recall
ceiling.

Format matches the existing sources: "<subject>\\t<definition>", one per line.

Usage:  uv run python scripts/fetch_definitions.py --want 200 --out data/corpora/wikipedia_descriptions.txt
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
sys.path.insert(0, PROJ + "/ravana/src")

API = "https://en.wikipedia.org/api/rest_v1/page/summary/"
UA = "ravana-corpus-builder/1.0 (research; contact: local)"
TOK = re.compile(r"[a-z][a-z'-]+")


def existing_subjects():
    subs = set()
    for line in open(PROJ + "/data/props_dep.jsonl", encoding="utf-8", errors="ignore"):
        try:
            subs.add(json.loads(line)["subject"].lower())
        except Exception:
            continue
    for rel in ("grounded_descriptions.txt", "gutenberg_descriptions.txt",
                "wikipedia_descriptions.txt"):
        path = os.path.join(PROJ, "data", "corpora", rel)
        if not os.path.exists(path):
            continue
        for line in open(path, encoding="utf-8", errors="ignore"):
            p = line.split("\t")
            if p:
                subs.add(p[0].strip().lower())
    return subs


STOP_GAP = {"about", "km", "mi", "kilometres", "kilometers", "miles", "percent", "one",
            "two", "three", "many", "some", "other", "such", "more", "most", "less"}


def candidates_from_gaps():
    """Classes the store REFERENCES but never DEFINES.

    Measured: 654 of 769 is_a targets (85%) never occur as a subject, so the store asserts
    "X is a kind of Y" while knowing nothing about Y. Fetching these is a better use of
    network than random common nouns: it raises coverage and attestation at once.
    """
    rows = []
    for line in open(PROJ + "/data/props_dep.jsonl", encoding="utf-8", errors="ignore"):
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    subs = {(r.get("subject") or "").lower().strip() for r in rows}
    gap = set()
    for r in rows:
        if r.get("relation") not in ("is_a", "alias"):
            continue
        t = (r.get("target") or "").lower().strip()
        if not t or len(t.split()) > 2:
            continue
        if not re.match(r"^[a-z][a-z -]*$", t):
            continue
        if set(t.split()) & STOP_GAP or t in subs:
            continue
        gap.add(t)
    return sorted(gap, key=lambda x: (-len(x.split()), x))


def candidates(limit_basis=6000):
    """Common nouns from the repo's own vocabulary, minus anything already covered."""
    words = Counter()
    for rel in ("data/corpora/teen_seeds.txt", "data/corpora/grounded_descriptions.txt"):
        path = os.path.join(PROJ, rel)
        if not os.path.exists(path):
            continue
        for line in open(path, encoding="utf-8", errors="ignore"):
            for t in TOK.findall(line.lower()):
                words[t] += 1
    covered = existing_subjects()
    # the repo already ships a noun/not-noun flag; use it rather than re-deriving one
    noun_flag = {}
    cache = os.path.join(PROJ, "data", "corpora", ".noun_cache.json")
    if os.path.exists(cache):
        try:
            noun_flag = json.load(open(cache, encoding="utf-8"))
        except Exception:
            noun_flag = {}
    out = []
    for w, n in words.most_common(limit_basis):
        if len(w) < 3 or w in covered:
            continue
        if noun_flag and not noun_flag.get(w, False):
            continue
        out.append(w)
    return out


def fetch(subject: str, timeout: int = 12, attempts: int = 3):
    url = API + urllib.parse.quote(subject.replace(" ", "_"))
    req = urllib.request.Request(url, headers={"User-Agent": UA,
                                               "Accept": "application/json"})
    for i in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as fh:
                data = json.loads(fh.read().decode("utf-8", "ignore"))
            break
        except Exception:
            # 429/throttle and transient failures both land here; back off rather than
            # treating them as "Wikipedia has no such page"
            time.sleep(1.5 * (i + 1))
            if i == attempts - 1:
                return None
    text = (data.get("extract") or "").strip()
    if len(text.split()) < 12:
        return None
    if data.get("type", "") == "disambiguation":
        return None
    # NOTE (P66): trimming to the first two sentences was TRIED and REFUTED - composed
    # answers fell from 31% of new subjects to 15%, and the store lost 225 rows. The full
    # summary is kept; the quality problem is in span selection, not in how much text the
    # extractor sees.
    return " ".join(text.split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--want", type=int, default=200)
    ap.add_argument("--out", default="data/corpora/wikipedia_descriptions.txt")
    ap.add_argument("--sleep", type=float, default=0.6)
    args = ap.parse_args()

    out_path = os.path.join(PROJ, args.out)
    have = set()
    if os.path.exists(out_path):
        for line in open(out_path, encoding="utf-8", errors="ignore"):
            p = line.split("\t")
            if p:
                have.add(p[0].strip().lower())

    cands = candidates_from_gaps() or candidates()
    written, tried, misses = 0, 0, 0
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as out:
        for w in cands:
            if written >= args.want:
                break
            if w in have:
                continue
            tried += 1
            text = fetch(w)
            if not text:
                misses += 1
                time.sleep(args.sleep)
                continue
            out.write("%s\t%s\n" % (w, text))
            out.flush()
            have.add(w)
            written += 1
            time.sleep(args.sleep)

    print(json.dumps({"requested": args.want, "written": written, "tried": tried,
                      "misses": misses, "out": args.out,
                      "C1_pass": written >= 150}, indent=1))


if __name__ == "__main__":
    main()
