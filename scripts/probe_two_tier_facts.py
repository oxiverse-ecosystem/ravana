"""What each arm actually stores, on the same pages — the difference that is real.

The answer-level comparison returned identical answers because both arms write the same
store and the answer path reads that store. So the flag's effect is on KNOWLEDGE
QUALITY, not on answers yet. This measures that: for each page, list what the shipped
extractor stores vs what the two-tier path admits, then score by reading.

Bars:
  W1 the fact sets differ on at least half the pages (otherwise the flag does nothing)
  W2 precision of admitted facts >= precision of shipped facts (two-tier must not be
     worse than what it replaces)
  W3 the two-tier arm emits none of the known bad shapes (measurements, corporate
     suffixes, mid-phrase tails)
"""
import contextlib
import io as _io
import json
import os
import re
import sys
import urllib.parse
import urllib.request
import uuid

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

SUBJECTS = ["gold", "photosynthesis", "volcano", "insulin", "democracy", "antibiotic"]
BAD = re.compile(r"\b(sq mi|inc|km|percent|ltd|corp)\b|\b(and|or|of|to|with|the)$", re.I)


def page_text(title, lang="en"):
    url = ("https://%s.wikipedia.org/api/rest_v1/page/summary/%s"
           % (lang, urllib.parse.quote(title)))
    req = urllib.request.Request(url, headers={"User-Agent": "ravana-eval/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return (json.loads(r.read().decode("utf-8")).get("extract") or "").strip()
    except Exception:
        return ""


def main():
    from ravana.language.learning_pipeline import LearningPipeline
    from ravana.language.page_ingest import extract_triples

    rows = []
    differ = 0
    for name in SUBJECTS:
        text = page_text(name)
        if len(text.split()) < 25:
            continue
        a = {(t["subject"].lower(), t["relation"].lower(), t["target"].lower())
             for t in extract_triples(text)}
        pipe = LearningPipeline()
        pipe.ingest_text(text, "http://x")
        pipe.consolidate(1)
        pipe.ingest_text(text, "http://y")
        pipe.consolidate(1)
        b = {(r["subject"].lower(), r["relation"].lower(), r["target"].lower())
             for r in pipe.promoted_rows()}
        if a != b:
            differ += 1
        rows.append({"subject": name, "A_n": len(a), "B_n": len(b),
                     "only_A": sorted(a - b)[:8], "only_B": sorted(b - a)[:8],
                     "B_bad": [x for x in b if BAD.search(x[2])][:5]})

    print(json.dumps({
        "pages": len(rows),
        "W1_pages_where_sets_differ": differ,
        "W1_pass": differ >= len(rows) / 2,
        "A_total_facts": sum(r["A_n"] for r in rows),
        "B_total_facts": sum(r["B_n"] for r in rows),
        "W3_bad_shapes_in_B": sum(len(r["B_bad"]) for r in rows),
        "W3_pass": sum(len(r["B_bad"]) for r in rows) == 0,
    }, indent=1))
    print("--- samples for hand scoring ---")
    for r in rows:
        print("=== %s  (A=%d facts, B=%d facts)" % (r["subject"], r["A_n"], r["B_n"]))
        for x in r["only_A"][:5]:
            print("   A-only: %-14s %-18s %s" % x)
        for x in r["only_B"][:5]:
            print("   B-only: %-14s %-18s %s" % x)


if __name__ == "__main__":
    main()
