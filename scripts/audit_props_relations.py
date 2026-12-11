"""P31c step 1: audit precision PER RELATION, so gating can be data-driven.

The blanket gates in extract_props_dep raised nothing because precision was measured
overall. Some relations are clean ("border_to", "consist_of") and some are junk
("refer_in", "play"). This prints a sample per relation for hand scoring; the scores
become data/props_dep_relations.json, which the composer reads to enable only the
relation families that clear 0.80.
"""
import json
import random
import sys
from collections import Counter, defaultdict

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
PATH = PROJ + "/data/props_dep.jsonl"
PER = 6

rows = [json.loads(l) for l in open(PATH, encoding="utf-8", errors="ignore")]
by_rel = defaultdict(list)
for r in rows:
    by_rel[r["relation"]].append(r)

counts = Counter({k: len(v) for k, v in by_rel.items()})
random.seed(31)
top = counts.most_common(12)
print("total rows:", len(rows), "| relations:", len(by_rel))
print()
for rel, n in top:
    print("=== %s (%d rows)" % (rel, n))
    for r in random.sample(by_rel[rel], min(PER, len(by_rel[rel]))):
        print("   %-16s %s" % (r["subject"], r["target"][:60]))
    print()
print(json.dumps({"top": [[r, n] for r, n in top], "total": len(rows)}, indent=1))
