"""P31e step 1: stratified labeling sample for the precision classifier.

Hand gates failed (see P31c). The alternative is a classifier over extracted pairs,
which needs labels. This prints a stratified sample (up to N per relation) with an
index, writes it to scratch/label_sample.txt, and reads back labels from
scratch/label_out.json when it exists.

Labels: 1 = the pair states something true about the subject, 0 = it does not.
"""
import json
import sys
from collections import defaultdict

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
PATH = PROJ + "/data/props_dep.jsonl"
OUT = PROJ + "/scratch/label_sample.txt"
PER_REL = 14

rows = [json.loads(l) for l in open(PATH, encoding="utf-8", errors="ignore")]
by_rel = defaultdict(list)
for r in rows:
    by_rel[r["relation"]].append(r)

order = sorted(by_rel, key=lambda k: -len(by_rel[k]))
sample = []
for rel in order[:12]:   # the 12 largest buckets; the tail is 1-3 rows each
    take = by_rel[rel][:PER_REL]
    # spread through the bucket rather than taking the first few
    step = max(1, len(by_rel[rel]) // PER_REL)
    take = by_rel[rel][::step][:PER_REL]
    sample.extend(take)

with open(OUT, "w", encoding="utf-8") as fh:
    for i, r in enumerate(sample):
        fh.write("%03d\t%-14s\t%-16s\t%s\n"
                 % (i, r["relation"], r["subject"], r["target"][:70]))
print("wrote %d rows to %s across %d relations"
      % (len(sample), OUT, len({r['relation'] for r in sample})))
