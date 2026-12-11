"""P31e step 3: fit on all labels, filter the full store, verify on fresh rows.

The held-out split in step 2 shared relations with training, so it over-states
generality. This applies the filter to all 4,489 extracted rows, then samples from
KEPT rows that were NOT in the labeling sample — an independent precision check.
"""
import json
import random
import sys
from collections import defaultdict

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
sys.path.insert(0, PROJ + "/scripts")
sys.path.insert(0, PROJ + "/ravana/src")

from train_precision_filter import (  # noqa: E402
    RELATIONS, features, load_rows, scores, train)

THRESHOLD = 0.8
MODEL_OUT = PROJ + "/data/props_precision_filter.json"

labelled = load_rows()
labels = json.load(open(PROJ + "/scratch/labels.json", encoding="utf-8"))
all_rows = [json.loads(l) for l in
            open(PROJ + "/data/props_dep.jsonl", encoding="utf-8", errors="ignore")]

rel_sizes = {}
for r in all_rows:
    rel_sizes[r["relation"]] = rel_sizes.get(r["relation"], 0) + 1

w = train([features(r, rel_sizes) for r in labelled], labels)
json.dump({"weights": w, "relations": RELATIONS, "threshold": THRESHOLD},
          open(MODEL_OUT, "w"), indent=0)

X = [features(r, rel_sizes) for r in all_rows]
ps = scores(w, X)
kept = [r for r, p in zip(all_rows, ps) if p >= THRESHOLD]

# coverage: distinct (relation,target) per subject over the ORIGINAL props plus kept
merged = defaultdict(set)
for line in open(PROJ + "/data/props.jsonl", encoding="utf-8", errors="ignore"):
    try:
        e = json.loads(line)
    except Exception:
        continue
    s = (e.get("subject") or "").lower()
    if s:
        merged[s].add((e.get("relation"), (e.get("target") or "").lower()))
for r in kept:
    merged[r["subject"]].add((r["relation"], r["target"].lower()))

total = len(merged)
ge2 = sum(1 for v in merged.values() if len(v) >= 2)

# independent precision sample: kept rows never labelled
labelled_keys = {(r["subject"], r["relation"], r["target"]) for r in labelled}
fresh = [r for r in kept
         if (r["subject"], r["relation"], r["target"]) not in labelled_keys]
random.seed(41)
sample = random.sample(fresh, min(20, len(fresh)))

print(json.dumps({
    "rows_total": len(all_rows),
    "kept": len(kept),
    "kept_rate": round(len(kept) / max(len(all_rows), 1), 3),
    "coverage_subjects": total,
    "coverage_ge2": ge2,
    "coverage_rate": round(ge2 / max(total, 1), 3),
    "fresh_sample_n": len(sample),
}, indent=1))
print("--- fresh kept rows for hand scoring ---")
for r in sample:
    print("  %-14s %-16s %s" % (r["relation"], r["subject"], r["target"][:60]))
