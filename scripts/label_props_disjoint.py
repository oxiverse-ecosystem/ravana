"""P31f step 1: relation-disjoint labeling set.

The last filter passed a random split at 0.95 and scored 0.70 on fresh rows, because
a random split shares relations between train and test — it measures bucket
memorisation. This builds a set where VALIDATION RELATIONS NEVER APPEAR IN TRAINING.

Design: take the 24 largest relations, 10 rows each (240 rows), alternating
train/validation by relation, so each side covers a spread of bucket sizes.
"""
import json
from collections import defaultdict

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
PATH = PROJ + "/data/props_dep.jsonl"
OUT = PROJ + "/scratch/label_sample2.txt"
OUT_MAP = PROJ + "/scratch/label_relations.json"
PER = 10

rows = [json.loads(l) for l in open(PATH, encoding="utf-8", errors="ignore")]
by_rel = defaultdict(list)
for r in rows:
    by_rel[r["relation"]].append(r)

order = sorted(by_rel, key=lambda k: -len(by_rel[k]))[:24]
sample, rel_of, split_of = [], [], {}
for i, rel in enumerate(order):
    bucket = by_rel[rel]
    step = max(1, len(bucket) // PER)
    picked = bucket[::step][:PER]
    split_of[rel] = "train" if i % 2 == 0 else "val"
    for r in picked:
        sample.append(r)
        rel_of.append(rel)

with open(OUT, "w", encoding="utf-8") as fh:
    for i, r in enumerate(sample):
        fh.write("%03d\t%-13s\t%-4s\t%-15s\t%s\n"
                 % (i, r["relation"], split_of[r["relation"]][:4],
                    r["subject"], r["target"][:52]))
json.dump({"rel_of": rel_of, "split_of": split_of},
          open(OUT_MAP, "w"), indent=1)

n_tr = sum(1 for r in rel_of if split_of[r] == "train")
print("rows", len(sample), "train", n_tr, "val", len(sample) - n_tr)
print("train relations:", [r for r in order if split_of[r] == "train"])
print("val   relations:", [r for r in order if split_of[r] == "val"])
