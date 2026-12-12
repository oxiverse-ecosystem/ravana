"""Per-PATTERN precision: the one classical technique not yet applied here.

Snowball's result was a per-pattern pos/(pos+neg) threshold (52% -> 93% at tau=0.8). What
failed three times in this project was per-RELATION gating. The extraction now records the
syntactic configuration that produced each triple (subject dep | object dep | object POS |
preposition), so pattern-level precision is measurable on the existing labels.

Bars declared before running:
  B1 >= 90% of labelled rows join to a stored row carrying a pattern
  B2 spread >= 3x between the best and worst pattern (n >= 5 each); below that, pattern
     identity carries no usable signal and this is another dead end
  B3 Snowball threshold tau=0.8 with support >= 3, fitted on DEV, evaluated on TEST:
     TEST precision >= 0.80 and recall >= 0.30
  B4 existing gate thresholds untouched
"""
import json
import math
import sys
from collections import Counter, defaultdict

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
sys.path.insert(0, PROJ + "/ravana/src")

from ravana.language.candidate_gates import apply_gates  # noqa: E402
import re

TOK = re.compile(r"[a-z][a-z'-]+")
CORPORA = ["data/corpora/grounded_descriptions.txt",
           "data/corpora/gutenberg_descriptions.txt"]


def load_labels():
    out = []
    for sample, lab in (("scratch/label_sample.txt", "scratch/labels.json"),
                        ("scratch/label_sample2.txt", "scratch/labels2.json")):
        rr = []
        for line in open(PROJ + "/" + sample, encoding="utf-8"):
            p = line.rstrip("\n").split("\t")
            if len(p) >= 4 and sample.endswith("label_sample.txt"):
                rr.append((p[2].strip(), p[1].strip(), p[3].strip()))
            elif len(p) >= 5:
                rr.append((p[3].strip(), p[1].strip(), p[4].strip()))
        labels = json.load(open(PROJ + "/" + lab, encoding="utf-8"))
        for r, y in zip(rr, labels):
            out.append((r[0], r[1], r[2], y))
    return out


def main():
    index = defaultdict(list)
    for line in open(PROJ + "/data/props_dep.jsonl", encoding="utf-8", errors="ignore"):
        try:
            e = json.loads(line)
        except Exception:
            continue
        index[(e["subject"].lower(), e["relation"])].append(e)

    labelled = load_labels()
    rows, no_join = [], 0
    for subj, rel, tgt, y in labelled:
        hit = None
        for cand in index.get((subj.lower(), rel), []):
            if cand["target"].lower().startswith(tgt.lower()[:40]):
                hit = cand
                break
        if hit is None or not hit.get("pattern"):
            no_join += 1
            continue
        rows.append({"subject": subj, "relation": rel, "target": hit["target"],
                     "pattern": hit["pattern"], "label": y})

    join_rate = len(rows) / max(len(labelled), 1)

    # ---- B2: does pattern identity spread precision? -------------------------
    per = defaultdict(list)
    for r in rows:
        per[r["pattern"]].append(r["label"])
    stats = {p: {"n": len(v), "precision": round(sum(v) / len(v), 3)}
             for p, v in per.items() if len(v) >= 5}
    precisions = [v["precision"] for v in stats.values()]
    spread = (max(precisions) / max(min(precisions), 1e-9)) if precisions else 0.0

    # ---- B3: Snowball threshold, fitted on dev, tested on held-out -----------
    dev = [r for i, r in enumerate(rows) if i % 2 == 0]
    test = [r for i, r in enumerate(rows) if i % 2 == 1]

    dev_prec = defaultdict(lambda: [0, 0])   # pattern -> [pos, n]
    for r in dev:
        cell = dev_prec[r["pattern"]]
        cell[1] += 1
        cell[0] += r["label"]
    tau, support = 0.80, 3
    keep_patterns = {p for p, (pos, n) in dev_prec.items()
                     if n >= support and pos / n >= tau}

    kept = [r for r in test if r["pattern"] in keep_patterns]
    kept_true = sum(r["label"] for r in kept)
    total_true = sum(r["label"] for r in test)
    p_test = kept_true / max(len(kept), 1)
    recall = kept_true / max(total_true, 1)
    n = len(kept)
    z = 1.96
    lo = (p_test + z * z / (2 * n) - z * math.sqrt(p_test * (1 - p_test) / n + z * z / (4 * n * n))) / (1 + z * z / n) if n else 0.0

    print(json.dumps({
        "B1_joined": len(rows), "B1_no_join": no_join,
        "B1_join_rate": round(join_rate, 3), "B1_pass": join_rate >= 0.90,
        "patterns_total": len(per),
        "patterns_with_n>=5": len(stats),
        "pattern_stats": dict(sorted(stats.items(), key=lambda kv: -kv[1]["n"])[:12]),
        "B2_spread": round(spread, 2), "B2_pass": spread >= 3.0,
        "dev_patterns_kept_at_tau": len(keep_patterns),
        "TEST_n_kept": n, "TEST_precision": round(p_test, 3),
        "TEST_CI_low": round(lo, 3), "TEST_recall": round(recall, 3),
        "B3_pass": p_test >= 0.80 and recall >= 0.30,
        "baseline_kept_precision": 0.715,
    }, indent=1))


if __name__ == "__main__":
    main()
