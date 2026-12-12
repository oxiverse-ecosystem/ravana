"""Fit the pattern-precision table and save it for the corpus builder.

Deployment fits on ALL available labels; the honest precision ESTIMATE comes from the
dev/test split in probe_gates_paired (0.857 on held-out rows). Fitting and reporting on the
same rows is the leakage that makes this family of result look better than it is.
"""
import json
import os
import sys
from collections import defaultdict

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
sys.path.insert(0, PROJ + "/ravana/src")

from ravana.language.pattern_gate import fit_table, save_table  # noqa: E402

OUT = PROJ + "/data/pattern_precision.json"


def main():
    index = defaultdict(list)
    for line in open(PROJ + "/data/props_dep.jsonl", encoding="utf-8", errors="ignore"):
        try:
            e = json.loads(line)
        except Exception:
            continue
        index[(e["subject"].lower(), e["relation"])].append(e)

    rows = []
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
            rows.append((r[0], r[1], r[2], y))

    labelled = []
    for subj, rel, tgt, y in rows:
        hit = None
        for cand in index.get((subj.lower(), rel), []):
            if cand["target"].lower().startswith(tgt.lower()[:40]):
                hit = cand
                break
        if hit and hit.get("pattern"):
            labelled.append({"pattern": hit["pattern"], "label": y})

    table = fit_table(labelled)
    save_table(table, OUT)
    kept = [p for p, v in table.items() if v["keep"]]
    print(json.dumps({
        "labelled_with_pattern": len(labelled),
        "patterns": len(table),
        "kept_patterns": len(kept),
        "worst": sorted(table.items(), key=lambda kv: kv[1]["precision"])[:5],
        "best": sorted(table.items(), key=lambda kv: -kv[1]["precision"])[:5],
        "saved": OUT,
    }, indent=1))


if __name__ == "__main__":
    main()
