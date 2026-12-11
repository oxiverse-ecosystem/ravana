"""P31f step 2: train on TRAIN relations, score on relations never seen.

The previous filter passed a random split at 0.95 and scored 0.70 on fresh rows: a
random split shares relations, so it measured bucket memorisation. Here the
validation relations are disjoint from training by construction.

Bars fixed before running:
  D1 precision >= 0.80 on the DISJOINT validation relations at the chosen threshold
  D2 recall >= 0.35 there (a filter that keeps nothing is not a filter)
  D3 beats the train-relations-only baseline (best fixed relation set) on val F1
"""
import json
import math

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
SAMPLE = PROJ + "/scratch/label_sample2.txt"
META = PROJ + "/scratch/label_relations.json"
LABELS = PROJ + "/scratch/labels2.json"
MODEL_OUT = PROJ + "/data/props_precision_filter.json"

STOP_TAIL = {"and", "or", "of", "to", "with", "its", "their", "other", "such",
             "as", "in", "on", "for", "than", "between", "including", "by"}
UNITS = {"mi", "km", "m", "ft", "%", "kg", "g", "million", "billion", "sq"}


def main():
    rows = []
    for line in open(SAMPLE, encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 5:
            rows.append({"idx": int(p[0]), "relation": p[1].strip(),
                         "subject": p[3].strip(), "target": p[4].strip()})
    meta = json.load(open(META, encoding="utf-8"))
    labels = json.load(open(LABELS, encoding="utf-8"))
    assert len(rows) == len(labels) == len(meta["rel_of"])

    train_rel = {r for r, s in meta["split_of"].items() if s == "train"}
    val_rel = {r for r, s in meta["split_of"].items() if s == "val"}
    assert not (train_rel & val_rel), "relations must be disjoint"

    # relation one-hot over EVERY relation (train + val), so the model is not handed
    # an index it has never seen
    rels = sorted({r["relation"] for r in rows})
    rel_size = {}
    for r in rows:
        rel_size[r["relation"]] = rel_size.get(r["relation"], 0) + 1

    def feats(r):
        t = r["target"]
        toks = t.split()
        f = [1.0, float(len(toks)), float(len(toks) == 1),
             1.0 if any(c.isdigit() for c in t) else 0.0,
             1.0 if toks and toks[-1].lower().strip(".,") in STOP_TAIL else 0.0,
             1.0 if toks and any(w.lower().strip(".,") in UNITS for w in toks) else 0.0,
             1.0 if r["subject"].lower() in t.lower() else 0.0,
             1.0 if t[:1].isupper() else 0.0,
             math.log1p(rel_size.get(r["relation"], 1))]
        f += [1.0 if r["relation"] == k else 0.0 for k in rels]
        return f

    X = [feats(r) for r in rows]
    tr = [i for i, r in enumerate(rows) if r["relation"] in train_rel]
    va = [i for i, r in enumerate(rows) if r["relation"] in val_rel]

    w = [0.0] * len(X[0])
    for _ in range(4000):
        for i in tr:
            z = sum(a * b for a, b in zip(w, X[i]))
            p = 1 / (1 + math.exp(-max(-30.0, min(30.0, z))))
            err = p - labels[i]
            for k in range(len(w)):
                w[k] -= 0.05 * err * X[i][k]

    def score(i):
        z = sum(a * b for a, b in zip(w, X[i]))
        return 1 / (1 + math.exp(-max(-30.0, min(30.0, z))))

    best = None
    print("threshold  precision  recall   kept")
    for th in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        tp = fp = fn = 0
        for i in va:
            p, y = score(i), labels[i]
            if p >= th:
                tp += y == 1
                fp += y == 0
            elif y == 1:
                fn += 1
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        print("%9.1f  %9.3f  %6.3f  %5d" % (th, prec, rec, tp + fp))
        if best is None or f1 > best["f1"]:
            best = {"threshold": th, "precision": prec, "recall": rec, "f1": f1}

    # baseline: keep VAL relations whose TRAIN precision is unknown (they are disjoint)
    # -> the honest baseline is "what relation gating could know": relations seen in
    # training with >=0.8 precision. None of the val relations qualify, so the
    # baseline here is "keep everything from unseen relations" (precision = base rate).
    base_prec = sum(labels[i] for i in va) / len(va)
    base_f1 = 2 * base_prec * 1.0 / (base_prec + 1.0)

    out = {
        "D1_precision": round(best["precision"], 3),
        "D1_pass": best["precision"] >= 0.80,
        "D2_recall": round(best["recall"], 3),
        "D2_pass": best["recall"] >= 0.35,
        "D3_baseline_precision": round(base_prec, 3),
        "D3_baseline_f1": round(base_f1, 3),
        "D3_pass": best["f1"] > base_f1,
        "chosen_threshold": best["threshold"],
        "val_relations": sorted(val_rel),
        "train_relations": sorted(train_rel),
    }
    print(json.dumps(out, indent=1))
    if out["D1_pass"] and out["D2_pass"] and out["D3_pass"]:
        json.dump({"weights": w, "relations": rels,
                   "threshold": best["threshold"]}, open(MODEL_OUT, "w"))


if __name__ == "__main__":
    main()
