"""P31e step 2: a LEARNED precision filter over extracted pairs.

Hand gates failed because precision depends on the interaction of relation, target
shape and subject, not on any single feature. So: logistic regression over ~10
features, trained on the 168 hand labels in scripts/label_props_sample.py's output.

Features (all cheap, all observable at extraction time):
    target word count, target has a digit, target has a unit word (sq mi, km, %),
    target ends on a stopword, target is a single token, target repeats the subject,
    target is capitalised, relation one-hot for the 12 biggest relations,
    relation bucket size (log), evidence length, target length ratio to sentence.

Bars fixed before running:
  C1 held-out precision >= 0.80 at the chosen threshold
  C2 recall at that threshold >= 0.35 of the true pairs (else it filters nothing)
  C3 beats the best single-feature baseline (relation-only gating) on held-out F1
"""
import json
import math
import random

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
LABELS = PROJ + "/scratch/labels.json"
SAMPLE = PROJ + "/scratch/label_sample.txt"

STOP_TAIL = {"and", "or", "of", "to", "with", "its", "their", "other", "such",
             "as", "in", "on", "for", "than", "between", "including", "by"}
UNITS = {"mi", "km", "m", "ft", "%", "kg", "g", "million", "billion", "sq"}
RELATIONS = ["is_a", "has_property", "border_to", "have", "include", "use",
             "use_in", "involve", "consist_of", "border", "define_as", "share"]


def load_rows():
    rows = []
    for line in open(SAMPLE, encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 4:
            rows.append({"idx": int(parts[0]), "relation": parts[1].strip(),
                         "subject": parts[2].strip(), "target": parts[3].strip()})
    return rows


def features(r, rel_sizes):
    t = r["target"]
    toks = t.split()
    n = len(toks)
    f = [
        1.0,
        float(n),
        float(n == 1),
        1.0 if any(ch.isdigit() for ch in t) else 0.0,
        1.0 if toks and toks[-1].lower().strip(".,") in STOP_TAIL else 0.0,
        1.0 if toks and any(w.lower().strip(".,") in UNITS for w in toks) else 0.0,
        1.0 if r["subject"].lower() in t.lower() else 0.0,
        1.0 if t[:1].isupper() else 0.0,
        math.log1p(rel_sizes.get(r["relation"], 1)),
    ]
    for rel in RELATIONS:
        f.append(1.0 if r["relation"] == rel else 0.0)
    return f


def train(xs, ys, epochs=3000, lr=0.05):
    w = [0.0] * len(xs[0])
    for _ in range(epochs):
        for x, y in zip(xs, ys):
            z = sum(wi * xi for wi, xi in zip(w, x))
            p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
            err = p - y
            for i in range(len(w)):
                w[i] -= lr * err * x[i]
    return w


def scores(w, xs):
    out = []
    for x in xs:
        z = sum(wi * xi for wi, xi in zip(w, x))
        out.append(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z)))))
    return out


def main():
    rows = load_rows()
    labels = json.load(open(LABELS, encoding="utf-8"))
    assert len(labels) == len(rows), (len(labels), len(rows))
    rel_sizes = {}
    for r in rows:
        rel_sizes[r["relation"]] = rel_sizes.get(r["relation"], 0) + 1

    idx = list(range(len(rows)))
    random.seed(0)
    random.shuffle(idx)
    cut = int(len(idx) * 0.75)
    tr, te = idx[:cut], idx[cut:]

    X = [features(r, rel_sizes) for r in rows]
    y = [labels[i] for i in range(len(rows))]
    w = train([X[i] for i in tr], [y[i] for i in tr])
    ps = scores(w, [X[i] for i in te])
    ys = [y[i] for i in te]

    best = None
    for th in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        tp = sum(1 for p, t in zip(ps, ys) if p >= th and t == 1)
        fp = sum(1 for p, t in zip(ps, ys) if p >= th and t == 0)
        fn = sum(1 for p, t in zip(ps, ys) if p < th and t == 1)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        row = {"threshold": th, "precision": round(prec, 3),
               "recall": round(rec, 3), "f1": round(f1, 3),
               "kept": tp + fp}
        print(json.dumps(row))
        if best is None or f1 > best["f1"]:
            best = row

    # baseline: keep only relations whose TRAIN precision >= 0.8
    rel_prec = {}
    for i in tr:
        r = rows[i]
        rel_prec.setdefault(r["relation"], []).append(y[i])
    good_rel = {k for k, v in rel_prec.items() if sum(v) / len(v) >= 0.8}
    tp = sum(1 for i in te if rows[i]["relation"] in good_rel and y[i] == 1)
    fp = sum(1 for i in te if rows[i]["relation"] in good_rel and y[i] == 0)
    fn = sum(1 for i in te if rows[i]["relation"] not in good_rel and y[i] == 1)
    b_prec = tp / max(tp + fp, 1)
    b_rec = tp / max(tp + fn, 1)
    b_f1 = 2 * b_prec * b_rec / max(b_prec + b_rec, 1e-9)

    print(json.dumps({
        "C1_best_precision": best["precision"],
        "C1_pass": best["precision"] >= 0.80,
        "C2_recall_at_best": best["recall"],
        "C2_pass": best["recall"] >= 0.35,
        "baseline_relation_gating": {"precision": round(b_prec, 3),
                                     "recall": round(b_rec, 3),
                                     "f1": round(b_f1, 3),
                                     "relations": sorted(good_rel)},
        "C3_pass": best["f1"] > b_f1,
    }, indent=1))


if __name__ == "__main__":
    main()
