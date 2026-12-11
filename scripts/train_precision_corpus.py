"""P31g: corpus-distributional features instead of relation identity.

P31f settled it: a feature set keyed on relation one-hot scored 0.65 on disjoint
relations against a 0.67 base rate — it learned buckets, not truth. The relation
one-hot is therefore REMOVED here, and replaced with signals that exist for any
relation, seen or unseen:

    target token coverage in corpus vocabulary (fraction of tokens known)
    target head-noun corpus frequency (log)
    relation verb/phrase frequency (log) — how productive the frame is
    subject frequency (log)
    evidence length

Hypothesis: fragments come from rare/clipped targets, so known-and-frequent targets
should be the true ones regardless of which relation produced them.

Bars (same as before, so the comparison is honest):
  E1 precision >= 0.80 on DISJOINT validation relations
  E2 recall >= 0.35 there
  E3 beats the base rate (keep-everything) on val F1
"""
import json
import math
import re
from collections import Counter

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
SAMPLE = PROJ + "/scratch/label_sample2.txt"
META = PROJ + "/scratch/label_relations.json"
LABELS = PROJ + "/scratch/labels2.json"
CORPORA = ["data/corpora/grounded_descriptions.txt",
           "data/corpora/gutenberg_descriptions.txt"]
TOKEN = re.compile(r"[a-z][a-z'-]+")


def build_vocab():
    toks, heads = Counter(), Counter()
    for rel_path in CORPORA:
        try:
            for line in open(PROJ + "/" + rel_path, encoding="utf-8", errors="ignore"):
                for t in TOKEN.findall(line.lower()):
                    toks[t] += 1
        except OSError:
            continue
    return toks


def main():
    rows = []
    for line in open(SAMPLE, encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 5:
            rows.append({"idx": int(p[0]), "relation": p[1].strip(),
                         "subject": p[3].strip(), "target": p[4].strip()})
    meta = json.load(open(META, encoding="utf-8"))
    labels = json.load(open(LABELS, encoding="utf-8"))
    vocab = build_vocab()

    rel_freq = Counter(r["relation"] for r in rows)
    subj_freq = Counter(r["subject"] for r in rows)

    def feats(r):
        t = r["target"]
        toks = TOKEN.findall(t.lower())
        known = ([1.0 if w in vocab else 0.0 for w in toks] or [0.0])
        head = toks[-1] if toks else ""
        return [
            1.0,
            float(len(toks)),
            sum(known) / len(known),                     # coverage
            math.log1p(vocab.get(head, 0)),              # head noun frequency
            math.log1p(rel_freq.get(r["relation"], 1)),   # frame productivity
            math.log1p(subj_freq.get(r["subject"], 1)),   # subject frequency
            1.0 if len(toks) <= 2 else 0.0,
        ]

    X = [feats(r) for r in rows]
    train_rel = {r for r, s in meta["split_of"].items() if s == "train"}
    val_rel = {r for r, s in meta["split_of"].items() if s == "val"}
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

    base = sum(labels[i] for i in va) / len(va)
    print("threshold  precision  recall   kept")
    best = None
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

    base_f1 = 2 * base * 1.0 / (base + 1.0)
    print(json.dumps({
        "E1_precision": round(best["precision"], 3),
        "E1_pass": best["precision"] >= 0.80,
        "E2_recall": round(best["recall"], 3),
        "E2_pass": best["recall"] >= 0.35,
        "E3_base_rate": round(base, 3),
        "E3_base_f1": round(base_f1, 3),
        "E3_pass": best["f1"] > base_f1,
        "weights": [round(x, 3) for x in w],
    }, indent=1))


if __name__ == "__main__":
    main()
