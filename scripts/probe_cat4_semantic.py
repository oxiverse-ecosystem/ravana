"""Is cat-4's retrieval ceiling a lexical problem? Compare BM25 with a GloVe semantic scorer.

Measured context (docs/ANALYSIS_CAT4.md): on the 36 cat-4 misses the engine scores token F1 0.0928,
the best single SENTENCE in the transcript scores 0.5236, and BM25 finds the gold turn at rank 1 only
11 % of the time (28 % @20). So the information is there and the retriever cannot reach it.

This probe asks whether a frozen semantic similarity — cosine over mean GloVe of the content words —
finds the gold turn better than BM25 does. No training, no engine, no network.
"""
import json
import os
import re
import sys
from collections import Counter

import numpy as np

_ROOT = "C:/Users/Likhith/Documents/projects/ravana"
for p in (_ROOT, os.path.join(_ROOT, "ravana", "src")):
    sys.path.insert(0, p)

from ravana.chat.participant_recall import BM25, stem, toks  # noqa: E402

CACHE = os.path.join(_ROOT, "data", "ravana_glove_cache.npz")
STOP = set("the a an and or but if of to in on at for with from by as is are was were be been being "
           "it its this that these those he she they them his her their i you we my your our".split())


def load_glove(path):
    z = np.load(path, allow_pickle=True)
    words, vecs = None, None
    for k in z.keys():
        arr = z[k]
        if arr.dtype.kind in "US" and arr.ndim == 1 and words is None:
            words = arr
        elif arr.dtype.kind == "f" and words is not None and arr.ndim == 2 and arr.shape[0] == len(words):
            vecs = arr
    if words is None or vecs is None:
        raise SystemExit("unexpected npz layout")
    idx = {}
    for i, w in enumerate(words):
        w = str(w).lower()
        if w not in idx:
            idx[w] = i
    return idx, vecs


def f1(pred, gold):
    p = [w for w in re.findall(r"[a-z0-9]+", (pred or "").lower()) if len(w) > 2 and w not in STOP]
    g = [w for w in re.findall(r"[a-z0-9]+", (gold or "").lower()) if len(w) > 2 and w not in STOP]
    if not p or not g:
        return 0.0
    ov = sum((Counter(p) & Counter(g)).values())
    if not ov:
        return 0.0
    prec, rec = ov / len(p), ov / len(g)
    return 2 * prec * rec / (prec + rec)


def vec_of(text, idx, vecs):
    ws = [w for w in re.findall(r"[a-z']+", (text or "").lower()) if len(w) > 2 and w not in STOP]
    rows = [vecs[idx[w]] for w in ws if w in idx]
    if not rows:
        return None
    v = np.mean(rows, axis=0)
    n = np.linalg.norm(v)
    return v / n if n else None


def main():
    rows = [json.loads(l) for l in open(os.path.join(_ROOT, "scratch", "f0_replay2.jsonl"), encoding="utf-8")]
    miss = [r for r in rows if r.get("category") == 4 and r["exact"] != 1.0]
    conv = json.load(open(os.path.join(_ROOT, "data", "benchmarks", "locomo", "locomo10.json"),
                          encoding="utf-8"))[0]["conversation"]
    turns = []
    for i in range(1, 25):
        for t in (conv.get(f"session_{i}") or []):
            tx = t.get("text", "") or ""
            if tx:
                turns.append(tx)

    idx, vecs = load_glove(CACHE)
    print(f"glove vocab {len(idx)} dim {vecs.shape[1]}")
    tvecs = [vec_of(t, idx, vecs) for t in turns]
    corpus = [[stem(w) for w in toks(t)] for t in turns]
    bm = BM25(corpus)

    ranks_bm, ranks_sem, ranks_both = [], [], []
    for r in miss:
        gold = r["gold"]
        gold_i = max(range(len(turns)), key=lambda i: f1(turns[i], gold))
        q = [stem(w) for w in toks(r["question"])]
        qv = vec_of(r["question"], idx, vecs)
        b = sorted(range(len(turns)), key=lambda i: -bm.score(q, i))
        s = (sorted(range(len(turns)), key=lambda i: -(float(qv @ tvecs[i]) if qv is not None and tvecs[i] is not None else -9.0)))
        # min-max free fusion: average of normalised ranks (rank-based, no tuning constant)
        rb = {i: n for n, i in enumerate(b)}
        rs = {i: n for n, i in enumerate(s)}
        both = sorted(range(len(turns)), key=lambda i: rb[i] + rs[i])
        ranks_bm.append(b.index(gold_i) + 1)
        ranks_sem.append(s.index(gold_i) + 1)
        ranks_both.append(both.index(gold_i) + 1)

    def hit(ranks, k):
        return sum(1 for x in ranks if x <= k) / len(ranks)

    for name, ranks in (("BM25", ranks_bm), ("GloVe", ranks_sem), ("BM25+GloVe rank-sum", ranks_both)):
        print(f"{name:22s} @1 {hit(ranks,1):.2f}  @5 {hit(ranks,5):.2f}  @10 {hit(ranks,10):.2f}  @20 {hit(ranks,20):.2f}")


if __name__ == "__main__":
    main()
