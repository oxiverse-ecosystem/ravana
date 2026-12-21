"""Prototype F: semantic matching INDUCED from the dialogue (no pretrained vectors).

Target
------
Only 175/560 held-out questions (31%) have any clause containing the gold verbatim;
380/841 cat-4 golds are not verbatim anywhere. Passing 31% requires matching a
question to a value that shares no surface word: `identity` -> `transgender woman`,
`relationship status` -> `single`, `activities` -> `pottery, camping`.

Why induced vectors rather than GloVe
-------------------------------------
A GloVe max-cosine term was measured and rejected (it added noise: 6/70 -> 6/70 on
cat-4 while cat-1 lost its single hit). Max cosine over ANY word pair is the wrong
estimator — one incidental neighbour saturates the score. The brain's semantic layer
is built from the statistics of what it actually heard (distributional semantics),
and here the corpus that matters is this conversation: it defines the sense of
`identity` for these two speakers.

So: PPMI co-occurrence over the dialogue's own clauses, truncated SVD to a dense
space, and compare PHRASE CENTROIDS (question attribute phrase vs clause head
phrase) rather than single-word maxima.

Fairness controls
-----------------
* held-out dialogues 5-9 only (never used to choose anything);
* BOTH arms capped at the same clause length (default 12 tokens), because the
  previous reranker's apparent gain was purely a length effect;
* the semantic term is weighed against the same BM25 arm it must beat.
"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, r"C:/Users/Likhith/Documents/projects/ravana/scratch")
from eab_bm25 import BM25, match_class, stem, toks  # noqa: E402

ROOT = r"C:/Users/Likhith/Documents/projects/ravana"
CAP = int(os.environ.get("EAB_MAXTOK", "12"))


def build(utts):
    recs, speakers = [], set()
    for spk, txt, sess, dt in utts:
        o = (spk or "user").lower()
        speakers.add(o)
        for piece in [txt] + [p.strip() for p in re.split(
                r"(?<=[.!?;])\s+|\s+[—–-]\s+|,\s+and\s+", txt) if p and p.strip()]:
            t = toks(piece)
            if len(t) < 3:
                continue
            recs.append({"owner": o, "text": piece, "session": sess,
                         "tk": t, "st": [stem(w) for w in t]})
    return recs, speakers


def induce(recs, dim=64, window=6, min_count=2):
    """PPMI + SVD over clause-internal co-occurrence -> word vectors."""
    vocab, counts = {}, {}
    for r in recs:
        for w in r["tk"]:
            counts[w] = counts.get(w, 0) + 1
    words = [w for w, c in counts.items() if c >= min_count]
    for w in words:
        vocab.setdefault(w, len(vocab))
    V = len(vocab)
    if V < 8:
        return vocab, None
    M = np.zeros((V, V), dtype=np.float32)
    for r in recs:
        ids = [vocab[w] for w in r["tk"] if w in vocab]
        for i, a in enumerate(ids):
            for b in ids[max(0, i - window):i + window + 1]:
                if a != b:
                    M[a, b] += 1.0
    total = max(float(M.sum()), 1.0)
    row = np.maximum(M.sum(axis=1, keepdims=True), 1.0)
    col = np.maximum(M.sum(axis=0, keepdims=True), 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((M * total) / (row @ col))
    ppmi = np.maximum(pmi, 0.0)
    k = min(dim, V - 1)
    U, S, _ = np.linalg.svd(ppmi, full_matrices=False)
    emb = U[:, :k] * np.sqrt(S[:k])
    emb /= (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
    return vocab, emb


_GV = None


def glove_center(words):
    """Phrase centroid in pretrained GloVe space (mean of vectors, not max pair).

    The earlier GloVe arm took max cosine over any word pair; one incidental
    neighbour saturated the score, which is why it read as noise. A phrase
    CENTROID asks the different question 'do these two spans mean the same kind
    of thing', which is what a category lookup needs.
    """
    global _GV
    if _GV is None:
        path = ROOT + "/data/glove/glove.6B.100d.txt"
        vecs, idx = [], {}
        with open(path, encoding="utf-8", errors="ignore") as fh:
            for i, line in enumerate(fh):
                if i >= 50000:
                    break
                parts = line.rstrip().split(" ")
                if len(parts) != 101:
                    continue
                idx[parts[0]] = len(vecs)
                vecs.append(np.asarray(parts[1:], dtype="float32"))
        M = np.vstack(vecs)
        M /= (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
        _GV = (idx, M)
    idx, M = _GV
    ids = [idx[w] for w in words if w in idx]
    if not ids:
        return None
    v = M[ids].mean(axis=0)
    n = np.linalg.norm(v)
    return v / n if n else None


def centroid(words, vocab, emb):
    ids = [vocab[w] for w in words if w in vocab]
    if not ids or emb is None:
        return None
    v = emb[ids].mean(axis=0)
    n = np.linalg.norm(v)
    return v / n if n else None


def main():
    data = json.load(open(ROOT + "/data/benchmarks_external/locomo10.json", encoding="utf-8"))
    idx = [int(x) for x in os.environ.get("EAB_CONVS", "5,6,7,8,9").split(",")]
    weights = [float(x) for x in os.environ.get("EAB_W", "0,0.5,1,2").split(",")]
    hits = {w: 0 for w in weights}
    n_q = 0
    for si in idx:
        sample = data[si]
        conv, utts, n = sample["conversation"], [], 1
        while f"session_{n}" in conv:
            for t in conv[f"session_{n}"]:
                if t.get("text"):
                    utts.append((t.get("speaker", ""), t["text"], n,
                                 conv.get(f"session_{n}_date_time", "")))
            n += 1
        recs, speakers = build(utts)
        vocab, emb = induce(recs)
        for q in sample["qa"]:
            if q.get("category") not in (1, 4) or q.get("answer") is None:
                continue
            low = q["question"].lower()
            owner = next((sp for sp in sorted(speakers) if re.search(rf"\b{re.escape(sp)}\b", low)), "")
            if not owner:
                continue
            pool = [r for r in recs if r["owner"] == owner and len(r["tk"]) <= CAP]
            if not pool:
                continue
            gold = str(q["answer"]).lower().strip()
            qs = [stem(w) for w in toks(q["question"]) if w != owner]
            klass = match_class(q["question"])
            qc = centroid([w for w in toks(q["question"]) if w != owner], vocab, emb)
            bm = BM25([r["st"] for r in pool])
            base = [bm.score(qs, i) for i in range(len(pool))]
            if klass:
                members = {stem(c) for c in
                           __import__("eab_bm25").ATTRS[klass][1]}
                for i, r in enumerate(pool):
                    if any(stem(w) in members for w in r["tk"]):
                        base[i] += 1.5
            _mode = os.environ.get("EAB_SEMSPACE", "induced")
            if _mode == "glove":
                qc2 = glove_center([w for w in toks(q["question"]) if w != owner])
                sem = []
                for r in pool:
                    rc2 = glove_center(r["tk"][:8])
                    sem.append(float(qc2 @ rc2) if (qc2 is not None and rc2 is not None) else 0.0)
            else:
                sem = []
                for r in pool:
                    rc = centroid(r["tk"][:6], vocab, emb)
                    sem.append(float(qc @ rc) if (qc is not None and rc is not None) else 0.0)
            n_q += 1
            for w in weights:
                tot = [base[i] + w * sem[i] for i in range(len(pool))]
                best = int(np.argmax(tot))
                if gold and gold in pool[best]["text"].lower():
                    hits[w] += 1
    print(f"\nPrototype F  convs={idx} cap={CAP} questions={n_q}")
    for w in weights:
        print(f"  semantic weight {w:<4}: top-1 contains gold {hits[w]}/{n_q} "
              f"({hits[w]/max(n_q,1):.3f})")


if __name__ == "__main__":
    main()
