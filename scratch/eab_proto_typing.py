"""Prototype J: seeded PROTOTYPE TYPING with margin test and abstention.

Per docs/TYPE_INDUCTION_ALGORITHMS.md, this is the only typing algorithm that works at
conversation scale (~6k tokens): GloVe-100d, a prototype centroid per attribute class
from 5-10 seed words, accept only when the best cosine clears a threshold AND beats
the runner-up class by a margin, otherwise declare the word UNTYPED.

The two things that were missing from every earlier arm:

1. ABSTENTION.  A word that is ambiguous between classes contributes nothing. Earlier
   arms added similarity to every candidate, so noise accumulated and the literal-match
   distractor kept winning.
2. MARGIN.  `woman` sits near identity AND family; only a clear winner may type a
   value. This is the graded read-out in docs/BRAIN_TYPE_ACQUISITION.md (never argmax
   over an ambiguous membership).

Scoring difference that matters: a clause whose filler is TYPED AS A DIFFERENT CLASS
than the question asks for is penalised, not merely unboosted. That is the
type-violation the brain uses to reject "painting helps me explore my identity" when
asked for Caroline's identity.

Held-out: dialogues 5-9, 12-token cap, weights swept against the identical BM25 arm.
"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, r"C:/Users/Likhith/Documents/projects/ravana/scratch")
from eab_bm25 import ATTRS, BM25, match_class, stem, toks  # noqa: E402

ROOT = r"C:/Users/Likhith/Documents/projects/ravana"
CAP = int(os.environ.get("EAB_MAXTOK", "12"))
TAU = float(os.environ.get("EAB_TAU", "0.35"))
MARGIN = float(os.environ.get("EAB_MARGIN", "0.05"))

SEEDS = {
    "identity": "woman man transgender gender identity nonbinary gay lesbian self",
    "relationship": "married single husband wife partner dating engaged divorced spouse boyfriend",
    "activity": "hobby painting pottery camping hiking running swimming reading craft game",
    "employment": "job career work profession counselor therapist employment office employer salary",
    "education": "school college university degree study student class course major certification",
    "location": "city town country state home hometown moved live born abroad",
    "family": "family kids children son daughter mother father parents sister brother",
    "possession": "own bought keeps collection furniture book car object item possess",
    "plan": "plan intend hope future dream decide prepare consider going will",
    "emotion": "feel happy sad excited worried grateful proud stress emotion mood",
}

_GV = None


def glove():
    global _GV
    if _GV is None:
        words, vecs = [], []
        with open(ROOT + "/data/glove/glove.6B.100d.txt", encoding="utf-8",
                  errors="ignore") as fh:
            for i, line in enumerate(fh):
                if i >= 60000:
                    break
                p = line.rstrip().split(" ")
                if len(p) != 101:
                    continue
                words.append(p[0])
                vecs.append(np.asarray(p[1:], dtype="float32"))
        M = np.vstack(vecs)
        M /= (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
        _GV = ({w: i for i, w in enumerate(words)}, M)
    return _GV


def prototypes():
    idx, M = glove()
    P = {}
    for k, ws in SEEDS.items():
        ids = [idx[w] for w in ws.split() if w in idx]
        v = M[ids].mean(axis=0)
        P[k] = v / (np.linalg.norm(v) + 1e-9)
    return P


def type_of(word, P):
    """Graded read-out: (class, sim) or (None, sim) when ambiguous/below floor."""
    idx, M = glove()
    if word not in idx:
        return None, 0.0
    v = M[idx[word]]
    sims = sorted(((float(v @ p), k) for k, p in P.items()), reverse=True)
    best_s, best_k = sims[0]
    second_s = sims[1][0]
    if best_s < TAU or (best_s - second_s) < MARGIN:
        return None, best_s
    return best_k, best_s


def build(utts):
    recs, speakers = [], set()
    for spk, txt, sess, dt in utts:
        o = (spk or "user").lower()
        speakers.add(o)
        for piece in [txt] + [p.strip() for p in re.split(
                r"(?<=[.!?;])\s+|\s+[—–-]\s+|,\s+and\s+", txt) if p and p.strip()]:
            t = toks(piece)
            if 3 <= len(t) <= CAP:
                recs.append({"owner": o, "text": piece, "tk": t,
                             "st": [stem(w) for w in t]})
    return recs, speakers


def main():
    P = prototypes()
    data = json.load(open(ROOT + "/data/benchmarks_external/locomo10.json", encoding="utf-8"))
    convs = [int(x) for x in os.environ.get("EAB_CONVS", "5,6,7,8,9").split(",")]
    boosts = [float(x) for x in os.environ.get("EAB_W", "0,0.5,1,2").split(",")]
    penal = float(os.environ.get("EAB_PEN", "0.5"))
    hits = {w: 0 for w in boosts}
    typed_vals = 0
    total_vals = 0
    nq = 0
    for si in convs:
        s = data[si]
        conv, utts, n, spk = s["conversation"], [], 1, set()
        while f"session_{n}" in conv:
            dt = conv.get(f"session_{n}_date_time", "")
            for t in conv[f"session_{n}"]:
                if t.get("text"):
                    o = t.get("speaker", "").lower()
                    utts.append((o, t["text"], n, dt))
                    spk.add(o)
            n += 1
        recs, speakers = build(utts)
        for r in recs:                       # type every clause ONCE
            types = []
            for w in r["tk"]:
                c, _ = type_of(w, P)
                if c:
                    types.append(c)
                total_vals += 1
                typed_vals += 1 if c else 0
            r["types"] = types
        for q in s["qa"]:
            if q.get("category") not in (1, 4) or q.get("answer") is None:
                continue
            low = q["question"].lower()
            owner = next((x for x in sorted(speakers) if re.search(rf"\b{x}\b", low)), "")
            if not owner:
                continue
            pool = [r for r in recs if r["owner"] == owner]
            if not pool:
                continue
            gold = str(q["answer"]).lower().strip()
            qs = [stem(w) for w in toks(q["question"]) if w != owner]
            klass = match_class(q["question"]) or None
            if klass is None:                # type the question's own words
                for w in toks(q["question"]):
                    c, _ = type_of(w, P)
                    if c:
                        klass = c
                        break
            bm = BM25([r["st"] for r in pool])
            base = np.array([bm.score(qs, i) for i in range(len(pool))])
            bonus = np.zeros(len(pool))
            pen = np.zeros(len(pool))
            if klass:
                for i, r in enumerate(pool):
                    if klass in r["types"]:
                        bonus[i] = 1.0
                    elif r["types"]:
                        pen[i] = 1.0          # typed as something else: violation
            nq += 1
            for w in boosts:
                if w == 0:
                    idx_best = int(np.argmax(base))
                elif w == -1:                 # HARD ADMISSIBILITY FILTER
                    keep = [i for i, r in enumerate(pool) if klass in r["types"]]
                    idx_best = (int(max(keep, key=lambda i: base[i])) if keep
                                else int(np.argmax(base)))
                else:
                    idx_best = int(np.argmax(base + w * bonus - penal * pen))
                if gold and gold in pool[idx_best]["text"].lower():
                    hits[w] += 1
    print(f"\nPrototype J  convs={convs} cap={CAP} n={nq} tau={TAU} margin={MARGIN} pen={penal}")
    print(f"  typed tokens: {typed_vals}/{total_vals} ({typed_vals/max(total_vals,1):.2%}) "
          f"-- abstention rate {1-typed_vals/max(total_vals,1):.2%}")
    for w in boosts:
        print(f"  weight {w:<4}: top-1 contains gold {hits[w]}/{nq} ({hits[w]/max(nq,1):.3f})")


if __name__ == "__main__":
    main()
