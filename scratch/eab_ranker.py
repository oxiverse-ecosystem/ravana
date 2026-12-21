"""Prototype D: a LEARNED reranker over the participant index (no LLM).

Why
---
Published component ablations put reranking far ahead of schema: CogCanvas loses
11.5 pp when reranking is removed but only 6.6 pp when graph expansion goes, and a
graph-only configuration reads 14.3; Raw-RAG (naive retrieval + rerank over raw
history) beats agentic memory systems in 6 of 7 settings
(docs/STRUCTURE_VS_READER.md). Locally the same story: the slot table lost to plain
clause BM25 in every configuration (docs/PARTICIPANT_RECALL.md §4c).

So the lever is RANKING, not more structure. This prototype learns a reranker over
the candidate clauses the shipped index already produces, with features that are all
computable without a language model:

    bm25          lexical score of the clause
    coverage      IDF-weighted fraction of the question's content words present
    verb_head     the asked verb is the clause's PREDICATE (first tokens)
    class_match   clause carries a member of the question's attribute class
    value_overlap question content words inside the clause
    recency       session index / max session  (a re-telling updates the slot)
    log_len       clause length (short evidence is a better answer span)
    is_owner      the clause belongs to the asked participant
    entity_hit    the clause mentions the asked participant

Protocol: fit on dialogues 0-4, evaluate on dialogues 5-9 (held out, never fit).
Report BOTH arms on the held-out half — a gain that only exists in-sample is not a
gain.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, r"C:/Users/Likhith/Documents/projects/ravana/scratch")
from eab_bm25 import ATTRS, BM25, match_class, stem, toks  # noqa: E402

ROOT = r"C:/Users/Likhith/Documents/projects/ravana"
VERB_STEMS = {stem(w) for w in
              "research paint run go move live love enjoy work study adopt plan want hope "
              "collect have buy make start begin visit travel camp hike read write play "
              "sing dance cook volunteer mentor apply interview pass celebrate feel think "
              "know".split()}


def build(utts):
    recs, speakers = [], set()
    for spk, txt, sess, dt in utts:
        o = (spk or "user").lower()
        speakers.add(o)
        pieces = [txt] + [p.strip() for p in __import__("re").split(
            r"(?<=[.!?;])\s+|\s+[—–-]\s+|,\s+and\s+", txt) if p and p.strip()]
        seen = set()
        for piece in pieces:
            k = piece.lower().strip()
            if not k or k in seen:
                continue
            seen.add(k)
            t = toks(piece)
            if len(t) < 3:
                continue
            recs.append({"owner": o, "text": piece, "session": sess,
                         "tk": t, "st": [stem(w) for w in t]})
    return recs, speakers


def feats(q, qstems, klass, rec, bm25s):
    tk = set(rec["st"])
    cov = sum(1 for w in qstems if w in tk) / max(len(qstems), 1)
    head = set(rec["st"][:3])
    verb_head = 1.0 if any(len(v) > 3 and v[:5] in {h[:5] for h in head} for v in qstems) else 0.0
    cls = 1.0 if (klass and any(stem(w) in {stem(c) for c in ATTRS[klass][1]}
                                for w in rec["tk"])) else 0.0
    val = len(set(qstems) & tk)
    return [bm25s, cov, verb_head, cls, val, rec["session"] / 20.0,
            np.log1p(len(rec["tk"])), 1.0 if rec["owner"] == rec.get("asked") else 0.0,
            1.0 if rec.get("asked") in tk else 0.0]


def collect(samples, max_q=None):
    X, y, groups = [], [], []
    for si, sample in samples:
        conv, utts, n = sample["conversation"], [], 1
        while f"session_{n}" in conv:
            dt = conv.get(f"session_{n}_date_time", "")
            for t in conv[f"session_{n}"]:
                if t.get("text"):
                    utts.append((t.get("speaker", ""), t["text"], n, dt))
            n += 1
        recs, speakers = build(utts)
        for qi, q in enumerate(sample["qa"]):
            if q.get("answer") is None or q["category"] not in (1, 4):
                continue
            gold = str(q["answer"]).lower().strip()
            low = q["question"].lower()
            owner = next((sp for sp in sorted(speakers)
                          if __import__("re").search(rf"\b{sp}\b", low)), "")
            if not owner:
                continue
            _cap = int(os.environ.get("EAB_MAXTOK", "0"))
            pool = [r for r in recs if r["owner"] == owner] + \
                   [r for r in recs if r["owner"] != owner and owner in r["st"]]
            if _cap:                     # length control: a long clause cannot
                pool = [r for r in pool if len(r["tk"]) <= _cap]
            if not pool:
                continue
            qstems = [stem(w) for w in toks(q["question"]) if w != owner]
            klass = match_class(q["question"])
            bm = BM25([r["st"] for r in pool])
            scores = [bm.score(qstems, i) for i in range(len(pool))]
            order = np.argsort(scores)[::-1][:20]
            for r in pool:
                r["asked"] = owner
            for i in order:
                X.append(feats(q["question"], qstems, klass, pool[i], scores[i]))
                y.append(1 if gold and gold in pool[i]["text"].lower() else 0)
                groups.append((si, qi, i))
    return np.asarray(X, float), np.asarray(y, int), groups


def main():
    data = json.load(open(ROOT + "/data/benchmarks_external/locomo10.json", encoding="utf-8"))
    train_s = [(i, s) for i, s in enumerate(data[:5])]
    test_s = [(i, s) for i, s in enumerate(data[5:], 5)]
    Xtr, ytr, _ = collect(train_s)
    Xte, yte, gte = collect(test_s)
    print(f"train pairs={len(ytr)} positives={int(ytr.sum())}  "
          f"test pairs={len(yte)} positives={int(yte.sum())}")
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr, ytr)

    def evaluate(p, k=1, thr=None):
        best = {}
        for (si, qi, i), prob in zip(gte, p):
            if thr is not None and prob < thr:
                continue
            cur = best.get((si, qi))
            if cur is None or prob > cur[0]:
                best[(si, qi)] = (prob, i)
        return len(best)

    p_te = clf.predict_proba(Xte)[:, 1]
    # per-question top-1 hit under each arm
    bm25_top1 = {}
    model_top1 = {}
    for (si, qi, i), f, prob in zip(gte, Xte, p_te):
        b = f[0]
        if (si, qi) not in bm25_top1 or b > bm25_top1[(si, qi)][0]:
            bm25_top1[(si, qi)] = (b, i)
        if (si, qi) not in model_top1 or prob > model_top1[(si, qi)][0]:
            model_top1[(si, qi)] = (prob, i)
    # a question is "correct" if the clause ranked first CONTAINS the gold: we
    # recompute that from the collected rows
    golds = {}
    for (si, qi, i), f, yy in zip(gte, Xte, yte):
        golds[(si, qi)] = golds.get((si, qi), False) or bool(yy)
    base = sum(1 for k in bm25_top1 if bm25_top1[k][1] in
               {j for (s2, q2, j), y2 in zip(gte, yte) if (s2, q2) == k and y2})
    mdl = sum(1 for k in model_top1 if model_top1[k][1] in
              {j for (s2, q2, j), y2 in zip(gte, yte) if (s2, q2) == k and y2})
    n = len(golds)
    ans = sum(1 for k in model_top1 if model_top1[k][0] >= 0.5)
    print(f"held-out questions={n}  answerable(at least one gold clause)={sum(golds.values())}")
    print(f"  BM25 top-1 contains gold      : {base}/{n}")
    print(f"  learned rerank top-1 contains : {mdl}/{n}")
    print(f"  learned rerank answered (p>=.5): {ans}/{n}")
    print("  weights:", dict(zip(["bm25", "cov", "verb_head", "class", "val", "recency",
                                "log_len", "is_owner", "entity"],
                               np.round(clf.coef_[0], 2))))


if __name__ == "__main__":
    main()
