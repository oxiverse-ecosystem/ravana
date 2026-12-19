"""Prototype E: minimal-span answer assembly (the metric fix).

Why
---
The learned reranker's apparent +15 items vanished under a length cap (uncapped
82->97/560, <=12 tokens 71->72/560). The model had learned `log_len` positive: a
LONGER clause is more likely to CONTAIN the gold substring, and our exact-substring
grader pays for that. LoCoMo's own metric is token-F1 (and an LLM judge), both of
which penalise padding, so the substring proxy was rewarding verbosity.

This prototype answers with a MINIMAL extracted span instead of the whole clause,
and reports exact + F1 side by side so the trade-off is visible rather than hidden.
Answer-assembly rule (from docs/BRAIN_ANSWER_COMPOSITION.md, `AnswerAssembler`):
emit the minimal NP of the filler for the role the question asks about; never emit
the source sentence.

Measured comparison is clause vs span on the same selected evidence, so any delta is
attributable to the assembler alone.
"""
from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, r"C:/Users/Likhith/Documents/projects/ravana/scratch")
from eab_bm25 import BM25, match_class, stem, toks  # noqa: E402

ROOT = r"C:/Users/Likhith/Documents/projects/ravana"
VERBS = {stem(w) for w in
         "research paint run go move live love enjoy work study adopt plan want hope "
         "collect have buy make start begin visit travel camp hike read write play sing "
         "dance cook volunteer mentor apply interview pass celebrate feel think know".split()}
BOUND = re.compile(r"\s+(?:and|or|but|because|when|where|which|that|if|while|since|so)\s+"
                   r"|\s*[—–-]\s*|[,;.]", re.I)
DET = {"a", "an", "the", "some", "any", "my", "our", "their", "his", "her", "i", "i'm"}


def minimal_span(clause: str, question: str) -> str:
    """Extract the filler NP the question asks for, from the selected clause."""
    qt = [stem(w) for w in toks(question)]
    tk = re.findall(r"[a-zA-Z']+", clause)
    low = [w.lower() for w in tk]
    # 1) if the question names a verb and it occurs here, the answer is what follows
    for i, w in enumerate(low):
        if stem(w) in VERBS and any(stem(q)[:5] == stem(w)[:5] for q in qt):
            span = " ".join(tk[i + 1:i + 9])
            span = BOUND.split(span, maxsplit=1)[0].strip()
            span = " ".join(x for x in span.split() if x.lower() not in DET)
            if span:
                return span
    # 2) otherwise the longest run of content words (the clause's own head phrase)
    best, cur = [], []
    for w in tk:
        if w.lower() in DET:
            if cur and len(" ".join(cur)) > len(" ".join(best)):
                best = cur
            cur = []
        else:
            cur.append(w)
    if len(" ".join(cur)) > len(" ".join(best)):
        best = cur
    return " ".join(best[:9]) or clause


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


def best_clause(question, recs, speakers):
    low = question.lower()
    owner = next((sp for sp in sorted(speakers) if re.search(rf"\b{re.escape(sp)}\b", low)), "")
    if not owner:
        return None
    pool = [r for r in recs if r["owner"] == owner and len(r["tk"]) >= 3]
    if not pool:
        return None
    klass = match_class(question)
    q = [stem(w) for w in toks(question) if w != owner]
    bm = BM25([r["st"] for r in pool])
    scored = []
    for i, r in enumerate(pool):
        s = bm.score(q, i)
        if klass and any(stem(w) in {stem(c) for c in
                                    __import__("eab_bm25").ATTRS[klass][1]} for w in r["tk"]):
            s += 1.5
        scored.append((s, r))
    scored.sort(key=lambda x: -x[0])
    return scored[0][1]["text"] if scored[0][0] >= 2.0 else None


def main():
    sys.path.insert(0, ROOT + "/scripts")
    from eval_longmem import grade
    data = json.load(open(ROOT + "/data/benchmarks_external/locomo10.json", encoding="utf-8"))
    limit = int(os.environ.get("EAB_LIMIT", "10"))
    want = {int(c) for c in os.environ.get("EAB_CATS", "1,4").split(",")}
    arms = {"clause": [0, 0.0, 0.0], "span": [0, 0.0, 0.0]}   # n, exact, f1
    samples = []
    for si, sample in enumerate(data[:limit]):
        conv, utts, n = sample["conversation"], [], 1
        while f"session_{n}" in conv:
            for t in conv[f"session_{n}"]:
                if t.get("text"):
                    utts.append((t.get("speaker", ""), t["text"], n,
                                 conv.get(f"session_{n}_date_time", "")))
            n += 1
        recs, speakers = build(utts)
        for q in sample["qa"]:
            if q.get("category") not in want or q.get("answer") is None:
                continue
            cl = best_clause(q["question"], recs, speakers)
            if not cl:
                continue
            sp = minimal_span(cl, q["question"])
            for name, resp in (("clause", cl), ("span", sp)):
                ex, f1 = grade(resp, q["answer"])
                arms[name][0] += 1
                arms[name][1] += ex
                arms[name][2] += f1
            if len(samples) < int(os.environ.get("EAB_SAMPLES", "6")):
                samples.append((q["question"], q["answer"], cl, sp))
    print(f"\nPrototype E (clause vs minimal span) limit={limit} cats={sorted(want)}")
    for k, (n, e, f) in arms.items():
        print(f"  {k:6s} n={n:4d} exact={e/max(n,1):.3f}  f1={f/max(n,1):.3f}")
    for q_, g_, c_, s_ in samples:
        print("  Q", q_[:58], "| G", str(g_)[:28])
        print("     clause:", c_[:70])
        print("     span  :", s_[:70])


if __name__ == "__main__":
    main()
