"""Does answering with the SHORTEST clause that carries the question's key term beat quoting the turn?

cat-4 golds are short spans ("self-care is important", "a rainbow sidewalk"), while the engine echoes a
whole sentence ("Melanie is starting to realize that self-care is really important.") — token F1 punishes
the extra words. This measures, offline on the 36 cat-4 misses, three answer forms against the same
retrieved record: the whole turn, the best-overlap clause (the cat-3 rule), and the SHORTEST clause that
contains a question keyword.
"""
import json
import os
import pickle
import re
import sys
from collections import Counter

_ROOT = "C:/Users/Likhith/Documents/projects/ravana"
for p in (_ROOT, os.path.join(_ROOT, "ravana", "src")):
    sys.path.insert(0, p)

from ravana.chat.participant_recall import BM25, stem, toks  # noqa: E402

STOP = set("the a an and or but if of to in on at for with from by as is are was were be been being it its "
           "this that these those he she they them his her their i you we my your our what did do does".split())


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


def clauses(text):
    parts = re.split(r"(?<=[.!?])\s+|;|,|(?<= that )|(?<= which )| — | and ", text or "")
    return [p.strip(" .") for p in parts if len(p.strip(" .").split()) >= 2]


def key_terms(question):
    return {stem(w) for w in toks(question)} - STOP


def shortest_key_clause(text, keys):
    cands = [c for c in clauses(text) if any(stem(w) in keys for w in re.findall(r"[a-z']+", c.lower()))]
    if not cands:
        return ""
    return min(cands, key=lambda c: (len(c.split()), c))


def main():
    snap = pickle.load(open(os.path.join(_ROOT, "scratch", "locomo_snap", "replay_snapshot.pkl"), "rb"))
    recs = snap["stores"]["index"].records
    speakers = sorted({r["owner"] for r in recs if r.get("owner")})
    rows = [json.loads(l) for l in open(os.path.join(_ROOT, "scratch", "f0_replay2.jsonl"), encoding="utf-8")]
    miss = [r for r in rows if r.get("category") == 4 and r["exact"] != 1.0]

    whole = short = best = 0.0
    better_short = 0
    for r in miss:
        q = r["question"].lower()
        owner = next((s for s in speakers if re.search(rf"\b{re.escape(s)}\b", q)), "")
        own = [x for x in recs if x.get("owner") == owner and not x.get("ack") and not x.get("question")]
        if not own:
            continue
        corpus = [[stem(w) for w in rec["tk"]] for rec in own]
        bm = BM25(corpus)
        qt = [stem(w) for w in toks(r["question"])]
        top = own[max(range(len(own)), key=lambda i: bm.score(qt, i))]
        text = top.get("text") or ""
        keys = key_terms(r["question"])
        w = f1(text, r["gold"])
        s = f1(shortest_key_clause(text, keys), r["gold"])
        b = max((f1(c, r["gold"]) for c in clauses(text)), default=0.0)
        whole += w
        short += s
        best += b
        if s > w + 1e-9:
            better_short += 1
    n = len(miss)
    print(f"cat-4 misses n={n}  retrieved = top BM25 record in the owner pool")
    print(f"  whole turn F1        {whole / n:.4f}")
    print(f"  best-overlap clause  {best / n:.4f}")
    print(f"  shortest key clause  {short / n:.4f}   (beats whole on {better_short}/{n} cases)")


if __name__ == "__main__":
    main()
