"""What rank does the retriever give the gold record INSIDE the engine's actual candidate pool?

docs/ANALYSIS_CAT4.md measured BM25 over the whole 438-turn transcript, which is not the pool the engine
searches: participant recall scores only the named participant's own turns. If the gold record ranks well
inside that pool, the cat-4 failure is downstream (selection / phrasing), not retrieval — so this measures
the pool-faithful number before any retriever is built.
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
           "this that these those he she they them his her their i you we my your our".split())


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


def main():
    snap = pickle.load(open(os.path.join(_ROOT, "scratch", "locomo_snap", "replay_snapshot.pkl"), "rb"))
    recs = snap["stores"]["index"].records
    speakers = sorted({r["owner"] for r in recs if r.get("owner")})
    rows = [json.loads(l) for l in open(os.path.join(_ROOT, "scratch", "f0_replay2.jsonl"), encoding="utf-8")]
    miss = [r for r in rows if r.get("category") == 4 and r["exact"] != 1.0]

    ranks_owner, ranks_all = [], []
    for r in miss:
        q = r["question"].lower()
        owner = next((s for s in speakers if re.search(rf"\b{re.escape(s)}\b", q)), "")
        gold = r["gold"]

        def pool(rs):
            corpus = [[stem(w) for w in rec["tk"]] for rec in rs]
            bm = BM25(corpus)
            qt = [stem(w) for w in toks(r["question"])]
            order = sorted(range(len(rs)), key=lambda i: -bm.score(qt, i))
            gold_i = max(range(len(rs)), key=lambda i: f1(rs[i].get("text") or "", gold))
            return order.index(gold_i) + 1, f1(rs[gold_i].get("text") or "", gold)

        own = [x for x in recs if x.get("owner") == owner and not x.get("ack") and not x.get("question")]
        if own:
            rk, _ = pool(own)
            ranks_owner.append(rk)
        rk2, _ = pool(recs)
        ranks_all.append(rk2)

    def hit(ranks, k):
        return sum(1 for x in ranks if x <= k) / max(len(ranks), 1)

    print(f"cat-4 misses n={len(miss)}")
    for name, ranks in (("owner-only pool", ranks_owner), ("all records", ranks_all)):
        print(f"  {name:16s} @1 {hit(ranks,1):.2f}  @3 {hit(ranks,3):.2f}  @5 {hit(ranks,5):.2f}  "
              f"@10 {hit(ranks,10):.2f}  @20 {hit(ranks,20):.2f}")


if __name__ == "__main__":
    main()
