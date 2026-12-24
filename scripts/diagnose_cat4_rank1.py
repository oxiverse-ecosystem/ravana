"""cat-4 misses where the gold record is already ranked #1 by the engine's own pool.

If the evidence is ranked first and the answer is still wrong, the retriever is not at fault and the fix
lives downstream (record selection, caption precedence, or phrasing). Prints exactly what the engine
returned next to the record it should have used, so the branch can be named.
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

STOP = set("the a an and or but if of to in on at for with from by as is are were be been being it its "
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

    found = []
    for r in miss:
        q = r["question"].lower()
        owner = next((s for s in speakers if re.search(rf"\b{re.escape(s)}\b", q)), "")
        own = [x for x in recs if x.get("owner") == owner and not x.get("ack") and not x.get("question")]
        if not own:
            continue
        corpus = [[stem(w) for w in rec["tk"]] for rec in own]
        bm = BM25(corpus)
        qt = [stem(w) for w in toks(r["question"])]
        order = sorted(range(len(own)), key=lambda i: -bm.score(qt, i))
        gold_i = max(range(len(own)), key=lambda i: f1(own[i].get("text") or "", r["gold"]))
        if order[0] != gold_i:
            continue
        top = own[order[0]]
        found.append((r, top, own[order[1]] if len(order) > 1 else None))

    print(f"rank-1-but-wrong cat-4 cases: {len(found)}/{len(miss)}")
    for r, top, second in found:
        print(f"\n[{r['case_id']}] strategy={r.get('strategy')} f1={r['f1']:.2f}")
        print(f"  Q  {r['question']}")
        print(f"  G  {r['gold']}")
        print(f"  R  {r['response'][:100]}")
        print(f"  #1 record (session {top.get('session')}, caption={bool(top.get('caption'))}): "
              f"{(top.get('text') or '')[:90]}")
        if second:
            print(f"  #2 record (session {second.get('session')}): {(second.get('text') or '')[:70]}")


if __name__ == "__main__":
    main()
