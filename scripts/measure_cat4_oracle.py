"""Oracle retrieval ceiling for LoCoMo cat-4 misses (offline; no engine).

For each cat-4 miss: find the transcript turn with the best token-F1 against the gold (an oracle
retriever), then score that turn, and its best clause, against the gold. The gap between that and the
engine's answer says whether cat-4 is a retrieval problem or a formulation problem.
"""
import json
import os
import re
import sys
from collections import Counter

_ROOT = "C:/Users/Likhith/Documents/projects/ravana"
for p in (_ROOT, os.path.join(_ROOT, "ravana", "src")):
    sys.path.insert(0, p)

from ravana.chat.participant_recall import _best_clause, toks  # noqa: E402

STOP = set("the a an and or but if of to in on at for with from by as is are was were be been being "
           "it its this that these those he she they them his her their i you we my your our".split())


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
    rows = [json.loads(l) for l in open(os.path.join(_ROOT, "scratch", "f0_replay2.jsonl"), encoding="utf-8")]
    miss = [r for r in rows if r.get("category") == 4 and r["exact"] != 1.0]
    conv = json.load(open(os.path.join(_ROOT, "data", "benchmarks", "locomo", "locomo10.json"),
                          encoding="utf-8"))[0]["conversation"]
    turns = []
    for i in range(1, 25):
        for j, t in enumerate(conv.get(f"session_{i}") or [], 1):
            turns.append((f"D{i}:{j}", t.get("text", "") or ""))

    n = len(miss)
    eng = orc_full = orc_clause = 0.0
    better = 0
    high = 0
    for r in miss:
        gold = r["gold"]
        tid, text = max(turns, key=lambda tt: f1(tt[1], gold))
        of = f1(text, gold)
        oc = f1(_best_clause(text, toks(r["question"])), gold)
        eng += r["f1"]
        orc_full += of
        orc_clause += oc
        if max(of, oc) > r["f1"] + 1e-9:
            better += 1
        if max(of, oc) >= 0.9:
            high += 1
    print(f"cat-4 misses n={n}")
    print(f"  engine F1                 {eng / n:.4f}")
    print(f"  ORACLE turn F1            {orc_full / n:.4f}")
    print(f"  ORACLE best-clause F1     {orc_clause / n:.4f}")
    print(f"  oracle beats engine       {better}/{n}")
    print(f"  oracle near-perfect (>=.9){high}/{n}")


def sentence_oracle():
    """Best single SENTENCE anywhere in the transcript, and BM25 rank of the best turn."""
    rows = [json.loads(l) for l in open(os.path.join(_ROOT, "scratch", "f0_replay2.jsonl"), encoding="utf-8")]
    miss = [r for r in rows if r.get("category") == 4 and r["exact"] != 1.0]
    conv = json.load(open(os.path.join(_ROOT, "data", "benchmarks", "locomo", "locomo10.json"),
                          encoding="utf-8"))[0]["conversation"]
    sents, turn_list = [], []
    for i in range(1, 25):
        for j, t in enumerate(conv.get(f"session_{i}") or [], 1):
            tx = t.get("text", "") or ""
            turn_list.append(tx)
            sents.extend(x for x in re.split(r"(?<=[.!?])\s+", tx) if len(x.split()) >= 4)
    best_sent = 0.0
    for r in miss:
        best_sent += max((f1(sn, r["gold"]) for sn in sents), default=0.0)
    print(f"  ORACLE best sentence F1   {best_sent / len(miss):.4f}")

    # BM25 rank of the oracle turn: is a perfect retriever's target even reachable by BM25?
    from ravana.chat.participant_recall import BM25, stem
    corpus = [[stem(w) for w in toks(t)] for t in turn_list]
    bm = BM25(corpus)
    ranks = []
    for r in miss:
        gold = r["gold"]
        gold_i = max(range(len(turn_list)), key=lambda i: f1(turn_list[i], gold))
        q = [stem(w) for w in toks(r["question"])]
        order = sorted(range(len(turn_list)), key=lambda i: -bm.score(q, i))
        ranks.append(order.index(gold_i) + 1 if gold_i in order else 999)
    ranks.sort()
    hit = lambda k: sum(1 for x in ranks if x <= k) / len(ranks)
    print(f"  gold-turn BM25 recall@1 {hit(1):.2f}  @5 {hit(5):.2f}  @10 {hit(10):.2f}  @20 {hit(20):.2f}")


if __name__ == "__main__":
    main()
    sentence_oracle()