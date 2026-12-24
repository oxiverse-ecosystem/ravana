"""Does QUOTING the retrieved turns cover the golds, without extracting values at all?

Measured context: value extraction (noun runs 33%, + predicates 37%) and every ranking scheme
(schema 14%, recurrence 7%) cannot answer the 17 conjunction questions. But the golds live inside the
evidence turns as plain substrings. So the question is whether *retrieval* is good enough to surface
turn text that contains them — a strategy that needs no extractor at all, and is closer to what a
person does (recall the occasion, retell it).

Pool = the sentences of the top-k turns the engine's own lexical scorer would pick for the question.
Gate: >= 60% of 57 gold items covered.
"""
import json
import math
import os
import pickle
import re
import sys

ROOT = r"C:/Users/Likhith/Documents/projects/ravana"
for p in (ROOT + "/ravana/src", ROOT):
    sys.path.insert(0, p)

STOP = set("""a an the and or but if then than of to in on at for from by as with about what which who whom
when where why how does do did has have had is are was were be been being i we you he she it they them its
their his her my our this that these those some any much many very really so too just also still even only
all both each every not no yes""".split())


def toks(s):
    return [w for w in re.findall(r"[a-z0-9]+", str(s).lower()) if w not in STOP and len(w) > 2]


def gold_items(g):
    parts = [p.strip(" .;") for p in re.split(r",\s*|\s+and\s+", g)]
    return [p for p in parts if len(p) >= 2] if len(parts) >= 3 else []


def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))


def main() -> int:
    snap = pickle.load(open(ROOT + "/scratch/locomo_snap/replay_snapshot.pkl", "rb"))
    recs = snap["stores"]["index"].records
    base = {json.loads(l)["case_id"]: json.loads(l)
            for l in open(ROOT + "/scratch/f0_replay2.jsonl", encoding="utf-8")}

    # BM25 over the owner's turns
    N = len(recs)
    df = {}
    for r in recs:
        for w in set(toks(r.get("text"))):
            df[w] = df.get(w, 0) + 1
    avgdl = sum(len(toks(r.get("text"))) for r in recs) / max(N, 1)

    def bm25(q_terms, text, k1=1.2, b=0.75):
        tl = toks(text)
        if not tl:
            return 0.0
        s = 0.0
        for t in q_terms:
            if t not in df:
                continue
            f = tl.count(t)
            if not f:
                continue
            idf = math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * len(tl) / avgdl))
        return s

    # retrieval ceiling: does the ENGINE's scorer even rank the evidence turn near the top?
    conv = json.load(open(ROOT + "/data/benchmarks/locomo/locomo10.json", encoding="utf-8"))[0]["conversation"]
    turn_txt = {}
    for i in range(1, 25):
        for j, t in enumerate(conv.get(f"session_{i}") or [], 1):
            turn_txt[f"D{i}:{j}"] = norm(t.get("text", ""))
    for k in (5, 8, 20):
        hit = tot_q = 0
        for r in base.values():
            q = r["question"]
            owner = next((c for c in ("caroline", "melanie") if c in q.lower()), None)
            if not owner:
                continue
            evs = [turn_txt.get(e, "") for e in (r.get("gold_evidence") or [])]
            evs = [e for e in evs if e]
            if not evs:
                continue
            tot_q += 1
            qt = toks(q)
            pool = [x for x in recs if x.get("owner") == owner]
            ranked = sorted(pool, key=lambda x: -bm25(qt, x.get("text")))[:k]
            blob = " ".join(norm(x.get("text")) for x in ranked)
            if any(e[:60] in blob for e in evs):
                hit += 1
        print(f"evidence-turn recall@{k}: {hit}/{tot_q} questions ({100 * hit / max(tot_q, 1):.0f}%)")

    for k in (5, 8, 20):
        tot = strict = relaxed = 0
        for r in base.values():
            items = gold_items(r["gold"])
            if not items:
                continue
            q = r["question"]
            owner = next((c for c in ("caroline", "melanie") if c in q.lower()), None)
            if not owner:
                continue
            qt = toks(q)
            pool = [x for x in recs if x.get("owner") == owner]
            ranked = sorted(pool, key=lambda x: -bm25(qt, x.get("text")))[:k]
            blob = " ".join(norm(x.get("text")) for x in ranked)
            for it in items:
                tot += 1
                if norm(it) and norm(it) in blob:
                    strict += 1
                iw = set(toks(it))
                if iw and len(iw & set(toks(blob))) / len(iw) >= 0.5:
                    relaxed += 1
        print(f"quote top-{k}: strict {strict}/{tot} ({100*strict/max(tot,1):.0f}%) | "
              f"content-word>=50% {relaxed}/{tot} ({100*relaxed/max(tot,1):.0f}%)")

    for k in (3, 5, 8):
        tot = covered = 0
        for r in base.values():
            items = gold_items(r["gold"])
            if not items:
                continue
            q = r["question"]
            owner = next((c for c in ("caroline", "melanie") if c in q.lower()), None)
            if not owner:
                continue
            qt = toks(q)
            pool = [x for x in recs if x.get("owner") == owner]
            ranked = sorted(pool, key=lambda x: -bm25(qt, x.get("text")))[:k]
            blob = " ".join(norm(x.get("text")) for x in ranked)
            for it in items:
                tot += 1
                if norm(it) and norm(it) in blob:
                    covered += 1
        _unused = (covered, tot)  # kept for the legacy line below
        print(f"quote top-{k} turns: gold items covered {covered}/{tot} "
              f"({100 * covered / max(tot, 1):.0f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
