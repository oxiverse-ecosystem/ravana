"""Final combination test: candidates from the top-20 retrieved turns, ranked by corpus schema.

Every single-source lever has been measured and failed. This asks whether the two things that did
something — retrieval breadth and corpus-learned typing — compose: take the owner's values only from
the 20 turns the engine's lexical scorer likes for the question, then keep the 8 the corpus says belong
to the question's frame.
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

from ravana.chat.noun_class import learn_noun_class, value_phrases  # noqa: E402
from ravana.chat.corpus_schema import CorpusSchema  # noqa: E402

STOP = set("""a an the and or but if then than of to in on at for from by as with about what which who whom
when where why how does do did has have had is are was were be been being i we you he she it they them its
their his her my our this that these those some any much many very really so too just also still even only
all both each every not no yes""".split())


def toks(s):
    return [w for w in re.findall(r"[a-z0-9]+", str(s).lower()) if w not in STOP and len(w) > 2]


def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))


def gold_items(g):
    parts = [p.strip(" .;") for p in re.split(r",\s*|\s+and\s+", g)]
    return [p for p in parts if len(p) >= 2] if len(parts) >= 3 else []


def main() -> int:
    snap = pickle.load(open(ROOT + "/scratch/locomo_snap/replay_snapshot.pkl", "rb"))
    recs = snap["stores"]["index"].records
    base = {json.loads(l)["case_id"]: json.loads(l)
            for l in open(ROOT + "/scratch/f0_replay2.jsonl", encoding="utf-8")}
    sch = CorpusSchema.load(ROOT + "/data/corpus_schema.json")
    nouns = learn_noun_class([r.get("text") or "" for r in recs], 1)

    N = len(recs)
    df = {}
    for r in recs:
        for w in set(toks(r.get("text"))):
            df[w] = df.get(w, 0) + 1
    avgdl = sum(len(toks(r.get("text"))) for r in recs) / max(N, 1)

    def bm25(qt, text):
        tl = toks(text)
        if not tl:
            return 0.0
        s = 0.0
        for t in qt:
            f = tl.count(t)
            if not f or t not in df:
                continue
            idf = math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * (f * 2.2) / (f + 1.2 * (1 - 0.75 + 0.75 * len(tl) / avgdl))
        return s

    QSTOP = {"melanie", "caroline", "does", "did", "has", "have", "was", "were", "partake"}

    for pool_k, keep_k in ((20, 8), (20, 12), (40, 12)):
        tot = covered = perfect = 0
        for r in base.values():
            items = gold_items(r["gold"])
            if not items:
                continue
            q = r["question"]
            owner = next((c for c in ("caroline", "melanie") if c in q.lower()), None)
            if not owner:
                continue
            qt = toks(q)
            mine = [x for x in recs if x.get("owner") == owner]
            turns = sorted(mine, key=lambda x: -bm25(qt, x.get("text")))[:pool_k]
            cand = []
            seen = set()
            for t in turns:
                for v in value_phrases(t.get("text") or "", nouns):
                    if v not in seen:
                        seen.add(v)
                        cand.append(v)
            frames = [w for w in re.findall(r"[a-z][a-z'-]{2,}", q.lower())
                      if w not in QSTOP and w not in STOP]
            scored = sorted(((max((sch.score(f, c) for f in frames), default=0.0), c) for c in cand),
                            key=lambda x: -x[0])
            keep = [c for s, c in scored[:keep_k] if s > 0]
            blob = " ".join(norm(v) for v in keep)
            ok = sum(1 for i in items if norm(i) and norm(i) in blob)
            tot += len(items)
            covered += ok
            perfect += (ok == len(items))
        print(f"top-{pool_k} turns -> schema keep {keep_k}: gold items {covered}/{tot} "
              f"({100 * covered / max(tot, 1):.0f}%), fully-correct {perfect}/17")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
