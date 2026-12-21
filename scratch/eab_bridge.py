"""Prototype I: DEFINITIONAL BRIDGING (types learned from the local corpus).

Every similarity/cluster arm was flat. The corpus inspection shows why a definitional
bridge should work where vectors do not: the stored definition of `single` is
"an individual not in a romantic relationship, married, or part of a civil union", and
`hobby` is "a regular activity that is done for enjoyment". So the CORPUS ALREADY
STATES the link between the question word (`relationship`, `activity`) and the value
(`single`, `pottery`) -- it is a typed statement, not a proximity.

Mechanism (docs/BRAIN_TYPE_ACQUISITION.md, type inventory): a value word inherits the
terms of its own definition; a question attribute that appears there is a type match.
This is learned from text, requires no LLM, and no hand-authored class list.

Held-out protocol: dialogues 5-9, 12-token cap, weight swept against the identical
BM25 arm. The definition corpus (data/definitions.jsonl, 595,937 records) is never
built from the benchmark questions or golds.
"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, r"C:/Users/Likhith/Documents/projects/ravana/scratch")
from eab_bm25 import BM25, stem, toks  # noqa: E402

ROOT = r"C:/Users/Likhith/Documents/projects/ravana"
CAP = int(os.environ.get("EAB_MAXTOK", "12"))
STOPW = set("a an the of and or to in on at for with from by that which who whom is are "
            "was were be been being it its this these those as such may can one ones "
            "used use often typically usually something someone person people".split())


def load_defs():
    """concept -> content stems of its stored definition text."""
    defs = {}
    with open(ROOT + "/data/definitions.jsonl", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except Exception:
                continue
            c = (d.get("concept") or "").strip().lower()
            t = d.get("text") or ""
            if not c or not t or c in defs:
                continue
            defs[c] = {stem(w) for w in toks(t) if w not in STOPW}
    return defs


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


def bridge(qstems, rstems, defs):
    """Definitional bridge between the question's attribute words and a clause."""
    s = 0.0
    for vw in rstems:
        d = defs.get(vw) or defs.get(vw + "s")
        if d:
            hit = len(d & qstems)
            if hit:
                s += 1.0 + 0.5 * min(hit, 3)
    for qw in qstems:
        d = defs.get(qw) or defs.get(qw + "s")
        if d:
            hit = len(d & rstems)
            if hit:
                s += 1.0 + 0.5 * min(hit, 3)
    return s


def main():
    defs = load_defs()
    print(f"definitions loaded: {len(defs)} concepts")
    data = json.load(open(ROOT + "/data/benchmarks_external/locomo10.json", encoding="utf-8"))
    convs = [int(x) for x in os.environ.get("EAB_CONVS", "5,6,7,8,9").split(",")]
    weights = [float(x) for x in os.environ.get("EAB_W", "0,0.5,1,2,4").split(",")]
    hits = {w: 0 for w in weights}
    nq = 0
    examples = []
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
            qst = [stem(w) for w in toks(q["question"]) if w != owner]
            bm = BM25([r["st"] for r in pool])
            base = np.array([bm.score(qst, i) for i in range(len(pool))])
            br = np.array([bridge(set(qst), set(r["st"]), defs) for r in pool])
            nq += 1
            for w in weights:
                i = int(np.argmax(base + w * br))
                if gold and gold in pool[i]["text"].lower():
                    hits[w] += 1
            if len(examples) < 6:
                i = int(np.argmax(base + 2.0 * br))
                examples.append((q["question"], q["answer"], pool[i]["text"], float(br[i])))
    print(f"\nPrototype I  convs={convs} cap={CAP} n={nq}")
    for w in weights:
        print(f"  bridge weight {w:<4}: top-1 contains gold {hits[w]}/{nq} "
              f"({hits[w]/max(nq,1):.3f})")
    for q_, g_, t_, b_ in examples:
        print(f"  Q {q_[:56]} | G {str(g_)[:26]} | bridge={b_:.1f} | {t_[:56]}")


if __name__ == "__main__":
    main()
