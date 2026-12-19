"""Prototype C: explicit (owner, attribute) SLOT TABLE, written at encode time.

Why this and not better search
------------------------------
Measured on all 10 LoCoMo dialogues (cats 1 and 4, named-participant questions):

    gold verbatim in the participant's OWN turn      417 / 841  (49.6%)
    gold verbatim only in the other speaker's turn    31 / 841  ( 3.7%)
    gold not verbatim anywhere                       380 / 841  (45.2%)

and the best lexical route (scratch/eab_bm25.py) answers 156/841 = 18.5%. So more
sources buy ~4%; the 49.6% - 18.5% gap is SELECTION, and selection is a naming
problem: the question says `identity` while the evidence says `transgender woman`.

Prototype B therefore searches TEXT for a question word that the evidence may not
contain. This prototype inverts that: at ENCODE time each speaker-owned clause is
reduced to a slot record

    (owner, attribute_class, predicate, value, session, date, clause)

and a question is answered by LOOKING UP a slot, scoring only slots whose class or
predicate the question names, then returning the VALUE (not the sentence). That is
the brain's gist key of (agent, attribute) from docs/BRAIN_ATTRIBUTE_BINDING.md, and
it converts "find a sentence like the question" into "find the filler of a known
slot".

Ablation discipline: the slot table must beat the text route on the SAME split with
the SAME grader, and must not be allowed to answer questions whose class it lacks
(fail-closed), or the comparison is meaningless.
"""
from __future__ import annotations

import collections
import json
import os
import re
import sys

sys.path.insert(0, r"C:/Users/Likhith/Documents/projects/ravana/scratch")

from eab_bm25 import (ATTRS, BM25, STOP, ack_shaped, match_class, stem, toks,  # noqa: E402
                      TIME_WORDS)

VERB_HINTS = set("""research paint run go move live love like enjoy work study adopt plan
want hope collect have buy make start begin visit travel camp hike read write play sing
dance cook volunteer mentor apply interview pass celebrate feel think know""".split())

DET = {"a", "an", "the", "some", "any", "my", "our", "their", "his", "her"}
CUT = re.compile(r"\s+(?:—|–|-|\b(?:which|who|whom|that|when|where|because|cause|if|while|"
                 r"since|although|though|so|but)\b)", re.I)


def slot_records(owner: str, text: str, session: int, date: str):
    """Reduce a speaker-owned clause to (owner, class, pred, value, …) records."""
    for piece in [text] + [p.strip() for p in re.split(
            r"(?<=[.!?;])\s+|\s+[—–-]\s+|,\s+and\s+", text) if p and p.strip()]:
        if ack_shaped(piece):
            continue
        tk = toks(piece)
        if len(tk) < 2:
            continue
        # predicate = first verb-ish token that is not the owner's own name
        j, pred = -1, ""
        for i, w in enumerate(tk[:6]):
            if stem(w) in VERB_HINTS or w.endswith("ing") or w.endswith("ed"):
                j, pred = i, stem(w)
                break
        if j < 0:
            continue
        value = " ".join(tk[j + 1:])
        value = CUT.split(value, maxsplit=1)[0]
        value = " ".join(w for w in value.split() if w not in DET and w not in TIME_WORDS)
        if len(value) < 3:
            continue
        words = value.split()
        if len(words) > 9:
            value = " ".join(words[:9])
        klass = ""
        vt = set(words)
        for k, (_, members) in ATTRS.items():
            if vt & members:
                klass = k
                break
        yield {"owner": owner, "klass": klass, "pred": pred, "value": value,
               "clause": piece, "session": session, "date": date, "tk": tk}


def build_table(utts):
    table = collections.defaultdict(list)      # owner -> [slot]
    speakers = set()
    for spk, txt, sess, dt in utts:
        o = (spk or "user").lower()
        speakers.add(o)
        for rec in slot_records(o, txt, sess, dt):
            table[o].append(rec)
    return table, speakers


def answer(question, table, speakers, floor=1.0):
    low = question.lower()
    owner = next((sp for sp in sorted(speakers) if re.search(rf"\b{re.escape(sp)}\b", low)), "")
    if not owner or not table.get(owner):
        return None, {"why": "no_owner"}
    klass = match_class(question)
    q = [stem(w) for w in toks(question) if w != owner]

    def score(r):
        s = 0.0
        if klass and r["klass"] == klass:
            s += 2.0
        if r["pred"] and any(stem(v)[:5] == r["pred"][:5] for v in q):
            s += 2.5
        vt = set(r["value"].split())
        s += 0.5 * len(set(q) & vt)
        if not s:
            return -1.0
        # later sessions win ties: a re-telling is the current state of the slot
        return s + 0.001 * r["session"]

    # ── STRUCTURE AS AN INDEX, NOT AS A REPLACEMENT FOR TEXT ────────────────
    # Returning the slot VALUE scored 1/70 against 6/70 for plain clause BM25:
    # the value drops the words a grader (and a reader) matches on, and a wrong
    # class then loses the answer outright.  Measured locally, this reproduces
    # the published result that verbatim evidence beats extracted artefacts when
    # the answerer is fixed.  So the slot table FILTERS and BOOSTS; the clause is
    # what gets returned.
    cand = [(r, score(r)) for r in table[owner]]
    cand = [(r, s0) for r, s0 in cand if s0 > 0]
    if not cand:
        return None, {"why": "no_slot_match", "klass": klass}
    bm = BM25([[stem(w) for w in r["tk"]] for r, _ in cand])
    qq = [stem(w) for w in toks(question) if w != owner]
    ranked = sorted(((s0 + bm.score(qq, i), len(r["clause"]), r)
                     for i, (r, s0) in enumerate(cand)), key=lambda x: (-x[0], x[1]))
    best_s, _, best = ranked[0]
    if best_s < floor:
        return None, {"why": "below_floor", "klass": klass, "best": best["clause"][:60]}
    return best["clause"], {"why": "slot_indexed_clause", "klass": klass,
                            "score": round(best_s, 2), "pred": best["pred"],
                            "value": best["value"][:60], "n_slots": len(cand)}


def main():
    root = r"C:/Users/Likhith/Documents/projects/ravana"
    sys.path.insert(0, root + "/scripts")
    from eval_longmem import grade
    limit = int(os.environ.get("EAB_LIMIT", "10"))
    want = {int(c) for c in os.environ.get("EAB_CATS", "1,4").split(",")}
    tot = {c: [0, 0, 0.0, 0] for c in want}
    samples = []
    for si, sample in enumerate(json.load(open(root + "/data/benchmarks_external/locomo10.json",
                                              encoding="utf-8"))[:limit]):
        conv, utts, n = sample["conversation"], [], 1
        while f"session_{n}" in conv:
            dt = conv.get(f"session_{n}_date_time", "")
            for t in conv[f"session_{n}"]:
                if t.get("text"):
                    utts.append((t.get("speaker", ""), t["text"], n, dt))
            n += 1
        table, speakers = build_table(utts)
        for q in sample["qa"]:
            c = q.get("category")
            if c not in want or q.get("answer") is None:
                continue
            resp, ev = answer(q["question"], table, speakers)
            ex, f1 = grade(resp or "", q["answer"])
            tot[c][0] += 1; tot[c][1] += ex; tot[c][2] += f1
            if resp and str(q["answer"]).lower().strip() in resp.lower():
                tot[c][3] += 1
            if len(samples) < int(os.environ.get("EAB_SAMPLES", "8")) and not ex:
                samples.append((q["question"], q["answer"], resp, ev))
    print(f"\nPrototype C (slot table) limit={limit} cats={sorted(want)}")
    for c in sorted(tot):
        n, e, f, g = tot[c]
        print(f"  cat {c}: n={n:3d} exact={e}/{n} ({e/max(n,1):.3f}) f1={f/max(n,1):.3f} "
              f"gold_in_reply={g}/{n}")
    for q_, g_, r_, ev_ in samples:
        print("  Q", q_[:66])
        print("    G", str(g_)[:50], "| A", str(r_)[:60], "|", json.dumps(ev_)[:90])


if __name__ == "__main__":
    main()
