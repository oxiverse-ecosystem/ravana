"""Prototype G: QUESTION FRAME -> EXPECTED ANSWER FRAME (type compatibility).

The semantic-arm result (both induced and pretrained vectors flat at 73/73/73/72)
has a specific explanation: the literal-match clause wins BM25 no matter how good the
vectors are. For "what is Caroline's identity" the distractor is *"Painting helps me
explore my identity"* — it contains the question word, but its filler is an effect of
an activity, not a STATE of Caroline. Similarity cannot reject it; a FRAME constraint
can.

docs/BRAIN_ANSWER_COMPOSITION.md, QuestionFrame -> answer_type: a question asserts an
expected form for its answer ('what is X's Y' expects a predicate nominal; 'what did
X do' expects an event; 'what does X have' expects an object). A candidate whose form
does not match the expected answer type is inadmissible regardless of its lexical
score.

This prototype implements that as a hard filter plus a small bonus, and measures it
against the identical BM25 arm with the identical 12-token cap, on held-out
dialogues 5-9.
"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, r"C:/Users/Likhith/Documents/projects/ravana/scratch")
from eab_bm25 import ATTRS, BM25, match_class, stem, toks  # noqa: E402

ROOT = r"C:/Users/Likhith/Documents/projects/ravana"
CAP = int(os.environ.get("EAB_MAXTOK", "12"))
COPULA = re.compile(r"\b(?:am|is|are|was|were|'m|'re)\b", re.I)
EVENT = re.compile(r"\b(?:went|go|did|made|paint|painted|ran|run|took|came|started|"
                   r"applied|joined|visited|camped|hiked|read|wrote|bought|met|"
                   r"attended|celebrated|passed|got|spent|moved)\b", re.I)


def qtype(question: str) -> str:
    q = question.lower().strip()
    if re.match(r"^(what|who)\s+(is|are|was|were)\b", q):
        return "attr_copula"          # what is X's identity / who is X
    if re.match(r"^where\b", q):
        return "location"
    if re.match(r"^what\s+did\b|^what\s+does\b|^what\s+has\b|^what\s+have\b", q):
        return "event"
    if re.match(r"^what\b", q):
        return "thing"
    return "other"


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


def admissible(kind: str, clause: str) -> bool:
    """Does this clause have the FORM the question expects its answer to have?"""
    if kind == "attr_copula":
        return bool(COPULA.search(clause))          # a predicate nominal
    if kind == "event":
        return bool(EVENT.search(clause)) or bool(COPULA.search(clause))
    return True


def main():
    data = json.load(open(ROOT + "/data/benchmarks_external/locomo10.json", encoding="utf-8"))
    idx = [int(x) for x in os.environ.get("EAB_CONVS", "5,6,7,8,9").split(",")]
    arms = {"bm25": 0, "bm25+frame": 0, "frame_only": 0}
    per_type = {}
    n_q = 0
    for si in idx:
        sample = data[si]
        conv, utts, n = sample["conversation"], [], 1
        while f"session_{n}" in conv:
            for t in conv[f"session_{n}"]:
                if t.get("text"):
                    utts.append((t.get("speaker", ""), t["text"], n,
                                 conv.get(f"session_{n}_date_time", "")))
            n += 1
        recs, speakers = build(utts)
        for q in sample["qa"]:
            if q.get("category") not in (1, 4) or q.get("answer") is None:
                continue
            low = q["question"].lower()
            owner = next((sp for sp in sorted(speakers) if re.search(rf"\b{re.escape(sp)}\b", low)), "")
            if not owner:
                continue
            pool = [r for r in recs if r["owner"] == owner and len(r["tk"]) <= CAP]
            if not pool:
                continue
            gold = str(q["answer"]).lower().strip()
            qs = [stem(w) for w in toks(q["question"]) if w != owner]
            klass = match_class(q["question"])
            bm = BM25([r["st"] for r in pool])
            base = np.array([bm.score(qs, i) for i in range(len(pool))], dtype=float)
            if klass:
                members = {stem(c) for c in ATTRS[klass][1]}
                for i, r in enumerate(pool):
                    if any(stem(w) in members for w in r["tk"]):
                        base[i] += 1.5
            kind = qtype(q["question"])
            frame = np.array([1.0 if admissible(kind, r["text"]) else 0.0 for r in pool])
            n_q += 1
            picks = {
                "bm25": int(np.argmax(base)),
                "bm25+frame": int(np.argmax(base + 1.2 * frame)),
                "frame_only": int(np.argmax(base * frame if frame.any() else base)),
            }
            for k, i in picks.items():
                if gold and gold in pool[i]["text"].lower():
                    arms[k] += 1
            d = per_type.setdefault(kind, [0, 0])
            d[0] += 1
            if gold and gold in pool[picks["bm25+frame"]]["text"].lower():
                d[1] += 1
    print(f"\nPrototype G  convs={idx} cap={CAP} questions={n_q}")
    for k, v in arms.items():
        print(f"  {k:12s}: top-1 contains gold {v}/{n_q} ({v/max(n_q,1):.3f})")
    print("  by question type (bm25+frame):")
    for k, (n, h) in sorted(per_type.items()):
        print(f"    {k:12s} n={n:3d} hit={h:3d} ({h/max(n,1):.2f})")


if __name__ == "__main__":
    main()
