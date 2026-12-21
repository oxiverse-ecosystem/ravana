"""Prototype M: answer set-seeking questions with an ENUMERATED list from the evidence.

List-shaped golds score 0.000 exact today
(`boardgames, volunteering at pet shelter, wine tasting, growing flowers`) because every
arm so far returns one span. S4 learned the surface markers writers use to enumerate
(`such as`, `including`, `, and`) from 2.48M sentences; this prototype applies them at
answer time:

  set-seeking question  →  find the best evidence clause for the person
                        →  if it contains a coordinate list (marker or bare enumeration)
                        →  emit the items joined by ", "
                        →  else fall back to the single best filler

Measured on held-out dialogues 5-9, 12-token cap, split by gold shape, with the exact
and F1 both reported. The rule is pre-committed: it may only fire on questions whose
wording seeks a set (`activities`, `things`, `places`, `kinds`, `what ... and ...`), never
on single-valued ones.
"""
from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, r"C:/Users/Likhith/Documents/projects/ravana/scratch")
from eab_bm25 import BM25, toks, stem  # noqa: E402

ROOT = r"C:/Users/Likhith/Documents/projects/ravana"
CAP = int(os.environ.get("EAB_MAXTOK", "12"))
SET_CUES = re.compile(r"\b(activities|things|places|kinds|types|hobbies|interests|"
                      r"foods|pets|jobs|book|books|games|sports|music|subjects|"
                      r"what\s+.*\s+and\s+.*)\b", re.I)
ENUM_MARKER = re.compile(r"\b(such as|including|includes|consists of|comprises|"
                         r"like|namely|for example)\b", re.I)
ITEMS = re.compile(r"[,;]\s*(?:and\s+|or\s+)?")


def clause_list(text: str):
    """Return the enumerated items in a clause, or []."""
    m = ENUM_MARKER.search(text)
    seg = text[m.end():] if m else text
    seg = seg.strip(" .")
    if "," not in seg and " and " not in seg:
        return []
    parts = [p.strip(" .;") for p in ITEMS.split(seg) if p.strip(" .;")]
    if not (2 <= len(parts) <= 6):
        return []
    if not all(1 <= len(p.split()) <= 6 for p in parts):
        return []
    return parts


def build(utts):
    recs, speakers = [], set()
    for spk, txt, sess, dt in utts:
        o = (spk or "user").lower()
        speakers.add(o)
        for piece in [txt] + [p.strip() for p in re.split(
                r"(?<=[.!?;])\s+|\s+[—–-]\s+", txt) if p and p.strip()]:
            t = toks(piece)
            if 3 <= len(t) <= CAP * 2:      # lists need room, they are still one span
                recs.append({"owner": o, "text": piece, "tk": t,
                             "st": [stem(w) for w in t]})
    return recs, speakers


def main():
    sys.path.insert(0, ROOT + "/scripts")
    from eval_longmem import grade
    data = json.load(open(ROOT + "/data/benchmarks_external/locomo10.json", encoding="utf-8"))
    convs = [int(x) for x in os.environ.get("EAB_CONVS", "5,6,7,8,9").split(",")]
    shape = {}
    fired = 0
    n_q = 0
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
            gold = str(q["answer"])
            qs = [stem(w) for w in toks(q["question"]) if w != owner]
            bm = BM25([r["st"] for r in pool])
            best = max(range(len(pool)), key=lambda i: bm.score(qs, i))
            clause = pool[best]["text"]
            ans = " ".join(pool[best]["tk"][:12])
            is_set = bool(SET_CUES.search(q["question"]))
            if is_set:
                items = clause_list(clause)
                if items:
                    ans = ", ".join(items)
                    fired += 1
            ex, f1 = grade(ans, gold)
            key = "list" if ("," in gold or " and " in gold or len(gold.split()) >= 4) else "single"
            shape.setdefault(key, [0, 0.0, 0.0])
            shape[key][0] += 1
            shape[key][1] += ex
            shape[key][2] += f1
            n_q += 1
    print(f"\nPrototype M (enumerated answers)  convs={convs} n={n_q} fired={fired}")
    for k, (nn, ee, ff) in sorted(shape.items()):
        print(f"  gold {k:6s} n={nn:3d} exact={ee/max(nn,1):.3f} f1={ff/max(nn,1):.3f}")


if __name__ == "__main__":
    main()
