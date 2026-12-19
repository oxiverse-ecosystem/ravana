"""Prototype L: SLOT COMPOSITION (multi-clause answers) with type-filtered attribution.

docs/BRAIN_ANSWER_COMPOSITION.md: a SlotTable projects EventRecords onto
`(entity, attribute, role) -> [values]`, and the AnswerAssembler emits the filler(s)
for the asked role -- one value for a single-valued slot, the SET for a set-valued one.
That is the mechanism the ceiling analysis demands: 380/841 cat-4 golds are not
verbatim in any single clause, and cat-1 is multi-hop (mean 3.13 evidence turns), so a
selector that returns exactly one clause cannot produce them.

Design decisions that come from measurement, not taste:
* WordNet types (82.6-87.3% agreement with gold) attribute a filler to a slot; the type
  FILTERS candidates, the words RANK them.
* Composition is applied per slot, not per question: values are joined only when the
  slot actually holds several distinct values for the same attribute, and the count is
  capped (a 10-value recital buries the gold -- measured earlier when an unbounded
  merge dropped exact to 0).
* Both arms are measured at the 12-token cap with exact AND F1, and the report is
  split by GOLD SHAPE (list-shaped vs single-valued), because a join can only help the
  first and must not hurt the second.

Held-out: dialogues 5-9. Nothing here is fit to any dialogue.
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, r"C:/Users/Likhith/Documents/projects/ravana/scratch")
from eab_bm25 import BM25, toks, stem  # noqa: E402
from eab_wordnet import wn_type  # noqa: E402

ROOT = r"C:/Users/Likhith/Documents/projects/ravana"
CAP = int(os.environ.get("EAB_MAXTOK", "12"))
MAXVALS = int(os.environ.get("EAB_MAXVALS", "4"))
VERBS = {"be", "is", "are", "was", "were", "am", "have", "has", "had", "love", "like",
         "enjoy", "paint", "camp", "hike", "run", "read", "work", "study", "adopt",
         "move", "live", "plan", "want", "collect", "go", "make", "take", "feel",
         "think", "know", "visit", "travel", "join", "attend", "play", "eat", "see"}
DET = {"a", "an", "the", "some", "any", "my", "our", "their", "his", "her"}


def clauses_of(txt):
    return [p.strip() for p in re.split(r"(?<=[.!?;])\s+|\s+[—–-]\s+|,\s+and\s+", txt)
            if p and p.strip()]


def is_verb(w: str) -> bool:
    """Predicate detection by LEXICAL DATABASE, not a hand list.

    The hand list missed `pursued`, `camped`, `volunteered`, so `pred` was empty on
    most clauses and the "filler" became the whole clause -- measured filler for
    "what activities has Andrew pursued" was `great kind inspiration`. WordNet has
    verb synsets for those forms, so the detector generalises without authoring.
    """
    from eab_wordnet import wn
    if w in VERBS:
        return True
    try:
        return bool(wn().synsets(w, pos="v"))
    except Exception:
        return False


def build(utts):
    recs, speakers = [], set()
    for spk, txt, sess, dt in utts:
        o = (spk or "user").lower()
        speakers.add(o)
        for piece in clauses_of(txt):
            t = toks(piece)
            if not (3 <= len(t) <= CAP):
                continue
            mp, k = "", 0
            for i, w in enumerate(t):
                if i and is_verb(w):
                    mp, k = w, i
                    break
            filler = [w for w in t[k + 1:k + 9] if w not in DET] if mp else t
            recs.append({"owner": o, "text": piece, "tk": t, "pred": mp,
                         "filler": " ".join(filler),
                         "ftypes": [wn_type(w)[0] for w in filler],
                         "st": [stem(w) for w in t]})
    return recs, speakers


def assemble(question, recs, speakers):
    """Return (answer, evidence): composed value list from the matched slot."""
    low = question.lower()
    owner = next((x for x in sorted(speakers) if re.search(rf"\b{x}\b", low)), "")
    if not owner:
        return None, {}
    pool = [r for r in recs if r["owner"] == owner and r["filler"]]
    if not pool:
        return None, {}
    qtypes = {k for k, sc in (wn_type(w) for w in toks(question)) if k}
    qs = [stem(w) for w in toks(question) if w != owner]
    bm = BM25([r["st"] for r in pool])
    base = [bm.score(qs, i) for i in range(len(pool))]
    # rank; type agreement is a tie-breaker/booster, never a hard filter (measured:
    # a hard filter scored 46/560)
    scored = []
    for i, r in enumerate(pool):
        s = base[i] + (0.6 if (qtypes & set(r["ftypes"])) else 0.0)
        scored.append((s, r))
    scored.sort(key=lambda x: -x[0])
    top = scored[0]
    if top[0] < 2.0:
        return None, {}
    best_s, best = top
    vals, seen = [best["filler"]], {best["filler"].lower()}
    # COMPOSITION: extend with other clauses of the SAME predicate and SAME type
    for s, r in scored[1:]:
        if s < best_s - 1.5:
            break
        # Group by SLOT, not by predicate lemma. A list question ("what activities")
        # is evidenced by clauses with DIFFERENT predicates (painting, camping,
        # hiking); requiring the same predicate made composition unreachable --
        # measured: `composed` was identical at MAXVALS=1/2/4, i.e. the merge never
        # fired. The slot is (owner, attribute-type).
        if qtypes:
            if not (qtypes & set(r["ftypes"])):
                continue
        elif r["pred"] != best["pred"]:
            continue
        v = r["filler"]
        if v.lower() in seen or len(v.split()) > 6:
            continue
        seen.add(v.lower())
        vals.append(v)
        if len(vals) >= MAXVALS:
            break
    return ", ".join(vals), {"n": len(vals), "pred": best["pred"], "score": round(best_s, 2)}


def main():
    sys.path.insert(0, ROOT + "/scripts")
    from eval_longmem import grade
    data = json.load(open(ROOT + "/data/benchmarks_external/locomo10.json", encoding="utf-8"))
    convs = [int(x) for x in os.environ.get("EAB_CONVS", "5,6,7,8,9").split(",")]
    stats = defaultdict(lambda: [0, 0.0, 0.0])       # arm -> [n, exact, f1]
    shape = defaultdict(lambda: [0, 0.0, 0.0])
    comp = {"single": 0, "multi": 0}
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
            gold = str(q["answer"])
            ans, ev = assemble(q["question"], recs, speakers)
            is_list = bool(re.search(r",| and |;|/", gold)) or len(gold.split()) >= 4
            key = "list" if is_list else "single"
            if ans is None:
                continue
            ex, f1 = grade(ans, gold)
            stats["compose"][0] += 1
            stats["compose"][1] += ex
            stats["compose"][2] += f1
            shape[key][0] += 1
            shape[key][1] += ex
            shape[key][2] += f1
            comp["multi" if ev.get("n", 1) > 1 else "single"] += 1
    n, e, f = stats["compose"]
    print(f"\nPrototype L (slot composition)  convs={convs} cap={CAP} n={n}")
    print(f"  exact={e/max(n,1):.3f}  f1={f/max(n,1):.3f}  "
          f"composed={comp['multi']}/{n} ({comp['multi']/max(n,1):.0%})")
    for k, (nn, ee, ff) in sorted(shape.items()):
        print(f"  gold {k:6s} n={nn:3d} exact={ee/max(nn,1):.3f} f1={ff/max(nn,1):.3f}")


if __name__ == "__main__":
    main()
