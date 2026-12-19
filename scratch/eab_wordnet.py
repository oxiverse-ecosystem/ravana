"""Prototype K: WordNet-derived attribute types (a real lexical database, no LLM).

The local definition corpus failed the plan's pre-registered falsifier F3: 20k
definition records yielded 3 usable hypernym-typed entries (docs/PLAN_TYPE_ACQUISITION.md
section 4), because those texts are encyclopedic fragments, not `X is a Y` dictionary
definitions.

WordNet is installed offline (117,659 synsets) and is exactly the resource a human has
and a conversation does not: a lexical database of hypernymy plus glosses. This
prototype derives a graded type for a word from

    hypernym closure (up to 4 levels) + gloss words,
    scored against per-class seed vocabulary,

and then asks the two questions that decide the plan:

  1. COVERAGE  -- what fraction of held-out questions get their attribute typed?
  2. AGREEMENT -- of those, how often does the GOLD clause carry the demanded type?
     (baseline for the seeded/GloVe typer was 57.2%)
  3. SELECTION -- does fail-open admissibility move top-1, at the 12-token cap?
"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, r"C:/Users/Likhith/Documents/projects/ravana/scratch")
from eab_bm25 import BM25, toks, stem  # noqa: E402

ROOT = r"C:/Users/Likhith/Documents/projects/ravana"
CAP = int(os.environ.get("EAB_MAXTOK", "12"))

CLASS_SEEDS = {
    "identity": {"woman", "man", "transgender", "gender", "identity", "person", "self",
                 "nonbinary", "gay", "lesbian", "sex", "male", "female"},
    "relationship": {"married", "single", "husband", "wife", "partner", "dating",
                     "engaged", "divorced", "spouse", "marriage", "romance", "couple",
                     "relationship", "union", "romantic"},
    "activity": {"hobby", "activity", "paint", "pottery", "camp", "hike", "run", "swim",
                 "read", "craft", "game", "recreation", "pastime", "pursuit", "leisure"},
    "employment": {"job", "career", "work", "profession", "counsel", "therapist",
                   "employ", "occupation", "office", "salary", "employment", "vocation"},
    "education": {"school", "college", "university", "degree", "study", "student",
                  "class", "course", "major", "certification", "education", "academic"},
    "location": {"city", "town", "country", "state", "home", "hometown", "live", "born",
                 "abroad", "place", "region", "geographic", "location"},
    "family": {"family", "kid", "child", "son", "daughter", "mother", "father",
               "parent", "sister", "brother", "relative", "kin"},
    "possession": {"own", "possess", "buy", "collection", "furniture", "book", "car",
                   "object", "item", "property", "belong"},
    "plan": {"plan", "intend", "hope", "future", "dream", "decide", "prepare",
             "intention", "goal", "aim"},
    "emotion": {"feel", "happy", "sad", "excited", "worry", "grateful", "proud",
                "stress", "emotion", "mood", "feeling", "affect"},
}
TAU = float(os.environ.get("EAB_TAU", "0.34"))
MARGIN = float(os.environ.get("EAB_MARGIN", "0.04"))

_WN = None


def wn():
    global _WN
    if _WN is None:
        from nltk.corpus import wordnet as _w
        _WN = _w
    return _WN


_CACHE = {}


def wn_type(word: str):
    """(class, score) from WordNet hypernym closure + gloss, or (None, 0)."""
    if word in _CACHE:
        return _CACHE[word]
    w = wn()
    votes = {k: 0.0 for k in CLASS_SEEDS}
    syns = []
    for pos in ("n", "a", "s", "v"):
        syns.extend(w.synsets(word, pos=pos)[:3])
    for s in syns[:6]:
        names, gloss = [], []
        cur = s
        for _depth in range(4):
            names.extend(cur.lemma_names())
            gloss.extend(re.split(r"[^a-z]+", (cur.definition() or "").lower()))
            hn = cur.hypernyms()
            if not hn:
                break
            cur = hn[0]
        blob = {x.lower() for x in names} | set(gloss)
        for k, seeds in CLASS_SEEDS.items():
            hits = len(blob & seeds)
            if hits:
                votes[k] += 1.0 + 0.5 * min(hits, 3)
    if not votes or max(votes.values()) <= 0:
        _CACHE[word] = (None, 0.0)
        return _CACHE[word]
    ranked = sorted(votes.items(), key=lambda kv: kv[1], reverse=True)
    best_k, best_v = ranked[0]
    second = ranked[1][1]
    tot = sum(votes.values()) or 1.0
    score = best_v / tot
    out = (best_k, score) if (score >= TAU and (best_v - second) / tot >= MARGIN) else (None, score)
    _CACHE[word] = out
    return out


def build(utts):
    VERBS = {"be", "is", "are", "was", "were", "am", "have", "has", "had", "love",
             "like", "enjoy", "paint", "camp", "hike", "run", "read", "work", "study",
             "adopt", "move", "live", "plan", "want", "collect", "go", "make", "take",
             "feel", "think", "know", "visit", "travel"}
    recs, speakers = [], set()
    for spk, txt, sess, dt in utts:
        o = (spk or "user").lower()
        speakers.add(o)
        for piece in [txt] + [p.strip() for p in re.split(
                r"(?<=[.!?;])\s+|\s+[—–-]\s+|,\s+and\s+", txt) if p and p.strip()]:
            t = toks(piece)
            if not (3 <= len(t) <= CAP):
                continue
            # MAIN PREDICATE + its FILLER. Typing ANY token in the clause is too weak:
            # a clause about adoption mentions 'relationship' in passing. A slot stores
            # the predicate and its filler, and a question asks for that filler.
            mp, k = "", 0
            for i, w in enumerate(t):
                if w in VERBS:
                    mp, k = w, i
                    break
            filler = t[k + 1:k + 9] if mp else t
            recs.append({"owner": o, "text": piece, "tk": t,
                         "st": [stem(x) for x in t], "pred": mp,
                         "types": [wn_type(x)[0] for x in filler],
                         "all_types": [wn_type(x)[0] for x in t]})
    return recs, speakers


def main():
    data = json.load(open(ROOT + "/data/benchmarks_external/locomo10.json", encoding="utf-8"))
    convs = [int(x) for x in os.environ.get("EAB_CONVS", "5,6,7,8,9").split(",")]
    coverage = {"q_typed": 0, "gold_carries": 0, "n": 0, "answerable": 0}
    hits = {"bm25": 0, "admissible": 0}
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
            qs = [stem(x) for x in toks(q["question"]) if x != owner]
            klasses = {}
            for w in toks(q["question"]):
                k, sc = wn_type(w)
                if k:
                    klasses[k] = max(klasses.get(k, 0), sc)
            bm = BM25([r["st"] for r in pool])
            base = np.array([bm.score(qs, i) for i in range(len(pool))])
            nq += 1
            i_bm = int(np.argmax(base))
            if gold and gold in pool[i_bm]["text"].lower():
                hits["bm25"] += 1
            if klasses:
                copular = bool(re.match(r"^(what|who)\s+(is|are|was|were)\b", low))
                keep = []
                for i, r in enumerate(pool):
                    if not any(t in klasses for t in r["types"]):
                        continue
                    if copular and r["pred"] not in {"be", "is", "are", "was", "were", "am"}:
                        continue      # a "what is X's Y" question wants a copula
                    keep.append(i)
                i_ad = int(max(keep, key=lambda i: base[i])) if keep else i_bm
                if gold and gold in pool[i_ad]["text"].lower():
                    hits["admissible"] += 1
            # coverage diagnostics on the answerable subset
            g_recs = [r for r in pool if gold and gold in r["text"].lower()]
            if g_recs:
                coverage["answerable"] += 1
                if klasses:
                    coverage["q_typed"] += 1
                    if any(any(t in klasses for t in r["types"]) for r in g_recs):
                        coverage["gold_carries"] += 1
            if len(examples) < 5 and klasses:
                examples.append((q["question"], q["answer"], list(klasses)[0]))
    print(f"\nPrototype K (WordNet)  convs={convs} cap={CAP} n={nq}")
    print(f"  bm25 top-1 contains gold        : {hits['bm25']}/{nq}")
    print(f"  + fail-open type admissibility  : {hits['admissible']}/{nq}")
    print(f"  answerable={coverage['answerable']}  question typed={coverage['q_typed']}  "
          f"gold carries type={coverage['gold_carries']} "
          f"({coverage['gold_carries']/max(coverage['q_typed'],1):.1%})")
    for q_, g_, k_ in examples:
        print(f"  Q {q_[:52]} | G {str(g_)[:24]} | qtype={k_}")


if __name__ == "__main__":
    main()
