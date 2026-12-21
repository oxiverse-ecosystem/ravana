"""Merge two type lexicons: WordNet accuracy first, ConceptNet coverage as fallback.

Measured motivation (docs/PLAN_EXTRACTOR_INGESTION.md S1 acceptance):

    ConceptNet-only lexicon   : 28,767 terms, gold-carries-type 33.2%, top-1 61/560
    WordNet-only typer        : gold-carries-type 87.3%,          top-1 73/560

ConceptNet's edge-to-class mapping is noisy (`single -> identity`, because the noun
sense is a record), while WordNet's hypernym+gloss match is accurate but covers less
plain-language vocabulary. The merge takes WordNet's answer where it has one and
ConceptNet's only where WordNet abstains, carrying ConceptNet's graded distribution (so
the reader can still abstain on it).

Usage:
    uv run python scripts/merge_type_lexicons.py --primary weights/type_lexicon.json \
        --out weights/type_lexicon_merged.json
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "ravana", "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from ravana.chat.type_lexicon import TypeLexicon  # noqa: E402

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
_CACHE = {}


def wordnet_type(word: str):
    """(class, score) from WordNet hypernym closure + gloss (the accurate typer)."""
    if word in _CACHE:
        return _CACHE[word]
    from nltk.corpus import wordnet as wn
    votes = {k: 0.0 for k in CLASS_SEEDS}
    syns = []
    for pos in ("n", "a", "s", "v"):
        syns.extend(wn.synsets(word, pos=pos)[:3])
    for s in syns[:6]:
        names, gloss = [], []
        cur = s
        for _ in range(4):
            names.extend(cur.lemma_names())
            gloss.extend([x for x in (cur.definition() or "").lower().split()])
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
    if best_v / tot >= 0.34 and (best_v - second) / tot >= 0.04:
        _CACHE[word] = (best_k, best_v / tot)
    else:
        _CACHE[word] = (None, best_v / tot)
    return _CACHE[word]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", default=os.path.join(ROOT, "weights", "type_lexicon.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "weights",
                                                 "type_lexicon_merged.json"))
    args = ap.parse_args()

    src = TypeLexicon.load(args.primary)
    print(f"conceptnet entries: {len(src.members):,}")
    merged = TypeLexicon()
    from_wn = from_cn = 0
    for word, dist in src.members.items():
        wn_cls, _ = wordnet_type(word)
        if wn_cls:
            merged.observe(word, wn_cls, 3.0)      # WordNet wins where it has an answer
            from_wn += 1
        else:
            for cls, w in dist.items():
                merged.observe(word, cls, max(w, 0.1))
            from_cn += 1
    digest = merged.save(args.out)
    print(f"merged entries   : {len(merged.members):,}  (wordnet {from_wn:,}, "
          f"conceptnet-only {from_cn:,})")
    print(f"manifest sha256  : {digest}")
    print(f"written          : {args.out}")
    for probe in ("pottery", "single", "transgender", "counselor", "camping", "career"):
        print(f"  {probe:12s} -> {merged.distribution(probe)}")


if __name__ == "__main__":
    main()
