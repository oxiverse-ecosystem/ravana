"""S1: build a graded attribute-type lexicon from ConceptNet 5.7 (no LLM).

Reads the raw assertions dump (tab-separated: assertion URI, relation, start, end,
metadata JSON), keeps ENGLISH edges of the relations that state what a thing IS, and
derives a class for each term by matching its hypernym neighbourhood against per-class
seed vocabulary.

Why ConceptNet and not more dialogue statistics
-----------------------------------------------
The type inventory is the one thing a conversation cannot supply: `identity` and
`transgender` never co-occur in 400 turns, and induced vectors were flat
(docs/PARTICIPANT_RECALL.md 4e). ConceptNet states the relation instead of implying it:
`IsA(pottery, craft)`, `HasProperty(single, ...)`. WordNet already lifted
gold-carries-type from 57.2% to 87.3%, so this stage is judged against that number and
against lexicon SIZE (WordNet typed words only where a synset existed; ConceptNet covers
plain-language compounds).

Acceptance (docs/PLAN_EXTRACTOR_INGESTION.md S1): >= 20k typed terms and
gold-carries-type >= 87% on held-out dialogues.

Usage:
    uv run python scripts/ingest_conceptnet.py [--limit-edges 5000000] [--out ...]
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "ravana", "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from ravana.chat.type_lexicon import TypeLexicon  # noqa: E402

RELATIONS = {"/r/IsA", "/r/HasProperty", "/r/PartOf", "/r/AtLocation", "/r/UsedFor",
             "/r/SimilarTo", "/r/FormOf", "/r/DerivedFrom"}
CLASS_SEEDS = {
    "identity": {"woman", "man", "transgender", "gender", "identity", "person", "self",
                 "nonbinary", "gay", "lesbian", "sex", "male", "female", "people"},
    "relationship": {"married", "single", "husband", "wife", "partner", "dating",
                     "engaged", "divorced", "spouse", "marriage", "romance", "couple",
                     "relationship", "union", "romantic", "family_member"},
    "activity": {"hobby", "activity", "paint", "pottery", "camp", "hike", "run", "swim",
                 "read", "craft", "game", "recreation", "pastime", "pursuit", "leisure",
                 "sport", "art", "music"},
    "employment": {"job", "career", "work", "profession", "counsel", "therapist",
                   "employ", "occupation", "office", "salary", "employment", "vocation",
                   "worker", "employee"},
    "education": {"school", "college", "university", "degree", "study", "student",
                  "class", "course", "major", "certification", "education", "academic",
                  "training", "lesson"},
    "location": {"city", "town", "country", "state", "home", "hometown", "live", "born",
                 "abroad", "place", "region", "geographic", "location", "area"},
    "family": {"family", "kid", "child", "son", "daughter", "mother", "father",
               "parent", "sister", "brother", "relative", "kin", "baby"},
    "possession": {"own", "possess", "buy", "collection", "furniture", "book", "car",
                   "object", "item", "property", "belong", "thing", "equipment"},
    "plan": {"plan", "intend", "hope", "future", "dream", "decide", "prepare",
             "intention", "goal", "aim", "ambition"},
    "emotion": {"feel", "happy", "sad", "excited", "worry", "grateful", "proud",
                "stress", "emotion", "mood", "feeling", "affect", "joy", "fear"},
}
MAX_DEPTH = 4
URI = re.compile(r"^/c/en/([^/]+)(?:/.*)?$")


def term(uri: str) -> str:
    m = URI.match(uri or "")
    if not m:
        return ""
    return m.group(1).replace("_", " ").strip().lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(
        ROOT, "data", "conceptnet", "conceptnet-assertions-5.7.0.csv.gz"))
    ap.add_argument("--out", default=os.path.join(ROOT, "weights", "type_lexicon.json"))
    ap.add_argument("--limit-edges", type=int, default=0)
    ap.add_argument("--out-tsv", default=os.path.join(
        ROOT, "data", "conceptnet", "en_assertions.tsv"))
    args = ap.parse_args()

    edges = defaultdict(list)          # term -> [(relation, target_term)]
    n_read = n_en = 0
    truncated = False
    with gzip.open(args.csv, "rt", encoding="utf-8", errors="ignore") as fh:
        try:
            for line in fh:
                n_read += 1
                if args.limit_edges and n_read > args.limit_edges:
                    break
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 4:
                    continue
                rel, s, e = parts[1], term(parts[2]), term(parts[3])
                if rel not in RELATIONS or not s or not e:
                    continue
                n_en += 1
                edges[s].append((rel, e))
        except (EOFError, OSError) as exc:
            # An interrupted download yields a valid gzip PREFIX. Degrade and say so:
            # the lexicon is then built from what arrived, and the caller can rerun.
            truncated = True
            print(f"[partial] gzip stream ended early ({type(exc).__name__}); "
                  f"built from {n_read:,} lines already parsed")
    print(f"edges read {n_read:,}  english kept {n_en:,}  terms {len(edges):,}"
          f"{'  [TRUNCATED INPUT]' if truncated else ''}")

    lex = TypeLexicon()
    typed = 0
    for t, es in edges.items():
        votes: dict[str, float] = defaultdict(float)
        # depth-1 neighbourhood is the type signal; depth-2 confirms it
        for rel, target in es:
            weight = 1.0 if rel == "/r/IsA" else 0.6
            ttoks = set(target.split())
            for cls, seeds in CLASS_SEEDS.items():
                # MULTIWORD targets are the norm in ConceptNet (`art form`, `family
                # member`), so exact set membership missed almost everything: the first
                # prefix run typed 111 of 9,894 terms. Match on the target's tokens.
                if target in seeds or (ttoks & seeds):
                    votes[cls] += weight
                elif target in edges:
                    for rel2, t2 in edges[target][:12]:
                        if rel2 in {"/r/IsA", "/r/PartOf"} and (
                                t2 in seeds or (set(t2.split()) & seeds)):
                            votes[cls] += 0.3 * weight
        if not votes:
            continue
        top = max(votes.values())
        if top < 1.0:
            continue
        for cls, v in votes.items():
            if v >= 0.5 * top:
                lex.observe(t, cls, v)
        typed += 1
    digest = lex.save(args.out)
    print(f"typed terms        : {typed:,} of {len(edges):,}")
    print(f"lexicon entries    : {len(lex.members):,}")
    print(f"manifest sha256    : {digest}")
    print(f"written            : {args.out}")
    for probe in ("pottery", "single", "transgender", "counselor", "camping", "career"):
        print(f"  {probe:12s} -> {lex.distribution(probe)}")
    if args.out_tsv:
        os.makedirs(os.path.dirname(args.out_tsv), exist_ok=True)
        with open(args.out_tsv, "w", encoding="utf-8") as out:
            for s, es in edges.items():
                for rel, e in es:
                    out.write(f"{s}\t{rel}\t{e}\n")
        print(f"english assertions : {args.out_tsv}")


if __name__ == "__main__":
    main()
