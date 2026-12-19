"""Induce a graded attribute-type lexicon from the local corpus (no LLM).

Implements docs/PLAN_TYPE_ACQUISITION.md step B.

Method (the one the corpus-size evidence supports -- docs/TYPE_INDUCTION_ALGORITHMS.md):

1. FRAME MINING. The corpus (data/definitions.jsonl) is third-person encyclopedic
   prose, which is exactly where the repo's OpenIE extractor works (it returns zero
   facts for first-person dialogue -- measured). So the definitional frames give us
   `X is_a Y`, `X is part_of Y`, `X has_property Y` for free.
2. TYPE PROPAGATION. A subject inherits the class of its hypernym: if the corpus says
   `is_a(pottery, craft)` and `craft` types as activity, then `pottery` is an activity.
   One hop only; no transitive closure (a chain of `is_a` drifts).
3. GRADED WRITE. Support is a count of independent frames. It is written as a
   probability-style weight (support / (support + 5)), never as a hard label, so the
   reader can abstain (docs/BRAIN_TYPE_ACQUISITION.md: never argmax).

Outputs weights/type_lexicon.json with a manifest hash printed for the record.

Usage:
    uv run python scripts/induce_types.py --limit 20000 [--out weights/type_lexicon.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "ravana", "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from ravana.chat.type_lexicon import SlotInventory, TypeLexicon, norm_words  # noqa: E402

# Seed knowledge: what a class LOOKS like. The algorithm the corpus-size evidence
# supports at 6k-1e6 tokens uses seeds and learns membership from frames.
SEEDS = {
    "identity": "woman man transgender gender identity nonbinary gay lesbian self",
    "relationship": "married single husband wife partner dating engaged divorced spouse",
    "activity": "hobby painting pottery camping hiking running swimming reading craft game",
    "employment": "job career work profession counselor therapist employment office employer",
    "education": "school college university degree study student class course major",
    "location": "city town country state home hometown moved live born abroad",
    "family": "family kids children son daughter mother father parents sister brother",
    "possession": "own bought keeps collection furniture book car object item possess",
    "plan": "plan intend hope future dream decide prepare consider going",
    "emotion": "feel happy sad excited worried grateful proud stress emotion mood",
}
TAU = 0.50            # a hypernym must be a CLEAR member before it can type others
MARGIN = 0.08
GENERIC = {"a", "an", "the", "type", "kind", "sort", "form", "one", "thing", "way",
           "part", "piece", "set", "group", "number", "amount", "term", "word",
           "person", "people", "something", "someone"}


class SeedTyper:
    """GloVe prototype typing with the margin test (the brief's recommended reader)."""

    def __init__(self, glove_path: str, max_rows: int = 60000):
        words, vecs = [], []
        with open(glove_path, encoding="utf-8", errors="ignore") as fh:
            for i, line in enumerate(fh):
                if i >= max_rows:
                    break
                p = line.rstrip().split(" ")
                if len(p) != 101:
                    continue
                words.append(p[0])
                vecs.append(np.asarray(p[1:], dtype="float32"))
        self.M = np.vstack(vecs)
        self.M /= (np.linalg.norm(self.M, axis=1, keepdims=True) + 1e-9)
        self.idx = {w: i for i, w in enumerate(words)}
        self.P = {}
        for k, ws in SEEDS.items():
            ids = [self.idx[w] for w in ws.split() if w in self.idx]
            if not ids:
                continue
            v = self.M[ids].mean(axis=0)
            self.P[k] = v / (np.linalg.norm(v) + 1e-9)

    def type_of(self, word: str, tau: float = TAU, margin: float = MARGIN):
        i = self.idx.get(word)
        if i is None or not self.P:
            return None
        v = self.M[i]
        sims = sorted(((float(v @ p), k) for k, p in self.P.items()), reverse=True)
        best_s, best_k = sims[0]
        second = sims[1][0] if len(sims) > 1 else 0.0
        if best_s < tau or (best_s - second) < margin:
            return None
        return best_k


def iter_corpus(path: str, limit: int):
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for i, line in enumerate(fh):
            if limit and i >= limit:
                return
            try:
                rec = json.loads(line)
            except Exception:
                continue
            yield (rec.get("concept") or ""), (rec.get("text") or "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=os.path.join(ROOT, "data", "definitions.jsonl"))
    ap.add_argument("--limit", type=int, default=20000)
    ap.add_argument("--out", default=os.path.join(ROOT, "weights", "type_lexicon.json"))
    ap.add_argument("--glove", default=os.path.join(ROOT, "data", "glove", "glove.6B.100d.txt"))
    args = ap.parse_args()

    from ravana.web.openie import OpenIEExtractor
    oie = OpenIEExtractor()
    typer = SeedTyper(args.glove)
    lex = TypeLexicon()
    inv = SlotInventory()

    n_frames = 0
    n_typed = 0
    seen = Counter()
    for concept, text in iter_corpus(args.corpus, args.limit):
        if not text:
            continue
        for sent in text.split(".")[:4]:
            sent = sent.strip()
            if len(sent.split()) < 4:
                continue
            try:
                facts = oie.extract(sent)
            except Exception:
                continue
            for f in facts:
                rel = (getattr(f, "relation", "") or "").lower()
                subj = " ".join(norm_words(getattr(f, "subject", "")))
                obj = " ".join(norm_words(getattr(f, "obj", "")))
                if not subj or not obj:
                    continue
                n_frames += 1
                # hypernym frame: the subject inherits the object's class
                if rel in {"is_a", "has_property", "part_of"}:
                    # the hypernym is the object's HEAD noun; a generic head
                    # (`a type of`, `kind of`) types nothing and must be skipped
                    heads = [w for w in obj.split() if w not in GENERIC]
                    klass = None
                    for h in (heads[:1] + heads[-1:]):
                        klass = typer.type_of(h)
                        if klass:
                            break
                    if klass:
                        for w in subj.split()[:2]:
                            if w in GENERIC:
                                continue
                            inv.observe("is_a", w, klass)
                            seen[w] += 1
                            n_typed += 1
                # attribute frame: the object is the filler for the subject's slot
                else:
                    head = typer.type_of((obj.split() or [""])[0])
                    if head:
                        inv.observe(subj.split()[0], obj.split()[0], head)

    promoted = inv.promote_into(lex)
    digest = lex.save(args.out)
    print(f"frames read        : {n_frames}")
    print(f"typed observations : {n_typed}")
    print(f"lexicon entries    : {len(lex.members)} (promoted {promoted})")
    print(f"manifest sha256    : {digest}")
    print(f"written            : {args.out}")
    top = sorted(lex.members.items(), key=lambda kv: -max(kv[1].values()))[:8]
    for w, d in top:
        print(f"  {w:18s} {dict(sorted(d.items(), key=lambda kv: -kv[1])[:2])}")


if __name__ == "__main__":
    main()
