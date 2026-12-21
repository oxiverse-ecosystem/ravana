"""Build a compact WordNet lexical-fallback table for environments where the
NLTK WordNet corpus is not installed (e.g. minimal CI test jobs).

The table is derived deterministically from WordNet 3.0 via NLTK and stores
only the relations used by `ravana.chat.participant_recall`:
  - 1-hop synonym / hypernym / hyponym spreading tokens,
  - synset+hypernym gloss tokens,
  - POS membership,
  - dominant verb-synset lemmas,
  - first-4-synset + hypernym lemma sets (for semantic relatedness),
  - title-bearing noun lemmas (hypernym closure of publication/work roots).

The shipped table is pruned to common vocabulary to keep it compact (about
2 MB gzipped): pass ``--glove-cache data/ravana_glove_cache.npz --common 15000
--phrase-vocab 6000`` to reproduce that subset.

Usage:
    uv run python scripts/build_wordnet_fallback.py
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys

from nltk.corpus import wordnet as wn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ravana", "src"))
STOP = {
    "the", "and", "for", "are", "but", "not", "you", "all", "any", "can",
    "had", "her", "was", "one", "our", "out", "has", "his", "how", "its",
    "may", "new", "now", "old", "see", "two", "way", "who", "did", "get",
    "let", "put", "say", "she", "too", "use", "with", "that", "this", "from",
    "they", "will", "would", "there", "their", "what", "about", "which",
    "when", "make", "like", "time", "just", "know", "take", "into", "your",
    "some", "could", "them", "than", "then", "only", "come", "over", "also",
    "back", "after", "work", "well", "even", "want", "because", "these",
    "give", "most", "been", "have", "were", "where", "very", "being", "does",
    "more", "here", "such", "through", "while", "should", "must", "might",
}


def _lower_tokens(s: str):
    out = []
    for w in s.lower().replace("-", " ").split():
        w = w.strip(".,;:!?()[]{}\"'")
        if w and len(w) > 2 and w.isalpha() and w not in STOP:
            out.append(w)
    return out


def _syn_sort_key(sy):
    return sy.name()


def build(glove_cache: str = "", common: int = 0, phrase_vocab: int = 0):
    spread = {}
    gloss = {}
    rel = {}
    pos = {}
    vsyn0 = {}
    title = set()

    all_names = sorted(set(wn.all_lemma_names()))
    lemma_keys = set()
    for raw in all_names:
        key = raw.lower().replace("_", " ").strip()
        if len(key) < 3 or not key.replace(" ", "").isalpha():
            continue
        lemma_keys.add(key)

    # Title-bearing hypernym closure from the known work roots.
    roots = ["publication.n.01", "book.n.02", "literary_composition.n.01",
             "musical_composition.n.01", "show.n.03"]
    seen = set()
    stack = []
    for r in roots:
        try:
            stack.extend(wn.synset(r).hyponyms())
            stack.append(wn.synset(r))
        except Exception:
            pass
    while stack:
        sy = stack.pop()
        if sy.name() in seen:
            continue
        seen.add(sy.name())
        for l in sy.lemma_names():
            nm = l.lower().replace("_", " ").strip()
            if nm and " " not in nm:
                title.add(nm)
        stack.extend(sy.hyponyms())

    for key in sorted(lemma_keys):
        lookup = key.replace(" ", "_")
        try:
            syns = sorted(wn.synsets(lookup), key=_syn_sort_key)
        except Exception:
            syns = []

        # spreading tokens (surface forms; runtime applies active stemmer)
        sp = set()
        for sy in syns[:3]:
            for l in sy.lemma_names():
                nm = l.lower().replace("_", " ").strip()
                if " " not in nm:
                    if len(nm) > 2:
                        sp.add(nm)
                else:
                    for part in nm.split():
                        if len(part) > 2 and part not in STOP:
                            sp.add(part)
            for h in sorted(sy.hypernyms(), key=_syn_sort_key)[:2]:
                for l in h.lemma_names():
                    nm = l.lower().replace("_", " ").strip()
                    if " " not in nm and len(nm) > 2:
                        sp.add(nm)
            for h in sorted(sy.hyponyms(), key=_syn_sort_key)[:6]:
                for l in h.lemma_names():
                    nm = l.lower().replace("_", " ").strip()
                    if " " not in nm and len(nm) > 2:
                        sp.add(nm)
        if sp:
            spread[key] = sorted(sp)

        # gloss tokens: first 2 synsets + their first 2 hypernyms, first 5 defs
        g = set()
        glist = []
        for sy in syns[:2]:
            glist.append(sy)
            glist.extend(sorted(sy.hypernyms(), key=_syn_sort_key)[:2])
        for sy in glist[:5]:
            try:
                for gw in _lower_tokens(sy.definition()):
                    g.add(gw)
            except Exception:
                pass
        if g:
            gloss[key] = sorted(g)

        # relatedness set: synsets[:4] lemmas + their hypernym lemmas
        try:
            rsyns = list(wn.synsets(lookup))[:4]
        except Exception:
            rsyns = []
        rset = set()
        for sy in rsyns:
            for l in sy.lemma_names():
                rset.add(l.lower().replace("_", " "))
            for h in sy.hypernyms():
                for l in h.lemma_names():
                    rset.add(l.lower().replace("_", " "))
        if rset:
            rel[key] = sorted(rset)

        # POS membership
        ps = []
        for code, npos in (("n", "n"), ("v", "v"), ("a", "a"), ("s", "s"), ("r", "r")):
            try:
                if wn.synsets(lookup, pos=npos):
                    ps.append(code)
            except Exception:
                pass
        if ps:
            pos[key] = "".join(ps)

        # dominant verb synset lemmas
        try:
            vs = list(wn.synsets(lookup, pos="v"))[:1]
        except Exception:
            vs = []
        if vs:
            vl = []
            for sy in vs:
                for l in sy.lemma_names():
                    vl.append(l.lower().replace("_", " "))
            if vl:
                vsyn0[key] = sorted(set(vl))

    if common and glove_cache and os.path.exists(glove_cache):
        import numpy as np
        npz = np.load(glove_cache, allow_pickle=True)
        ordered: list[str] = []
        seen_g: set[str] = set()
        for raw_w in npz["words"]:
            w = str(raw_w).lower()
            if w.isalpha() and len(w) >= 3 and w not in seen_g:
                seen_g.add(w)
                ordered.append(w)
            if len(ordered) >= common:
                break
        common_set = set(ordered)
        phrase_set = set(ordered[:phrase_vocab]) if phrase_vocab else common_set
        keep = set()
        for key in lemma_keys:
            if " " in key:
                parts = key.split()
                if len(parts) <= 2 and all(p in phrase_set for p in parts):
                    keep.add(key)
            elif key in common_set:
                keep.add(key)
        keep |= title
        lemma_keys = keep
        spread = {k: v for k, v in spread.items() if k in keep}
        gloss = {k: v for k, v in gloss.items() if k in keep}
        rel = {k: v for k, v in rel.items() if k in keep}
        pos = {k: v for k, v in pos.items() if k in keep}
        vsyn0 = {k: v for k, v in vsyn0.items() if k in keep}

    out = {
        "lemma_keys": sorted(lemma_keys),
        "spread": spread,
        "gloss": gloss,
        "rel": rel,
        "pos": pos,
        "vsyn0": vsyn0,
        "title": sorted(title),
    }
    out_path = os.path.join(ROOT, "data", "wordnet_fallback.json.gz")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    raw = json.dumps(out, separators=(",", ":"), ensure_ascii=True).encode()
    with gzip.open(out_path, "wb", compresslevel=9) as fh:
        fh.write(raw)
    print(f"wrote {out_path}: raw {len(raw)/1e6:.2f} MB, gz "
          f"{os.path.getsize(out_path)/1e6:.2f} MB, keys {len(lemma_keys)}, "
          f"spread {len(spread)}, gloss {len(gloss)}, title {len(title)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--glove-cache", default="")
    ap.add_argument("--common", type=int, default=0)
    ap.add_argument("--phrase-vocab", type=int, default=0)
    args = ap.parse_args()
    build(glove_cache=args.glove_cache, common=args.common,
          phrase_vocab=args.phrase_vocab)
