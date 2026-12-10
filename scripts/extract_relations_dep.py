"""Dependency-frame relation extraction (H4 winner): writes data/edges_dep.jsonl.

Baseline (measured): regex predicate table → 1,522 edges, 167 non-is_a (11%),
precision ~0.925 on a 40-edge inspection sample.

Frame rules (subject = nsubj of the ROOT verb; target = head of the verb's
object/prepositional object):
  contain/include/comprise/feature + dobj        -> has_part
  consist/make/compose/form/build + of|from      -> made_of
  cause/lead|result/produce/trigger/create + obj -> causes
  locate/find/situate/inhabit/occur/live + in|to -> located_in
  use + for|to|as                                -> used_for
  be + PART of / belong to                       -> part_of
  be + attr (NOUN/ADJ)                           -> is_a

Bars, fixed before running:
  D1  non_is_a >= 2x the regex baseline (>= 334) on the same corpus
  D2  a 20-sample of non_is_a edges is >= 75% correct by inspection
"""
import json
import re
import sys

import spacy

sys.path.insert(0, "C:/Users/Likhith/Documents/projects/ravana/scripts")
from extract_relations import load_corpus  # noqa: E402

nlp = spacy.load("en_core_web_sm")

from functools import lru_cache  # noqa: E402
from nltk.corpus import wordnet as _wn  # noqa: E402


@lru_cache(maxsize=20000)
def _is_noun(w):
    try:
        return bool(_wn.synsets(w, pos="n"))
    except Exception:
        return False


KNOWN = set()

HAS_PART = {"contain", "include", "comprise", "feature", "incorporate"}
MADE_OF = {"consist", "make", "compose", "form", "build", "construct"}
CAUSES = {"cause", "lead", "result", "produce", "trigger", "create", "generate"}
LOCATED = {"locate", "find", "situate", "inhabit", "occur", "live", "reside", "grow"}
USED = {"use"}

NEG = {"not", "never", "no", "n't", "cannot", "without"}


def head_of(tok, depth=0):
    """Follow compound/noun-chunk structure to a single noun head."""
    if tok.dep_ in ("compound", "amod") and tok.head.pos_ in ("NOUN", "PROPN"):
        return tok.head.text.lower()
    return tok.text.lower()


def np_span(tok):
    """Full surface span of the noun phrase headed by `tok`.

    The head noun alone is what the graph needs as an identity key, but it is
    the wrong thing to SAY: "Carbon is part of group." dropped "14 of the
    periodic table" at exactly this point, because only the head survived.
    """
    # Keep determiners and punctuation: dropping them turned "directional
    # stability, propulsion" into "directional stability propulsion" and lost
    # the article in "part of THE periodic table". Only verbs are skipped (a
    # relative clause inside the phrase reads as a second sentence).
    words = []
    for t in tok.subtree:
        if t.pos_ in ("VERB", "AUX"):
            continue
        words.append(t.text)
    out = " ".join(words[:8]).strip().rstrip(",;:")
    if not out:
        out = tok.text
    # Never cut mid-word: a blind [:80] produced "... as pet for catc".
    if len(out) > 60:
        out = out[:60].rsplit(" ", 1)[0].rstrip(",;:")
    return out


def frames(sent_doc):
    out = []
    for tok in sent_doc:
        if tok.pos_ not in ("VERB", "AUX"):
            continue
        lemma = tok.lemma_.lower()
        # negation scope: skip the whole clause
        if any(c.dep_ == "neg" for c in tok.children):
            continue
        objs = [c for c in tok.children if c.dep_ in ("dobj", "attr", "oprd")]
        pobj = [c for c in tok.children if c.dep_ == "prep"
                for c in c.children if c.dep_ == "pobj"]
        ptext = " ".join(c.text.lower() for c in tok.children if c.dep_ == "prep")

        if lemma in HAS_PART:
            for o in objs:
                out.append(("has_part", head_of(o), np_span(o)))
        elif lemma in MADE_OF:
            if ptext in ("of", "from", "mainly of", "primarily of"):
                for o in pobj:
                    out.append(("made_of", head_of(o), np_span(o)))
        elif lemma in CAUSES:
            for o in objs:
                out.append(("causes", head_of(o), np_span(o)))
        elif lemma in LOCATED:
            if ptext in ("in", "to", "on"):
                for o in pobj:
                    out.append(("located_in", head_of(o), np_span(o)))
        elif lemma in USED:
            if ptext in ("for", "to", "as"):
                for o in pobj + objs:
                    out.append(("used_for", head_of(o), np_span(o)))
        elif lemma == "be":
            for o in objs:
                rel = "is_a" if o.pos_ in ("NOUN", "PROPN", "ADJ") else None
                if rel:
                    out.append((rel, head_of(o), np_span(o)))
            if ptext in ("of", "in") and any(
                    c.text.lower() == "part" for c in tok.children):
                for o in pobj:
                    out.append(("part_of", head_of(o), np_span(o)))
        elif lemma == "belong":
            if ptext == "to":
                for o in pobj:
                    out.append(("part_of", head_of(o), np_span(o)))
    return out


def main():
    rows = load_corpus()
    global KNOWN
    KNOWN = {k for k, _ in rows}
    edges = []
    for subj, defn in rows:
        low = defn.lower()
        if "may refer to" in low:
            continue
        doc = nlp(defn[:400])
        for sent in doc.sents:
            if any(t.text.lower() in NEG for t in sent):
                continue
            for rel, tgt, span in frames(sent):
                if not tgt or len(tgt) < 3 or tgt == subj:
                    continue
                # Same head test the regex extractor needed: a target must be a
                # NOUN (WordNet) or a known concept. Without it, function words
                # and truncated fragments ("that", "expressio") were admitted.
                if tgt not in KNOWN and not _is_noun(tgt):
                    continue
                edges.append({"subject": subj, "relation": rel, "target": tgt,
                              "target_span": span,
                              "evidence": sent.text[:150]})
    by = {}
    for e in edges:
        by[e["relation"]] = by.get(e["relation"], 0) + 1
    non = sum(v for k, v in by.items() if k != "is_a")
    print(json.dumps({"definitions": len(rows), "edges": len(edges),
                      "by_relation": by, "non_is_a": non,
                      "D1": bool(non >= 334),
                      "subjects": len({e['subject'] for e in edges})}, indent=1))

    # dedupe and write
    seen, out = set(), []
    for e in edges:
        k = (e["subject"], e["relation"], e["target"])
        if k in seen:
            continue
        seen.add(k)
        out.append(e)
    with open("C:/Users/Likhith/Documents/projects/ravana/data/edges_dep.jsonl",
              "w", encoding="utf-8") as fh:
        for e in out:
            fh.write(json.dumps(e) + chr(10))
    print("wrote", len(out), "edges")


if __name__ == "__main__":
    main()
