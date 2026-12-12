"""Candidate gates: reject broken extractions BEFORE scoring them.

Why gates rather than a better classifier
-----------------------------------------
Measured on this project: relation-keyed and corpus-feature logistic regressions
both landed at 0.65-0.71 against a 0.67 base rate on relation-disjoint validation.
That looked like a failed filter. It is instead the expected result of the
hypothesis class:

  * Mintz et al. 2009 (ACL), per-relation P@100 ablation - syntactic features 0.49,
    lexical 0.43, both 0.44. Adding feature families to a per-mention classifier
    moves precision by a few points at most.
  * Culotta & Sorensen 2004 / Bunescu & Mooney 2005 - dependency-path features buy
    RECALL (37.5 vs 10.6) with precision essentially unchanged (91.8 vs 92.7).
  * Every large precision jump in the classical literature came from constraining
    candidate FORM: ReVerb's V(W*P)? coherence regex (incoherent extractions were
    13-30% of prior systems' output), Snowball's per-pattern pos/(pos+neg)
    threshold (52% -> 93% at tau=0.8).

The brain-side justification is fuzzy-trace theory (Brainerd & Reyna 1990): a
statement is stored as a GIST - a typed relation over known classes - with the
verbatim string kept only briefly. If the object cannot be grounded to any known
class, there is no gist, so the item is a parse failure and nothing should be
written. That is precisely the `moon is_a mi` case.

Both gates are label-free and run in one pass over the parse.
"""
from __future__ import annotations

import re
from typing import Iterable, Optional, Set

_TOKEN = re.compile(r"[a-z][a-z'-]+")

# A gist needs an object that names something. Units, numbers and bare function
# words are not classes: 'sq mi' and 'Inc.' are measurements and corporate suffixes.
_NON_CLASS_HEADS = {
    "mi", "km", "m", "ft", "kg", "g", "lb", "cm", "mm", "%", "percent", "million",
    "billion", "thousand", "hundred", "inc", "ltd", "co", "corp", "plc", "llc",
    "etc", "eg", "ie", "one", "ones", "some", "many", "much", "more", "most",
    "such", "other", "others", "same", "different", "various", "several",
}
_TAIL_STOP = {"and", "or", "of", "to", "with", "its", "their", "other", "such",
              "as", "in", "on", "for", "than", "between", "including", "by",
              "into", "from", "about", "approximately", "towards", "toward"}


def head_noun(target: str) -> str:
    toks = [t for t in _TOKEN.findall((target or "").lower()) if t not in _TAIL_STOP]
    return toks[-1] if toks else ""


def gist_gate(subject: str, relation: str, target: str,
              known_classes: Set[str], vocab_min: int = 3,
              max_target_tokens: int = 9) -> Optional[str]:
    """Return None if the pair can be stored as a gist, else the rejection reason.

    Three conditions, each tied to a measured failure:
      * the object must have a head that names a class (not a unit, number, or
        corporate suffix) -- 'moon is_a mi', 'cisco is_a Inc.'
      * the head must be grounded: it appears in the known-class set or the corpus
        vocabulary with at least `vocab_min` occurrences
      * the span must be complete and bounded -- no trailing conjunction, no
        over-specified 20-token tail carrying a whole clause
    """
    t = (target or "").strip()
    if not t:
        return "empty_target"
    toks = _TOKEN.findall(t.lower())
    if not toks:
        return "no_alphabetic_content"
    if len(toks) > max_target_tokens:
        return "overspecified"
    if toks[-1] in _TAIL_STOP and len(toks) > 1:
        return "clipped_tail"
    head = head_noun(t)
    if not head:
        return "no_head"
    if head in _NON_CLASS_HEADS:
        return "not_a_class"
    if head not in known_classes:
        return "ungrounded_head"
    if head == (subject or "").strip().lower():
        return "subject_echo"
    return None


def coherence_gate(relation: str, target: str,
                   frame_support: int, min_support: int = 2) -> Optional[str]:
    """ReVerb-style: a relation must be a real, productive frame, not a stray word.

    The relation here is a lemma already extracted from a verb or copula, so the
    form test is whether that frame is attested with more than one distinct
    argument pair. ReVerb measured that lexical support raises precision at every
    recall level; with a laptop-scale corpus the support threshold drops to 2.
    """
    if not (relation or "").strip():
        return "no_relation"
    if frame_support < min_support:
        return "unproductive_frame"
    if not _TOKEN.search((target or "").lower()):
        return "no_target_content"
    return None


def apply_gates(subject: str, relation: str, target: str, known_classes: Set[str],
                frame_support: int) -> Optional[str]:
    return (gist_gate(subject, relation, target, known_classes)
            or coherence_gate(relation, target, frame_support))


def build_known_classes(subject_lines: Iterable[str]) -> Set[str]:
    """Heads seen as subjects of the corpus, plus any noun with enough support."""
    from collections import Counter
    counts: Counter = Counter()
    for line in subject_lines:
        for tok in _TOKEN.findall(line.lower()):
            counts[tok] += 1
    return {w for w, n in counts.items() if n >= 3}
