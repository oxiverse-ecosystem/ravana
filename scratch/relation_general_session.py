#!/usr/bin/env python3
"""Session polarity from ENGINE-TAUGHT demo surfaces (SCRATCH, no gold key).

Both the boot-free replay and the live RSI-CC0 driver use this helper.  It maps
the forward relation phrases the shipped harness actually teaches to the
frozen CC0 relation vocabulary, and reports which relations were taught
positively and which were explicitly negated in THIS session's demonstrations.

No item metadata, gold target, world_model, type_sets or domain is read: the
only input is the demo triple list that the engine itself processed.
"""
from __future__ import annotations

import re
from typing import Iterable, Mapping, Sequence, Set, Tuple

# Aligned with measure_learn5_rsi.RELATIONS forward phrases (read-only) and the
# frozen CC0 channel.  Kept local so the reader module stays free of harness
# imports.
PHRASE_TO_CANON = {
    "causes": "CAUSE", "cause": "CAUSE", "leads to": "CAUSE",
    "produces": "CAUSE", "brings about": "CAUSE", "gives rise to": "CAUSE",
    "is part of": "PART_OF", "part of": "PART_OF", "belongs to": "PART_OF",
    "is a component of": "PART_OF",
    "precedes": "PRECEDES", "comes before": "PRECEDES", "happens before": "PRECEDES",
    "contrasts with": "OPPOSITE", "is opposite of": "OPPOSITE",
    "differs sharply from": "OPPOSITE", "opposite": "OPPOSITE",
}
_NEG_RE = re.compile(r"\b(?:not|never|does\s+not|do\s+not|is\s+not)\b", re.I)


def relation_from_phrase(phrase: str) -> str:
    p = " ".join(str(phrase or "").strip().casefold().split())
    # Strip an explicit leading negation so "not causes" maps to CAUSE; the
    # negation polarity is detected separately by polarity_from_demos.
    p = re.sub(r"^(?:does\s+not|do\s+not|is\s+not|not)\s+", "", p).strip()
    return PHRASE_TO_CANON.get(p, "")


def polarity_from_demos(demos: Iterable[Sequence[str]]) -> Tuple[Set[str], Set[str]]:
    """Return (positive_relations, negated_relations) from demo triples."""
    positive: Set[str] = set()
    negated: Set[str] = set()
    for triple in demos or ():
        if len(triple) < 2:
            continue
        phrase = str(triple[1] or "")
        rel = relation_from_phrase(phrase)
        if not rel:
            continue
        (negated if _NEG_RE.search(phrase) else positive).add(rel)
    return positive, negated


def apply_session_negation(records: Iterable[Mapping[str, object]],
                           demos: Iterable[Sequence[str]]) -> list:
    """Copy staged records, vetoing those whose relation is ONLY negated.

    A relation taught both positively and negatively still licences a pick
    (the shipped structural arm induces from the positive demos).  A relation
    whose session demonstrations are exclusively negations licences nothing:
    its records are marked ``negated`` so the reader's UNMODIFIED negation veto
    refuses them.  This is the deployable negation path -- no gold key is read.
    """
    positive, negated = polarity_from_demos(demos)
    session_refused = {r for r in negated if r not in positive}
    out = []
    for rec in records or ():
        rel = str(rec.get("relation") or rec.get("predicate") or "").strip().upper()
        if rel in session_refused:
            copy = dict(rec)
            copy["negated"] = True
            out.append(copy)
        else:
            out.append(dict(rec))
    return out
