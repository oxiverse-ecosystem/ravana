"""Retrieval from the semantic tier: confidence-weighted, provenance-carrying.

Until now the two-tier path improved what entered memory but nothing read it: the answer
path consulted `props_learned.jsonl` and the definitions table, so a promoted fact with a
stored feature vector, an admission cycle and two supporting sources produced exactly the
same text as a single extracted string.

This module is the missing reader. It selects facts by confidence, refuses to speak below
a floor, and returns the provenance so an answer can say how many sources stand behind
it. Deliberately small: selection and rendering only, no new scoring.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

# A fact must clear this to be used in an answer. Below it the system says nothing
# rather than reciting a weak inference - the same trade as coreference abstention.
MIN_CONFIDENCE = 0.55

# Ranking by confidence alone was a measured failure: every promoted fact sits near
# 0.81, so ties broke arbitrarily and the answer became "Gold is a chemical element.
# It is solid." while the informative facts (metal, malleable) sat unused. Relations are
# therefore ordered by how much they say about a subject, and target specificity breaks
# the remaining ties.
_INFORMATIVE = {"is_a": 0, "made_of": 1, "origin": 2, "use_for": 3, "consume": 4,
                "borders": 5, "located_in": 6, "part_of": 7, "causes": 8,
                "has_property": 9}

# Relations that carry no usable statement about a subject. "be_under standard
# conditions" is true and says nothing; it produced "Gold is a chemical element. It be
# under standard conditions." on the accuracy probe.
_UNINFORMATIVE = {"be_under", "be_in", "be_on", "be_at", "be_with", "link_to",
                  "refer_to", "refer_as", "denote", "know_as", "play", "take",
                  "have", "include"}

_RELATION_PHRASE = {
    "is_a": "is a",
    "has_property": "is",
    "use_for": "is used for",
    "made_of": "is made of",
    "part_of": "is part of",
    "located_in": "is found in",
    "borders": "borders",
}


def relation_phrase(relation: str) -> str:
    rel = (relation or "").lower()
    if rel in _RELATION_PHRASE:
        return _RELATION_PHRASE[rel]
    if rel.startswith("be_"):
        return "is " + rel[3:].replace("_", " ")
    return rel.replace("_", " ")


def _salience() -> dict:
    try:
        from ravana.language.infobox import load_salience
        return load_salience()
    except Exception:
        return {}


def facts_for(memory, subject: str, min_confidence: float = MIN_CONFIDENCE,
              limit: int = 3, include_episodic: bool = True,
              salience_override: Optional[dict] = None) -> List[dict]:
    """Facts about `subject`, strongest first, never below the floor.

    Episodic records are included by default and marked `tier: "episodic"`. Reason
    (measured, P43): the durability rule needs `fit >= 0.5`, i.e. roughly four
    observations of a relation type, and article facts are mostly one-off - so semantic
    memory stays `is_a`-only on ANY text volume, while the episodic buffer holds the
    diverse relations. Durability protects permanence; answering a question does not
    require permanence, so the reader uses the buffer and says which tier it came from.
    """
    subj = (subject or "").strip().lower()
    if not subj:
        return []
    out = []
    for key, fact in getattr(memory, "semantic", {}).items():
        if fact.subject.lower() != subj:
            continue
        if fact.confidence < min_confidence:
            continue
        if fact.relation.lower() in _UNINFORMATIVE:
            continue
        out.append({"subject": fact.subject, "relation": fact.relation,
                    "target": fact.target, "confidence": fact.confidence,
                    "provenance": list(fact.provenance),
                    "supports": fact.supports,
                    "cycle_admitted": fact.cycle_admitted, "tier": "semantic",
                    "structured": bool(fact.features.get("structured"))})
    if include_episodic:
        from ravana.language.memory_tiers import score as _score
        for key, ep in getattr(memory, "episodic", {}).items():
            if ep.subject.lower() != subj:
                continue
            if ep.relation.lower() in _UNINFORMATIVE:
                continue
            conf = _score(ep.features) * min(1.0, ep.strength)
            if conf < min_confidence:
                continue
            out.append({"subject": ep.subject, "relation": ep.relation,
                        "target": ep.target, "confidence": conf,
                        "provenance": [ep.provenance] if ep.provenance else [],
                        "supports": ep.confirmed, "cycle_admitted": ep.cycle_added,
                        "tier": "episodic"})
    # Salience first for structured facts: measured (P45) the dump led with "lattice
    # constant" because every infobox key tied on confidence. Salience is learned as
    # document frequency over a sample of infoboxes (infobox.build_salience), not a
    # hand-written list.
    para = salience_override if salience_override is not None else _salience()
    out.sort(key=lambda f: (_INFORMATIVE.get(f["relation"].lower(), 8),
                            -(para.get(f["relation"], 0.0) if f.get("structured") else 0.0),
                            -f["confidence"], -len(f["target"].split()),
                            -f["supports"]))
    # near-duplicate targets ("a metal" / "a chemical element") both answer the same
    # question; keep the most specific of each relation
    seen_rel = set()
    picked = []
    for f in out:
        if f["relation"] in seen_rel:
            continue
        seen_rel.add(f["relation"])
        picked.append(f)
        if len(picked) >= limit:
            break
    return picked


def pick_lead(facts: Sequence[dict]) -> Optional[dict]:
    """Prefer an identity fact as the opening, else the strongest."""
    for f in facts:
        if f["relation"] in ("is_a",):
            return f
    return facts[0] if facts else None


# A bare adjective ("is solid") is not enough substance to replace a definition with.
# Measured: "Gold is a chemical element. It is solid." scored WORSE than the shipped
# answer, which carried metal/malleable/ductile.
_SUBSTANTIVE = {"is_a", "made_of", "origin", "use_for", "consume", "borders",
                "located_in", "part_of", "causes"}


def substantive(facts: Sequence[dict]) -> List[dict]:
    """A structured key/value row is substantive by construction.

    Measured (P45): an infobox yields 12.8 attributes per entity at 0.72-0.91 precision,
    far more than prose gives about its own subject - but those relation names
    ("appearance", "atomic_number") are not clause predicates, so filtering strictly by
    _SUBSTANTIVE discarded the densest source the system has.
    """
    return [f for f in facts
            if f["relation"].lower() in _SUBSTANTIVE or f.get("structured")]


def compose(subject: str, facts: Sequence[dict],
            min_facts: int = 2) -> Optional[str]:
    """Answer from stored facts, or None.

    `min_facts` is a no-regression guard: a one-clause answer built from a promoted fact
    ("Gold is a chemical element.") is thinner than the definition path already produces,
    and measured WORSE on the accuracy rubric. When there is not enough stored material
    to say more, retrieval declines and the caller keeps its normal answer.
    """
    facts = substantive(facts)
    if not facts or len(facts) < min_facts:
        return None
    lead = pick_lead(facts)
    if lead is None:
        return None
    subj = subject.strip()
    subj = subj[:1].upper() + subj[1:] if subj else subj
    def _join(sp, rel, tgt):
        # "is a" + "a chemical element" -> "is a chemical element", not "is a a ..."
        t = tgt.strip()
        if rel.endswith((" a", " an")) and t.lower().startswith(("a ", "an ")):
            t = t.split(" ", 1)[1]
        return "%s %s %s." % (sp, rel, t)

    if lead.get("structured"):
        # Two attributes, not four, and framed as a list rather than as a judgement
        # about which matters. A committed ordering would need a salience signal that
        # three measurements have failed to find.
        bits = ["%s: %s" % (f["relation"].replace("_", " "), f["target"])
                for f in facts[:2]]
        return "%s — of which i know %s." % (subj, "; ".join(bits))

    sents = [_join(subj, relation_phrase(lead["relation"]), lead["target"])]
    for f in facts:
        if f is lead:
            continue
        sents.append(_join("It", relation_phrase(f["relation"]), f["target"]))
        if len(sents) >= 2:
            break
    return " ".join(sents)


def provenance_line(facts: Sequence[dict]) -> str:
    """How many independent sources stand behind the facts used."""
    srcs = set()
    for f in facts:
        for p in f["provenance"]:
            for chunk in str(p).replace(";", "|").split("|"):
                if chunk.strip():
                    srcs.add(chunk.strip())
    if not srcs:
        return ""
    n = len(srcs)
    return " That comes from %d source%s." % (n, "" if n == 1 else "s")


def answer(memory, subject: str, min_confidence: float = MIN_CONFIDENCE,
           with_provenance: bool = True) -> Optional[Dict[str, object]]:
    """The whole retrieval step: facts -> answer -> provenance, or None."""
    # definition-based salience needs the article text, so it is computed here and only
    # when structured facts are present (one fetch, once per answer)
    # Ordering hint: attributes the article's opening definition actually names come
    # first. Measured (P48): with partial key matching this rewarded coincidence
    # ("group"); requiring the full key or its value fixed that, and the resulting
    # answer leads with symbol/atomic number instead of a lattice constant.
    override = None
    try:
        probe = facts_for(memory, subject, min_confidence, limit=60)
        if any(f.get("structured") for f in probe):
            from ravana.language.infobox import definition_salience
            rows = [(f["relation"], f["target"]) for f in probe if f.get("structured")]
            override = definition_salience(subject, rows)
    except Exception:
        override = None
    facts = facts_for(memory, subject, min_confidence,
                      salience_override=override)
    text = compose(subject, facts)
    if not text:
        return None
    if with_provenance:
        text += provenance_line(facts)
    return {"answer": text, "facts": facts,
            "min_confidence": min_confidence,
            "sources": sorted({p for f in facts for p in f["provenance"]})}
