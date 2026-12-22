"""Verb-medial relation extraction — the coverage §4a needs, learned from the stream.

Measured context (`docs/PLAN_LEARNED_SELECTION.md` §4): the existing triple extractor covers **47/419**
records and yields only 7 relation types, all copular or self-descriptive
(`identity, is, are, was, activity, employment, location`). The questions that fail ask for
*instrument, artist, book, pet, place* — relations that are carried by a verb with the speaker as
subject (`I play clarinet`, `I read <title>`, `we went camping`). So the relation is present in the
text and absent from the representation.

No verb list is authored here. The inventory is **learned from the dialogue**: a verb is admitted because
it appears in the corpus after a first-person subject (`I / I've / I'd / we`), which is exactly the
position that carries a self-attributed predication. The patient is taken by closed-class shape
(determiner/possessive/proper-noun headed phrase), not by a noun list.

Limits stated rather than hidden: this extracts *self-attributed* predications only; it will not follow
"my sister plays piano". Coverage is measured on the benchmark and gated before any ranking work
(plan §4a: fire on the gold turn for ≥20 of the 78 misses).
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Sequence, Set, Tuple

from ravana.chat.relation_induction import _norm_rel

# Closed-class only: pronoun frames, determiners, and light auxiliaries.
_FIRST_PERSON = re.compile(r"\b(?:i|i'?m|i'?ve|i'?d|i'?ll|we|we'?re|we'?ve|my|our)\b", re.I)
_AUX = set("""a an the this that these those my our his her their some any another each every
been being be is are was were am do does did have has had will would shall should can could may
might must not no never also just really very so too still already always usually often sometimes
about of to in on at for with from by as and or but if then than that which who whom what when
where why how""".split())
_OBJ_HEAD = re.compile(
    r"\b(?:(?:a|an|the|this|that|these|those|my|our|his|her|their|some|any)\s+)?"
    r"([a-z][a-z'-]*(?:\s+[a-z][a-z'-]*){0,3})", re.I)
_PROPER = re.compile(r"\b([A-Z][a-zA-Z]{1,20}(?:\s+[A-Z][a-zA-Z]{1,20}){0,2})\b")
_CLAUSE_BREAK = re.compile(r"[.;!?,]|\b(?:because|since|but|although|while|which|who|that)\b", re.I)


def learn_verb_inventory(texts: Iterable[str], min_uses: int = 2) -> Set[str]:
    """Verbs the corpus itself uses with a first-person subject.

    A token is admitted when it follows `I/we/I've/...` (optionally through an adverb) and is not a
    closed-class word. `min_uses` is the only constant, and it is a count, not a threshold anyone tuned:
    a verb used once cannot be distinguished from a typo.
    """
    counts: Dict[str, int] = {}
    for t in texts or ():
        for m in re.finditer(
                r"\b(?:i|i'?ve|i'?d|i'?m|we|we'?ve|we'?d)\s+(?:\w+ly\s+)?([a-z][a-z'-]{2,})",
                str(t or ""), re.I):
            w = _norm_rel(m.group(1))
            if w and w not in _AUX and len(w) > 2:
                counts[w] = counts.get(w, 0) + 1
    return {w for w, c in counts.items() if c >= min_uses}


def _patient_after(rest: str) -> str:
    """The patient phrase following the verb, by closed-class shape."""
    chunk = _CLAUSE_BREAK.split(rest, 1)[0]
    m = _PROPER.search(chunk)
    if m:
        return m.group(1).strip()
    m = _OBJ_HEAD.search(chunk)
    if not m:
        return ""
    words = [w for w in m.group(1).split() if w.lower() not in _AUX]
    return " ".join(words[:4]).strip(" '-")


def extract_triples(speaker: str, text: str, verbs: Set[str]) -> List[Tuple[str, str, str]]:
    """(agent, relation, patient) for self-attributed predications in one turn.

    `verbs` is the inventory learned by `learn_verb_inventory` — passing an empty set extracts nothing,
    which is the honest default until the corpus has taught it something.
    """
    spk = (speaker or "").strip().lower()
    body = str(text or "")
    if not spk or not body or not verbs:
        return []
    out: List[Tuple[str, str, str]] = []
    seen: Set[Tuple[str, str, str]] = set()
    # Split into clauses first: a greedy `(.*)$` swallows the rest of the turn, so the second
    # predicate of "I play the clarinet and I read Charlotte's Web" was never reached.
    for clause in re.split(r"[.;!?,]|\band\b|\bbut\b", body):
        m = re.search(
            r"\b(?:i|i'?ve|i'?d|i'?m|we|we'?ve|we'?d)\s+(?:\w+ly\s+)?([a-z][a-z'-]{2,})(.*)$",
            clause, re.I | re.DOTALL)
        if not m:
            continue
        rel = _norm_rel(m.group(1))
        if rel not in verbs:
            continue
        val = _patient_after(m.group(2) or "")
        if not val:
            continue
        t = (spk, rel, val)
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def matched_relations(question: str, triples: Sequence[Sequence[str]]) -> Set[str]:
    """Relations in `triples` that the question itself names (folded keys)."""
    qw = {_norm_rel(w) for w in re.findall(r"[a-z][a-z'-]*", (question or "").lower())}
    out = set()
    for t in triples or ():
        if len(t) == 3:
            r = _norm_rel(str(t[1]))
            if r and r in qw:
                out.add(r)
    return out

# ── patient span selection (plan §4a, second half) ──────────────────────────
# The predicate was found and the patient was wrong (5/78 gold values recovered). The fix must not be
# a type list ("instruments", "books"), so the choice is made from three statistics of the stream:
#   1. LEARNED FILLER CLASS: does this candidate fill the same relation elsewhere in the corpus?
#      (the induced classes from relation_induction — bootstrap from a first extraction pass)
#   2. SPECIFICITY: how rare the candidate's head is in this conversation (inverse document frequency).
#      A value is the specific part of the sentence; a topic word is everywhere.
#   3. ADJACENCY: distance from the verb, which is where the patient sits in English.
# No coefficient is authored: the three are RANKS, combined lexicographically (learned class first,
# then rarer, then nearer).

_NOUNISH = re.compile(r"\b(?:(?:a|an|the|this|that|these|those|my|our|his|her|their|some|any)\s+)?"
                      r"([a-z][a-z'-]*(?:\s+[a-z][a-z'-]*){0,2})", re.I)


def noun_candidates(text: str) -> List[Tuple[int, str]]:
    """(offset, phrase) candidates in a turn, closed-class filtered. No noun list."""
    out: List[Tuple[int, str]] = []
    for m in _NOUNISH.finditer(str(text or "")):
        words = [w for w in m.group(1).split() if w.lower() not in _AUX]
        if not words:
            continue
        out.append((m.start(), " ".join(words[:4])))
    return out


def choose_patient(text: str, verb_at: int, filler_class: Set[str], idf: Dict[str, float]) -> str:
    """Pick the candidate that best fills the relation, by learned class then specificity then distance."""
    cands = [(pos, ph) for pos, ph in noun_candidates(text) if pos > verb_at]
    if not cands:
        return ""

    def class_hit(ph: str) -> int:
        return 1 if " ".join(ph.lower().split()[:3]) in filler_class else 0

    def rarity(ph: str) -> float:
        head = ph.lower().split()[-1]
        return idf.get(head, 0.0)

    scored = [((-class_hit(ph), -rarity(ph), pos - verb_at), ph) for pos, ph in cands]
    scored.sort(key=lambda x: x[0])
    return scored[0][1]
