"""Attribute questions answered from relations RAVANA learned, not from a list I wrote.

The defect this replaces (measured in live chat, three phrasings of one intent):

    "what is the capital of peru"   -> recited the PERU definition
    "what is the capital of japan"  -> recited the JAPAN definition
    "what is japan's capital"       -> treated "capital" as a homonym
    "japan capital city"            -> honest, but only after the others confabulated

The grounder keeps the topic noun and drops the relation, so a question ASKING FOR an
attribute was answered as a question ABOUT the entity.

The first fix I wrote carried a hand-authored tuple of twelve attribute words
("capital", "population", "currency", ...). That is the thing the project's standing rule
forbids: an answer shaped by text I authored is not learning. This module mines the
vocabulary out of the store instead.

What the store already knows: targets of the form "<attribute> ... of <owner>"
("paris is_a capital largest city of France"). Reading every `is_a` target with that shape
yields 412 attribute words and 659 owners, with `capital` the most frequent at 52. Nothing
here is typed by hand -- the vocabulary, the owners and the fillers all come from ingested
text, so answering "what is the capital of peru" works only because Wikipedia prose taught
the construction and named Lima.

Reverse direction matters: the store records city-FIRST facts, so the answer to
"<attr> of <owner>" is the SUBJECT of a row whose target names both.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional

# Words that carry no attribute meaning when they open a target span. This is a
# closed-class list (articles/quantifiers), the same kind every stopword list uses --
# it filters structure, it does not supply the attribute vocabulary.
_LEAD_STOP = {"a", "an", "the", "any", "some", "one", "e.g", "eg", "i.e", "ie"}

_OF_PATTERN = re.compile(r"^([a-z][a-z\-]*)\b([^,;:]*?)\bof\b (.+)$")

# An attribute is kept when the store shows it in the "<attr> of <owner>" shape at least
# this many times. Not tuned against any benchmark: 412 words survive at >=1 and the long
# tail is mostly span noise ("part", "type", "set"), so the cut is where a word stops
# being a one-off extraction artefact.
MIN_SUPPORT = 3


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def learn(rows: List[dict]) -> dict:
    """Mine "<attribute> ... of <owner>" from the store into a reverse index."""
    attrs: Counter = Counter()
    index: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if (r.get("relation") or "") != "is_a":
            continue
        target = _norm(r.get("target") or "")
        subject = _norm(r.get("subject") or "")
        if not target or not subject:
            continue
        m = _OF_PATTERN.match(target)
        if not m:
            continue
        attr = m.group(1)
        owner = _norm(m.group(3))
        if attr in _LEAD_STOP or not owner or len(owner.split()) > 6:
            continue
        attrs[attr] += 1
        if subject not in index[owner][attr]:
            index[owner][attr].append(subject)
    # A structured relation qualifies as an attribute by how many ENTITIES carry it, not
    # by prose phrasing: the infobox harvester produced `currency` for 40+ countries while
    # Wikipedia prose never says "currency of <country>", so prose-support alone left
    # "what is the currency of kenya" unanswerable despite the fact being stored.
    fwd_entities: Counter = Counter()
    fwd_seen = defaultdict(set)
    for r in rows:
        rel = _norm(r.get("relation") or "")
        subj = _norm(r.get("subject") or "")
        if not rel or not subj or rel in _LEAD_STOP:
            continue
        if subj not in fwd_seen[rel]:
            fwd_seen[rel].add(subj)
            fwd_entities[rel] += 1
    kept = {a: n for a, n in attrs.items() if n >= MIN_SUPPORT}
    for rel, n in fwd_entities.items():
        if n >= MIN_SUPPORT and rel not in kept:
            kept[rel] = n
    # FORWARD direction: a row whose relation is itself a learned attribute name
    # (an infobox "capital = Lima" ingested as relation `capital`) is a direct fact.
    # Both directions are data-driven: the attribute vocabulary comes from prose
    # "<attr> of <owner>" targets, and the forward fillers come from structured rows.
    forward: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        rel = _norm(r.get("relation") or "")
        if rel not in kept:
            continue
        subject = _norm(r.get("subject") or "")
        target = _norm(r.get("target") or "")
        if not subject or not target:
            continue
        if target not in forward[subject][rel]:
            forward[subject][rel].append(target)
    return {
        "attrs": kept,
        "forward": {o: dict(a) for o, a in forward.items()},
        "index": {o: {a: f for a, f in by_attr.items() if a in kept}
                  for o, by_attr in index.items()},
    }


def save(table: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(table, fh)


def load(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def attribute_in_question(question: str, table: dict) -> str:
    """Which LEARNED attribute word is the question asking about (else "").

    Deliberately vocabulary-free on my side: the candidates come from `table["attrs"]`,
    so a word I never thought of is answerable the moment ingested text used it.
    """
    q = _norm(question)
    if not q:
        return ""
    for attr in table.get("attrs", {}):
        if attr not in q:
            continue
        if re.search(r"(?<![a-z])%s(?![a-z])" % re.escape(attr), q):
            return attr
    return ""


def owner_in_question(question: str, attr: str, fallback: str) -> str:
    """The owner the question asks about: '<attr> of <owner>', '<owner>'s <attr>', or the
    grounded subject."""
    q = _norm(question)
    m = re.search(r"%s\s+(?:of|for|in)\s+(.+)$" % re.escape(attr), q)
    if m:
        cand = re.sub(r"[?.!,]+$", "", m.group(1)).strip()
        cand = re.sub(r"^(?:the|a|an)\s+", "", cand)
        if cand:
            return cand
    m = re.search(r"(.+?)'s\s+%s\b" % re.escape(attr), q)
    if m:
        cand = re.sub(r"^(?:what\s+is|whats|what's|tell\s+me)\s+", "", m.group(1)).strip()
        cand = re.sub(r"^(?:the|a|an)\s+", "", cand)
        if cand:
            return cand
    return _norm(fallback)


def parse_question(question: str, table: dict):
    """(attribute, owner) when the question carries an explicit attribute construction.

    Two things this must not do, both measured:

    1. Match an attribute word anywhere. The 61 learned attributes include structural
       words ("part", "set", "type", "form"), so "what is a set in mathematics" would be
       read as a question about the attribute `set` of `mathematics`.
    2. Pick whichever attribute happens to come first in the table: iterating the table
       and checking the construction afterwards returned None for "what is japan's
       capital" simply because an unrelated learned word matched earlier in iteration
       order. Each candidate is now tested against its own construction.

    A definite construction is required: "the <attr> of <owner>", "<owner>'s <attr>", or
    the terse "<owner> <attr>" form when <owner> is an owner the store actually knows.
    Indefinite phrasing ("a type of cell") is a class question, not an attribute lookup.
    """
    q = _norm(question)
    if not q:
        return None
    owners = table.get("index", {})

    def _clean(x: str) -> str:
        x = re.sub(r"[?.!,]+$", "", x).strip()
        return re.sub(r"^(?:the|a|an)\s+", "", x)

    # Sparse content-addressable pre-filter: only test attributes and owners
    # whose surface strings actually appear in the normalized query `q`, rather
    # than compiling O(|attrs| * |owners|) regexes on every turn.
    candidate_attrs = [attr for attr in table.get("attrs", {}) if attr and attr in q]
    if not candidate_attrs:
        return None

    has_the = "the " in q
    has_poss = "'s " in q
    candidate_owners = [
        owner for owner in owners
        if owner and q.startswith(owner + " ")
    ]

    for attr in candidate_attrs:
        a = re.escape(attr)
        # "the capital of japan" / "the capital for japan"
        if has_the:
            m = re.search(r"(?<![a-z])the\s+%s\s+(?:of|for)\s+(.+)$" % a, q)
            if m:
                cand = _clean(m.group(1))
                if cand:
                    return (attr, cand)
        # "japan's capital"
        if has_poss:
            m = re.search(r"(.+?)'s\s+%s(?![a-z])" % a, q)
            if m:
                cand = _clean(re.sub(r"^(?:what\s+is|whats|what's|what|tell\s+me)\s+",
                                     "", m.group(1)).strip())
                if cand:
                    return (attr, cand)
        # terse form: "japan capital city" -- only when the owner is one the store knows
        for owner in candidate_owners:
            if re.match(r"(?<![a-z])%s\s+%s(?![a-z])" % (re.escape(owner), a), q):
                return (attr, owner)
    return None


def answer(question: str, subject: str, table: dict) -> Optional[str]:
    """Compose "<filler> is the <attr> of <owner>." from learned relations, or None.

    Owner resolution goes through parse_question so there is ONE parser: an earlier
    version parsed in the caller and re-parsed here with a different fallback, and the
    empty-owner fallback prefix-matched every owner in the table -- "japan capital city"
    answered with London.
    """
    parsed = parse_question(question, table)
    if not parsed:
        # allow an explicit caller-supplied owner (used by the engine, which has already
        # grounded the subject from the question)
        attr = attribute_in_question(question, table)
        if not attr or not subject:
            return None
        parsed = (attr, _norm(subject))
    attr, owner = parsed
    owner = _norm(owner)
    if not owner:
        return None
    fwd = (table.get("forward", {}) or {}).get(owner, {}) or {}
    if fwd.get(attr):
        return "%s's %s is %s." % (owner, attr, fwd[attr][0])
    by_owner = table.get("index", {}).get(owner) or {}
    fillers = by_owner.get(attr) or []
    if not fillers:
        for cand_owner in table.get("index", {}):
            if not cand_owner:
                continue
            if cand_owner == owner or cand_owner.startswith(owner + " ") or owner.startswith(cand_owner + " "):
                fillers = (table["index"][cand_owner].get(attr) or [])
                if fillers:
                    owner = cand_owner
                    break
    if not fillers:
        return None
    return "%s is the %s of %s." % (fillers[0], attr, owner)
