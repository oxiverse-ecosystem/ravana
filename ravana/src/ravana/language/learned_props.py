"""Propositions learned at runtime — so a new fact can be COMPOSED, not recited.

The gap this closes
-------------------
Everything learned at inference time is stored as a whole definition string in
`engine._definitions`. The composer reads `data/props.jsonl`, a file built
offline, so a subject learned in conversation can only be answered by reciting
its stored sentence — recitation measured at 1.00 for exactly those subjects.

Harvesting turns each new definition into (subject, relation, target) rows so the
composer can build an answer from parts. Deliberately regex-based and offline of
spaCy: this runs inside a chat turn, and spaCy is a build-time dependency of the
extractor, not a runtime one.

Precision over recall: a missed relation costs a recitation, an invented one
costs a false answer. Every frame here is a narrow surface pattern.
"""
from __future__ import annotations

import json
import os
import re
from typing import List, Optional, Tuple

STORE = "props_learned.jsonl"

# (pattern, relation, group index holding the target)
_FRAMES: Tuple[Tuple[str, str, int], ...] = (
    (r"\bmade (?:of|from)\s+(.+?)(?:[.;,]|$)", "made_of", 1),
    (r"\b(?:is|are) (?:composed|formed) (?:of|from)\s+(.+?)(?:[.;,]|$)", "made_of", 1),
    # "is used for X" and the bare "tool used for X" both occur: the definition
    # stored at runtime is often the taught fragment WITHOUT the copula
    # ("a small metal tool used for cutting rope"), and requiring "is used" made
    # the extractor return NOTHING for those subjects — measured: a taught term
    # produced 0 propositions and could only ever be recited.
    (r"\bused (?:for|to)\s+(.+?)(?:[.;,]|$)", "used_for", 1),
    (r"\bserves (?:to|as)\s+(.+?)(?:[.;,]|$)", "used_for", 1),
    (r"\b(?:causes?|results? in|leads? to|produces?)\s+(.+?)(?:[.;,]|$)", "causes", 1),
    (r"\b(?:contains?|consists? of|includes?|comprises?)\s+(.+?)(?:[.;,]|$)", "has_part", 1),
    (r"\b(?:is|are) (?:found|located) in\s+(.+?)(?:[.;,]|$)", "located_in", 1),
    (r"\bpart of\s+(.+?)(?:[.;,]|$)", "part_of", 1),
)

# A relation whose "target" is a bare verb phrase reads badly: "used to eat" is
# fine, "used for eating quickly before winter" is a sentence fragment. Cap it.
MAX_TARGET_WORDS = 8
_BAD_TAIL = {"the", "a", "an", "of", "to", "and", "or", "with", "in", "on", "for",
             "by", "as", "that", "which", "it", "its", "their", "his", "her"}


def _clean(target: str) -> Optional[str]:
    t = " ".join(target.strip().strip(",;.").split())
    if not t:
        return None
    words = t.split()
    if len(words) > MAX_TARGET_WORDS:
        words = words[:MAX_TARGET_WORDS]
        t = " ".join(words)
    if t.split()[-1].lower() in _BAD_TAIL:
        return None
    if len(t) < 3:
        return None
    return t


def extract(subject: str, definition: str) -> List[Tuple[str, str]]:
    """(relation, target) pairs for a definition. Narrow frames only."""
    low = " " + definition.lower().strip() + " "
    out: List[Tuple[str, str]] = []
    seen = set()
    # identity: "X is a Y" -> is_a Y (head noun plus modifiers, before any that/which)
    m = re.search(r"\b(?:is|are)\s+(?:a|an|the)\s+([^.;,]+)", low)
    if not m:
        # A definition stored from conversation is often just the fragment "a
        # small metal tool used for cutting rope", with no copula at all.
        m = re.match(r"\s*(?:a|an|the)\s+([^.;,]+)", low)
    if m:
        head = re.split(r"\b(?:that|which|who|with|used|found|made|of)\b", m.group(1))[0]
        h = _clean(head)
        if h:
            out.append(("is_a", h))
            seen.add(("is_a", h))
    for pattern, rel, gi in _FRAMES:
        m = re.search(pattern, low)
        if not m:
            continue
        t = _clean(m.group(gi))
        if t and (rel, t) not in seen:
            out.append((rel, t))
            seen.add((rel, t))
    return out


class LearnedProps:
    """Append-only store of runtime propositions, deduped by (subject, rel, target)."""

    def __init__(self, root: str = "") -> None:
        if not root:
            here = os.path.dirname(os.path.abspath(__file__))
            root = here
            for _ in range(8):
                if os.path.exists(os.path.join(here, "data", "props.jsonl")):
                    root = here
                    break
                parent = os.path.dirname(here)
                if parent == here:
                    break
                here = parent
        self.root = root
        self.path = os.path.join(root, "data", STORE)
        self._keys = set()
        self._load_keys()

    def _load_keys(self) -> None:
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        e = json.loads(line)
                    except Exception:
                        continue
                    self._keys.add((e.get("subject"), e.get("relation"),
                                    (e.get("target") or "").lower()))
        except OSError:
            pass

    def add(self, subject: str, definition: str) -> int:
        """Harvest one definition. Returns how many NEW propositions were stored."""
        s = (subject or "").strip().lower()
        if not s or not definition:
            return 0
        rows = []
        for rel, target in extract(s, definition):
            key = (s, rel, target.lower())
            if key in self._keys:
                continue
            self._keys.add(key)
            rows.append({"subject": s, "relation": rel, "target": target,
                         "evidence": definition[:100], "source": "runtime"})
        if not rows:
            return 0
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
        except OSError:
            return 0
        return len(rows)

    def count(self) -> int:
        return len(self._keys)
