"""Variety without lying: two repetition budgets, never one.

The defect (Phase 40a baseline): the same question asked twice returned word-for-word
identical text -- measured similarity **1.000** ("Gravity is a fundamental force." twice).

What the literature licenses (full review: docs/research/reports/response_variety.md),
and the one finding that decides the design:

**Humans conserve lexis and vary structure.** Structural priming is robust (odds ratio
1.67 lexically independent; Mahowald et al. 2016) while an established term is sticky --
speakers form conceptual pacts and resist renaming (Brennan & Clark 1996). Repetition of
a repeated word even REDUCES the N400 (Rugg 1990). So the naive fix -- penalise recently
used words -- inverts the evidence and produces the failure where one object is called
three things in one conversation.

Therefore TWO budgets, applied at different levels:

* `TermLedger` -- established referents keep their term, reuse weight 1.0, never
  penalised. A change of term is a change of construal and costs re-grounding.
* `FactLedger` -- what has already been ASSERTED. Re-asserting a proposition is a
  Gricean quantity violation whether it is phrased the same way or differently, so the
  response must either add something new about the subject or mark the redundancy.

Refusals (anti-patterns from the review): random synonym substitution, template rotation
tables, an LLM paraphraser. Every alternative here comes from a store the system already
has -- a second definition, or a proposition about the same subject.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

#: How many turns a fact stays "just said". Beyond this, saying it again is a fresh
#: contribution rather than redundancy.
RECENT_TURNS = 3


@dataclass
class SpokenFact:
    key: str
    subject: str
    turn: int
    text: str


@dataclass
class TermLedger:
    """Conceptual pacts: a referent's established name, and it does not move."""

    pacts: Dict[str, str] = field(default_factory=dict)
    established_turn: Dict[str, int] = field(default_factory=dict)

    def establish(self, referent: str, term: str, turn: int) -> None:
        r = (referent or "").strip().lower()
        if not r or not term:
            return
        if r not in self.pacts:
            self.pacts[r] = term
            self.established_turn[r] = turn

    def term_for(self, referent: str) -> str:
        return self.pacts.get((referent or "").strip().lower(), "")

    def reuse_weight(self, referent: str) -> float:
        """Always 1.0 -- the point of a pact is that reuse is CORRECT, not costly."""
        return 1.0


class SpeechLedger:
    """What was said recently, and in what words."""

    def __init__(self) -> None:
        self.terms = TermLedger()
        self.spoken: List[SpokenFact] = []
        self.frames: Dict[str, int] = {}

    # ── writes ───────────────────────────────────────────────────────────────
    @staticmethod
    def fact_key(subject: str, text: str) -> str:
        norm = re.sub(r"[^a-z0-9 ]+", "", (text or "").lower())
        norm = re.sub(r"\s+", " ", norm).strip()
        return hashlib.sha1(f"{(subject or '').lower()}|{norm}".encode()).hexdigest()[:16]

    def record(self, subject: str, text: str, turn: int, frame: str = "") -> str:
        key = self.fact_key(subject, text)
        self.spoken.append(SpokenFact(key=key, subject=(subject or "").lower(),
                                      turn=turn, text=text or ""))
        if frame:
            self.frames[frame] = turn
        if len(self.spoken) > 200:
            self.spoken = self.spoken[-200:]
        return key

    def note_term(self, referent: str, term: str, turn: int) -> None:
        self.terms.establish(referent, term, turn)

    # ── reads ────────────────────────────────────────────────────────────────
    def was_said(self, subject: str, text: str, turn: int) -> bool:
        key = self.fact_key(subject, text)
        return any(f.key == key and turn - f.turn <= RECENT_TURNS
                   for f in self.spoken)

    def recently_said_about(self, subject: str, turn: int) -> List[str]:
        s = (subject or "").lower()
        return [f.text for f in self.spoken
                if f.subject == s and turn - f.turn <= RECENT_TURNS]

    def repetition_rate(self, turn: int, window: int = 6) -> float:
        recent = [f for f in self.spoken if turn - f.turn <= window]
        if len(recent) < 2:
            return 0.0
        keys = [f.key for f in recent]
        return 1.0 - (len(set(keys)) / len(keys))
