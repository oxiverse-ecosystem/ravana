"""Chasing a gap across turns: a ledger, not a queue.

The measured defect (Phase 40a baseline): the agent asked nothing, exposed no pending
gaps, and "what were you going to ask me?" was answered with "hello. we were on quokka."
The root cause was in `InformationGapTracker.mark_asked`, which POPS the gap from the
queue -- so a gap existed for exactly one turn and could never be chased.

What the literature licenses (full review: docs/research/reports/curiosity_followthrough.md):

* A gap is measured against a REFERENCE POINT and is non-monotonic in knowledge:
  `p(1-p)` peaks at half-knowledge (Loewenstein 1994; Kang et al. 2009). Asking about
  total unknowns or near-knowns is the wrong shape.
* Learning progress, not novelty, sustains pursuit (Oudeyer & Kaplan 2007;
  Schmidhuber 2010). A gap that yields nothing gets demoted, not re-asked.
* Curiosity write-enables encoding nearby (Gruber, Gelman & Ranganath 2014) -- so a fact
  met while a gap is open is worth more.
* The Zeigarnik MEMORY advantage does not replicate, but the RESUMPTION tendency does
  (Ghibellini & Meier 2025). A gap is therefore an action tendency with a due time, not
  a stronger trace.
* On a non-answer humans REPAIR, they do not repeat (Schegloff, Jefferson & Sacks 1977):
  narrow, offer a candidate, lower the imposition, defer, go dormant -- with a small
  budget.

Refusals (anti-patterns from the review): verbatim re-asking, a fixed list of "curious"
phrases, uniform random choice, asking about everything, an LLM writing the question.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

#: Turns before a gap is looked at again: spaced, not every turn.
BASE_DUE = 4
#: A gap may be pursued at most this many times before it goes dormant.
MAX_ATTEMPTS = 2
#: Progress must be positive at least once in this many touches, or the gap demotes.
LP_PATIENCE = 3
#: Ask only when priority clears this. The priority scale is bounded: gap magnitude
#: peaks at 0.25 (p=0.5, salience 1, no dependents), so with lp_hat <= 1 the maximum
#: priority is ~0.25. The threshold is therefore ~a third of the maximum -- anything
#: calibrated against an unnormalised scale would either never fire or always fire.
ASK_THRESHOLD = 0.08

OPEN, ASKED, DORMANT, CLOSED = "open", "asked", "dormant", "closed"


@dataclass
class GapRecord:
    term: str
    p_know: float = 0.35          # probability the agent could already answer
    salience: float = 1.0         # set when the term was contrasted with a schema
    dependents: int = 0           # blocked inferences/plans that need this term
    exposures: int = 0
    attempts: int = 0
    rung: int = 0
    lp_hat: float = 0.5           # learned estimate of learning progress
    due_at: int = 0
    status: str = OPEN
    first_turn: int = 0
    last_touch: int = 0
    forms: List[str] = field(default_factory=list)   # surface forms already used
    closed_by: str = ""

    def gap_magnitude(self) -> float:
        """`salience * p(1-p) * sqrt(1+dependents)` -- the inverted-U.

        Half-knowledge is the most curious state; a total unknown is not worth a
        question yet, because there is nothing to attach the answer to.
        """
        p = max(0.02, min(0.98, self.p_know))
        return self.salience * p * (1.0 - p) * math.sqrt(1.0 + max(0, self.dependents))


class GapLedger:
    """Persistent, ordered, with a clock and a terminal condition per gap."""

    def __init__(self, path: Optional[str] = None) -> None:
        self.gaps: Dict[str, GapRecord] = {}
        self.path = path
        self.counters: Dict[str, int] = {
            "opened": 0,
            "asked": 0,
            "closed": 0,
            "dormant": 0,
        }
        self.ask_p_know_history: List[float] = []
        if path and os.path.exists(path):
            self._load()

    # ── writes ───────────────────────────────────────────────────────────────
    def register(self, term: str, turn: int, p_know: float = 0.35,
                 salience: float = 1.0, dependents: int = 0) -> Optional[GapRecord]:
        t = (term or "").strip().lower()
        if not t:
            return None
        g = self.gaps.get(t)
        if g is not None:
            if g.status == CLOSED:
                # A closed gap is not re-opened by seeing the term again -- that is
                # how a system rediscovers the same unknown forever.
                return None
            g.exposures += 1
            g.last_touch = turn
            return g
        # A FRESH gap is askable at once. Measured defect: setting due_at to
        # turn + BASE_DUE here made every first ask impossible -- the ledger vetoed
        # the very gap that had just been noticed, so the agent registered gaps it
        # could never raise. Incubation/spacing belongs to RETRIES (on_non_answer),
        # not to first contact.
        g = GapRecord(term=t, p_know=p_know, salience=salience,
                      dependents=dependents, first_turn=turn, last_touch=turn,
                      due_at=turn)
        self.gaps[t] = g
        self.counters["opened"] += 1
        self._save()
        return g

    def record_touch(self, term: str, gained: float) -> None:
        """`gained` is information actually obtained in [0,1] (new props, a definition).

        This is the learning-progress channel: nothing gained on repeated touches
        demotes the gap instead of re-asking it.
        """
        g = self.gaps.get((term or "").strip().lower())
        if g is None:
            return
        g.exposures += 1
        g.p_know = max(0.02, min(0.98, g.p_know + 0.45 * gained))
        # exponential moving estimate of progress
        g.lp_hat = 0.6 * g.lp_hat + 0.4 * float(gained)
        if gained <= 0 and g.exposures >= LP_PATIENCE and g.lp_hat < 0.2:
            if g.status != DORMANT:
                self.counters["dormant"] += 1
            g.status = DORMANT
        self._save()

    def close(self, term: str, by: str = "answered") -> None:
        g = self.gaps.get((term or "").strip().lower())
        if g is None:
            return
        if g.status != CLOSED:
            self.counters["closed"] += 1
        g.status = CLOSED
        g.closed_by = by
        g.p_know = 0.95
        self._save()

    def on_non_answer(self, term: str, turn: int) -> None:
        """Advance the repair ladder. Never a verbatim re-ask."""
        g = self.gaps.get((term or "").strip().lower())
        if g is None:
            return
        g.attempts += 1
        g.rung += 1
        g.lp_hat = 0.6 * g.lp_hat + 0.4 * 0.0
        # spaced retry: base * 2^rung
        g.due_at = turn + BASE_DUE * (2 ** g.rung)
        if g.attempts >= MAX_ATTEMPTS or g.rung >= 3:
            if g.status != DORMANT:
                self.counters["dormant"] += 1
            g.status = DORMANT
        else:
            g.status = OPEN
        self._save()

    def mark_asked(self, term: str, turn: int, form: str = "") -> None:
        """The gap stays in the ledger -- this is the whole point of Phase 43."""
        g = self.gaps.get((term or "").strip().lower())
        if g is None:
            return
        # Asking is not a FAILED pursuit: attempts counts non-answers. Incrementing
        # here made a single unanswered question consume the whole budget and go
        # dormant on the first refusal.
        self.counters["asked"] += 1
        self.ask_p_know_history.append(round(g.p_know, 3))
        g.status = ASKED
        g.last_touch = turn
        g.due_at = turn + BASE_DUE
        if form:
            g.forms.append(form)
        self._save()

    # ── read ─────────────────────────────────────────────────────────────────
    def priority(self, g: GapRecord, turn: int) -> float:
        if g.status not in (OPEN,):
            return 0.0
        if turn < g.due_at:
            return 0.0
        novelty = 1.0 / (1.0 + 0.6 * g.exposures)
        return (g.gap_magnitude() * max(0.0, g.lp_hat) * novelty
                / (1.0 + g.attempts))

    def next_ask(self, turn: int, propensity: float = 1.0,
                 form_fn=None) -> Optional[GapRecord]:
        """The single gap worth asking about now, or None.

        `propensity` comes from the affect state (arousal raises it, low mood lowers
        it) -- so curiosity is modulated by how the agent feels, not just by gaps.
        """
        # Propensity is a GATE, not a multiplier. Measured: multiplying a typical
        # priority (~0.11) by a normal-state propensity (~0.59) put every real gap
        # below the threshold, so the agent registered gaps and asked none of them.
        # Low mood still suppresses the ask -- through the gate.
        if propensity < 0.35:
            return None
        best, best_p = None, ASK_THRESHOLD
        for g in self.gaps.values():
            p = self.priority(g, turn)
            if p <= best_p:
                continue
            # never repeat a surface form for the same gap
            if form_fn is not None:
                try:
                    if form_fn(g) in g.forms:
                        continue
                except Exception:
                    pass
            best, best_p = g, p
        return best

    def pending(self) -> List[GapRecord]:
        return sorted((g for g in self.gaps.values()
                       if g.status in (OPEN, ASKED)),
                      key=lambda g: -g.gap_magnitude())

    def last_asked(self) -> Optional[GapRecord]:
        for status in (ASKED, DORMANT):
            asked = [g for g in self.gaps.values() if g.status == status]
            if asked:
                return max(asked, key=lambda g: g.last_touch)
        return None

    def summary(self) -> str:
        """A phrase for the self-report path, composed from state."""
        g = self.last_asked()
        if g is None:
            p = self.pending()
            if not p:
                return ""
            g = p[0]
        if g.status in (ASKED, DORMANT):
            return f"i asked about {g.term} and never got a clean answer"
        return f"i still want to know about {g.term}"

    def stats(self, turn: int = 0) -> Dict[str, object]:
        """Return lifecycle counters and p_know bucket distribution."""
        by_status = {OPEN: 0, ASKED: 0, DORMANT: 0, CLOSED: 0}
        buckets = {"low": 0, "mid": 0, "high": 0}
        asked_buckets = {"low": 0, "mid": 0, "high": 0}
        for g in self.gaps.values():
            by_status[g.status] = by_status.get(g.status, 0) + 1
            b = "low" if g.p_know < 0.25 else ("high" if g.p_know > 0.75 else "mid")
            buckets[b] += 1
        for pk in self.ask_p_know_history:
            b = "low" if pk < 0.25 else ("high" if pk > 0.75 else "mid")
            asked_buckets[b] += 1
        rows = [
            {
                "term": g.term,
                "p_know": round(g.p_know, 3),
                "gap": round(g.gap_magnitude(), 4),
                "priority": round(self.priority(g, turn), 4),
                "status": g.status,
                "exposures": g.exposures,
                "attempts": g.attempts,
            }
            for g in self.gaps.values()
        ]
        return {
            "counters": dict(self.counters),
            "by_status": by_status,
            "opened_buckets": buckets,
            "asked_buckets": asked_buckets,
            "gaps": rows,
        }

    # ── persistence ──────────────────────────────────────────────────────────
    def _save(self) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            data = {t: {"term": g.term, "p_know": g.p_know, "salience": g.salience,
                        "dependents": g.dependents, "exposures": g.exposures,
                        "attempts": g.attempts, "rung": g.rung, "lp_hat": g.lp_hat,
                        "due_at": g.due_at, "status": g.status,
                        "first_turn": g.first_turn, "last_touch": g.last_touch,
                        "forms": g.forms, "closed_by": g.closed_by}
                    for t, g in self.gaps.items()}
            with open(self.path, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
        except Exception:
            pass

    def _load(self) -> None:
        try:
            with open(self.path, encoding="utf-8") as fh:
                data = json.load(fh)
            for t, d in (data or {}).items():
                self.gaps[t] = GapRecord(**{k: d[k] for k in d
                                            if k in GapRecord.__dataclass_fields__})
        except Exception:
            pass
