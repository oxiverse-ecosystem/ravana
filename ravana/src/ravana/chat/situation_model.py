"""Situation model: a forward-predicting frame that segments the conversation.

Why this exists
---------------
RAVANA was turn-local: every turn was parsed and answered with no model of what the
conversation was *about*, so it could not tell a continuation from a topic change, and
it kept nothing to resume. Human comprehension is episode-structured:

* Zwaan & Radvansky (1998) - a situation model indexed on time, space, causation,
  intentionality and protagonists; comprehension is its construction and updating.
* Zacks, Speer, Swallow, Braver & Reynolds (2007) - event segmentation theory: an
  event model predicts what happens next, and a boundary is PERCEIVED when its
  predictions become unreliable.
* Reynolds, Zacks & Braver (2007) - the portable part: keep a predictor of the next
  state, declare a boundary when squared prediction error exceeds a threshold,
  evaluated against a running estimate of recent surprise (not absolute novelty).
* Swallow, Zacks & Abrams (2009) - information at boundaries is preferentially
  encoded, so a boundary is also where a frame is flushed into episodic memory.
* Grosz, Joshi & Weinstein (1995) - centering: the backward-looking centre Cb is what
  the utterance is about, and continue/retain/shift is a taxonomy over it.

The load-bearing design choice is that prediction error is measured against a FORWARD
MODEL, never as distance between consecutive turns. Cosine distance between turn
embeddings is novelty; it cannot distinguish "new words, same event" from "same words,
new event", and that dissociation is exactly what the falsifier tests.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

#: Boundary threshold on the STANDARDISED prediction error. 2.0 is the review's
#: starting value: it is a z-score, so it self-calibrates to how surprising recent
#: input has been and does not need retuning per corpus.
THETA = 2.0
#: How many recent PE values feed the running mean/sd.
_WARMUP = 3


@dataclass
class Frame:
    """The current event model: what is happening, and what happens next."""

    frame_id: int
    turn_start: int
    centre: str = ""                      # the entity the frame is about (Cb)
    relations: List[str] = field(default_factory=list)
    entities: List[str] = field(default_factory=list)
    goal: str = ""
    props: List[Tuple[str, str, str]] = field(default_factory=list)
    # Engram identity (docs/IMPLEMENTATION_PLAN_MEMORY.md stage 0). A RESUMED
    # frame is a re-entered event: it keeps its content but gets a fresh id and
    # points at the frame it continues, because reusing the archived id
    # resurrected a closed episode and double-counted it.
    parent_frame_id: int = 0

    def absorbs(self, relation: str, subject: str, target: str) -> bool:
        """Slot substitution: same centre, new filler -> the event continues.

        This is the Reynolds condition. Without it, any new entity in a familiar
        relation would be read as an event change, which is how lexical novelty gets
        mistaken for discontinuity.
        """
        if not self.centre:
            return False
        if subject and subject != self.centre:
            return False
        # a relation already in this frame with a new target is a filler change
        return relation in self.relations


@dataclass
class ObserveResult:
    boundary: bool
    pe: float
    z: float
    transition: str          # continue | retain | shift
    frame_id: int
    episode_closed: bool = False


class SituationModel:
    """Transition-table forward model + frame stack + episode archive."""

    def __init__(self, theta: float = THETA) -> None:
        self.theta = theta
        # T[(relation, entity_class)] -> {next_relation: count}
        self.T: Dict[Tuple[str, str], Dict[str, int]] = {}
        self._pe_history: List[float] = []
        self.frame = Frame(frame_id=0, turn_start=0)
        self._next_frame_id = 1
        self.episodes: List[dict] = []
        self.turn = 0
        self._last_relation = ""

    # ── the forward model ────────────────────────────────────────────────────
    def _predict(self, relation: str, entity_class: str) -> Dict[str, float]:
        """P(next relation | this relation, entity class), with a POOLED fallback.

        MEASURED DEFECT on the first run: keying only on the entity class made the
        model blind exactly where segmentation matters. A brand-new subject has no
        row, so PE came out 0.0 and no boundary could ever fire -- the "novel
        entity" case degraded to no prediction at all. A pooled row (class "") is
        learned alongside the specific one and is used when the specific one is
        unseen, so a new entity in a familiar relation still gets a real prediction.
        """
        for key in ((relation, entity_class), (relation, "")):
            row = self.T.get(key, {})
            total = sum(row.values())
            if total:
                return {r: c / total for r, c in row.items()}
        return {}

    def _learn(self, relation: str, entity_class: str, nxt: str) -> None:
        for key in ((relation, entity_class), (relation, "")):
            row = self.T.setdefault(key, {})
            row[nxt] = row.get(nxt, 0) + 1

    # ── per-turn update ──────────────────────────────────────────────────────
    def observe(self, relation: str, subject: str, target: str,
                transition_hint: str = "") -> ObserveResult:
        """Feed one proposition; decide boundary and transition."""
        self.turn += 1
        relation = (relation or "state").strip().lower()
        subject = (subject or "").strip().lower()
        target = (target or "").strip().lower()
        entity_class = subject.split()[-1] if subject else ""

        # 1) prediction error against what this frame predicted
        if self._last_relation:
            probs = self._predict(self._last_relation, entity_class)
            p_hat = probs.get(relation, 1e-3 if probs else 1.0)
            pe = 1.0 - p_hat
        else:
            pe = 0.0                       # nothing predicted yet: not a boundary

        # 2) standardise against recent surprise (adaptive threshold)
        z = 0.0
        if len(self._pe_history) >= _WARMUP:
            mu = sum(self._pe_history[-_WARMUP:]) / _WARMUP
            var = sum((p - mu) ** 2 for p in self._pe_history[-_WARMUP:]) / _WARMUP
            # FLOOR THE SD. Measured defect on first run: an alternation that is
            # perfectly predicted gives sd = 0, so the division was skipped and
            # EVERY surprise scored z = 0 -- the detector could never fire on a
            # well-learned sequence, which is exactly when a real boundary matters.
            sd = max(math.sqrt(var), 0.05)
            z = (pe - mu) / sd
        self._pe_history.append(pe)

        # 3) a boundary needs BOTH high standardised error and non-absorbability
        absorbable = self.frame.absorbs(relation, subject, target)
        boundary = (z > self.theta) and not absorbable and bool(self.frame.props)

        episode_closed = False
        resumed = False
        # A RETURN to an earlier topic is not a shift: the archived frame is
        # restored. A lexical/embedding-distance classifier gets this wrong by
        # construction (Grosz & Sidner 1986: topic is the goal a segment serves).
        if subject and not boundary:
            for i, ep in enumerate(self.episodes):
                if ep.get("centre") == subject:
                    # RESUME gets a FRESH id (plan stage 0). Reusing the archived
                    # frame_id made a re-entered event indistinguishable from the
                    # closed one, so any count over engrams counted it twice.
                    restored = Frame(frame_id=self._next_frame_id,
                                     turn_start=self.turn,
                                     centre=ep["centre"],
                                     relations=list(ep.get("relations", [])),
                                     entities=list(ep.get("entities", [])),
                                     props=list(ep.get("props", [])),
                                     parent_frame_id=ep["frame_id"])
                    self._next_frame_id += 1
                    self.frame = restored
                    self.episodes.pop(i)
                    resumed = True
                    break

        if boundary:
            self.episodes.append({
                "frame_id": self.frame.frame_id,
                "turns": (self.frame.turn_start, self.turn - 1),
                "centre": self.frame.centre,
                "relations": list(self.frame.relations),
                "entities": list(self.frame.entities),
                "props": list(self.frame.props),
                "parent_frame_id": self.frame.parent_frame_id,
            })
            episode_closed = True
            # classify against the frame we just CLOSED, not the fresh one --
            # measured: classifying after the reset reported "continue" on a
            # boundary turn because the new frame had no centre yet.
            old_centre = self.frame.centre
            old_rels = list(self.frame.relations)
            self.frame = Frame(frame_id=self._next_frame_id, turn_start=self.turn)
            self._next_frame_id += 1
        else:
            old_centre, old_rels = self.frame.centre, list(self.frame.relations)

        # 4) classify the turn (centering: continue / retain / shift / resume)
        if resumed:
            transition = "resume"
        elif not old_centre:
            transition = "continue"
        elif subject and subject == old_centre:
            transition = "continue" if relation in old_rels else "retain"
        elif subject and relation in old_rels:
            transition = "retain"
        elif boundary:
            transition = "shift"
        else:
            transition = "retain" if absorbable else "shift"

        # 5) update the frame
        if not self.frame.centre and subject:
            self.frame.centre = subject
        if relation not in self.frame.relations:
            self.frame.relations.append(relation)
        for e in (subject, target):
            if e and e not in self.frame.entities:
                self.frame.entities.append(e)
        self.frame.props.append((relation, subject, target))

        # 6) learn the transition for next time
        if self._last_relation:
            self._learn(self._last_relation, entity_class, relation)
        self._last_relation = relation

        return ObserveResult(boundary=boundary, pe=pe, z=z,
                             transition=transition, frame_id=self.frame.frame_id,
                             episode_closed=episode_closed)

    # ── read-out ─────────────────────────────────────────────────────────────
    def thread_text(self) -> str:
        """A short phrase for what the conversation is currently about."""
        if not self.frame.centre:
            return ""
        rels = ", ".join(self.frame.relations[:3])
        return f"{self.frame.centre} ({rels})" if rels else self.frame.centre

    def recent_props(self, n: int = 6) -> List[Tuple[str, str, str]]:
        return list(self.frame.props[-n:])
