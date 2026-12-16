"""Activation-based goal stack for multi-turn interrupt and resume.

Defect (Phase 46): `SituationModel` archives episodes at boundaries, but nothing
consumes them, so an interrupted request is lost and never returned to.

Brain mechanism (Altmann & Trafton 2002, *Memory for goals: An activation-based
model*, Cognitive Science 26:39-83):
* Goals reside in an activation-based memory rather than a pure LIFO stack.
* Activation decays each turn (`DECAY`), so old unmentioned goals fade naturally.
* Mentioning a goal's subject boosts its activation (`BOOST`), allowing an
  earlier interrupted goal to outrank a more recent one when cued.
* An interruption SUSPENDS the active goal rather than deleting it.
* Resumption fires at the end of a turn ONLY when no new request is open and
  the top suspended goal clears `RESUME_THRESHOLD`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

#: Per-turn activation decay. 0.82^3 = 0.551 after a 3-turn digression
#: (above RESUME_THRESHOLD); 0.82^7 = 0.249 (fades after ~7 unmentioned turns).
DECAY = 0.82
#: Activation boost when a goal's subject is mentioned in the current turn.
BOOST = 0.45
#: Starting activation for a newly opened goal.
INITIAL_ACTIVATION = 1.0
#: Maximum activation cap so repeated mentions cannot dominate forever.
MAX_ACTIVATION = 1.5
#: Minimum activation required to proactively resume a suspended goal.
RESUME_THRESHOLD = 0.25

ACTIVE, SUSPENDED, COMPLETED = "active", "suspended", "completed"


@dataclass
class Goal:
    kind: str
    subject: str
    created_turn: int
    activation: float = INITIAL_ACTIVATION
    status: str = ACTIVE
    last_touch: int = 0


class GoalStack:
    """Activation-based goal memory supporting interrupt -> suspend -> resume."""

    def __init__(
        self,
        decay: float = DECAY,
        boost: float = BOOST,
        resume_threshold: float = RESUME_THRESHOLD,
        use_activation: bool = True,
    ) -> None:
        self.decay = decay
        self.boost = boost
        self.resume_threshold = resume_threshold
        self.use_activation = use_activation
        self.goals: List[Goal] = []
        self.resumed_history: List[Tuple[int, str]] = []

    def step_turn(self, turn: int, user_text: str, active_subject: str = "") -> None:
        """Decay all open goals and boost any whose subject is mentioned."""
        low = (user_text or "").lower()
        act_subj = (active_subject or "").strip().lower()
        for g in self.goals:
            if g.status == COMPLETED:
                continue
            if self.use_activation:
                g.activation *= self.decay
                if g.subject and (g.subject in low or g.subject == act_subj):
                    g.activation = min(MAX_ACTIVATION, g.activation + self.boost)
                    g.last_touch = turn

    def open_goal(self, kind: str, subject: str, turn: int) -> Optional[Goal]:
        """Open a goal for `subject`, suspending any different active goal."""
        subj = (subject or "").strip().lower()
        if not subj:
            return None
        # Interruption suspends (never deletes) any different active goal.
        for g in self.goals:
            if g.status == ACTIVE and g.subject != subj:
                g.status = SUSPENDED
        # Reactivate if already present and not completed.
        for g in self.goals:
            if g.status != COMPLETED and g.subject == subj:
                g.status = ACTIVE
                g.kind = kind or g.kind
                g.last_touch = turn
                if self.use_activation:
                    g.activation = min(
                        MAX_ACTIVATION,
                        max(g.activation, INITIAL_ACTIVATION) + 0.2,
                    )
                return g
        goal = Goal(
            kind=kind or "request",
            subject=subj,
            created_turn=turn,
            activation=INITIAL_ACTIVATION,
            status=ACTIVE,
            last_touch=turn,
        )
        self.goals.append(goal)
        return goal

    def suspend_active(self, subject: str = "") -> None:
        """Suspend active goal(s), e.g. when SituationModel closes an episode."""
        subj = (subject or "").strip().lower()
        for g in self.goals:
            if g.status == ACTIVE and (not subj or g.subject == subj):
                g.status = SUSPENDED

    def complete_active(self, subject: str = "") -> None:
        """Mark active goal(s) completed when acknowledged or finished."""
        subj = (subject or "").strip().lower()
        for g in self.goals:
            if g.status == ACTIVE and (not subj or g.subject == subj):
                g.status = COMPLETED

    def active_goals(self) -> List[Goal]:
        return [g for g in self.goals if g.status == ACTIVE]

    def suspended_goals(self) -> List[Goal]:
        return [g for g in self.goals if g.status == SUSPENDED]

    def top_suspended(self) -> Optional[Goal]:
        """Return the highest-activation suspended goal above threshold.

        When `use_activation` is False (ablation), returns the oldest suspended
        goal in insertion order (FIFO) so activation-based ordering is removed.
        """
        cands = [g for g in self.goals if g.status == SUSPENDED]
        if not cands:
            return None
        if not self.use_activation:
            return cands[0]
        eligible = [g for g in cands if g.activation >= self.resume_threshold]
        if not eligible:
            return None
        return max(eligible, key=lambda g: (g.activation, g.last_touch, g.created_turn))

    def mark_resumed(self, goal: Goal, turn: int) -> None:
        goal.status = COMPLETED
        goal.last_touch = turn
        self.resumed_history.append((turn, goal.subject))
