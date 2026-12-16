"""Affect as a state that something reads, not a word the agent says.

The measured baseline was stark: after "i'm really low today, nothing is working" the
agent had NO affect state (`None`), replied "Low sounds raw." -- a topic association on
the word "low" -- and the next answer was untouched by it.

What the literature licenses (full review in docs/research/reports/emotion_dynamics.md):

* Core affect is two-dimensional and continuous -- valence x arousal (Russell 1980,
  2003). Emotion *words* are downstream labels computed on read, never stored fields.
* Appraisal is a scoring function whose output is a VECTOR, and that vector is the only
  writer of affect (Scherer 2001, 2009). Otherwise the cause is fiction.
* Affect integrates as an Ornstein-Uhlenbeck process: set point, inertia, variability
  (Kuppens, Oravecz & Tuerlinckx 2010). The discrete analogue is a leaky integrator.
* Timescales differ: emotion (seconds-minutes), mood (hours), temperament (stable).
  In a turn-based agent that becomes three integrators with different lambdas.
* Mood-congruent retrieval is real but WEAK and mostly self-referent (Matt, Vazquez &
  Campbell 1992) -- a prior on retrieval, never a filter.

Two refusals, both from the review's anti-pattern list:
1. User sentiment is NOT the agent's appraisal. Sentiment is an observation of the
   user; appraisal is the agent's evaluation of its own situation. Conflating them is
   the commonest way affect becomes decorative.
2. **A scalar no module reads is deleted in the same commit that adds it.** Every
   value here is read by `verbosity_bias()`, `ask_propensity()` or the self-report
   stance; those readers are wired and tested.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

# ── dynamics constants ───────────────────────────────────────────────────────
#: Emotion decays fast (the episode is over in a few turns)...
LAMBDA_EMOTION = 0.35
#: ...mood integrates slowly. ln(0.5)/ln(0.85) ~= 4.3 turns half-life: one number
#: decides whether mood is a state or a gesture.
LAMBDA_MOOD_V = 0.85
LAMBDA_MOOD_A = 0.75
#: Temperament: a very slow running mean that acts as the attractor.
LAMBDA_SETPOINT = 0.995


def half_life(lam: float) -> float:
    return math.log(0.5) / math.log(lam) if 0 < lam < 1 else 0.0


@dataclass
class Appraisal:
    """Scherer's stimulus evaluation checks, each in [-1, 1].

    Not orthogonal in reality (Moors, Ellsworth, Scherer & Frijda 2013) -- goal
    conduciveness and control covary -- which is why they are projected through W
    onto two dimensions rather than trusted as independent channels.
    """

    novelty: float = 0.0        # -> arousal
    relevance: float = 0.0      # -> |valence| weight
    conduciveness: float = 0.0  # -> valence (main driver)
    urgency: float = 0.0        # -> arousal
    control: float = 0.0        # -> valence, and reduces arousal
    norm: float = 0.0           # -> valence (social/moral congruence)

    def as_dict(self) -> Dict[str, float]:
        return {"novelty": self.novelty, "relevance": self.relevance,
                "conduciveness": self.conduciveness, "urgency": self.urgency,
                "control": self.control, "norm": self.norm}


def project(a: Appraisal) -> Tuple[float, float]:
    """Project appraisal onto (valence, arousal).

    Weights are the SIGN STRUCTURE from appraisal theory, not fitted values:
    conduciveness drives valence, norm congruence adds to it, control helps a little
    and damps arousal; urgency and novelty drive arousal. Signs are what the theory
    constrains; magnitudes are a hypothesis to be fitted online later.
    """
    dv = 0.65 * a.conduciveness + 0.25 * a.norm + 0.15 * a.control
    da = 0.50 * a.urgency + 0.35 * a.novelty - 0.20 * a.control
    # relevance gates how much an event can move the state at all
    gate = 0.35 + 0.65 * abs(a.relevance)
    return max(-1.0, min(1.0, dv * gate)), max(0.0, min(1.0, da * gate))


@dataclass
class AffectState:
    emotion_v: float = 0.0
    emotion_a: float = 0.0
    mood_v: float = 0.0
    mood_a: float = 0.0
    setpoint_v: float = 0.0
    turns: int = 0
    cause: str = ""
    history: List[Tuple[int, float, float, float, float]] = field(default_factory=list)

    # ── the only writer ──────────────────────────────────────────────────────
    def update(self, appraisal: Appraisal, cause: str = "") -> Tuple[float, float]:
        dv, da = project(appraisal)
        # emotion: fast, object-directed, reset when the cause closes
        self.emotion_v = LAMBDA_EMOTION * self.emotion_v + (1 - LAMBDA_EMOTION) * dv
        self.emotion_a = LAMBDA_EMOTION * self.emotion_a + (1 - LAMBDA_EMOTION) * da
        # mood: slow integrator around the set point
        self.mood_v = (self.setpoint_v
                       + LAMBDA_MOOD_V * (self.mood_v - self.setpoint_v)
                       + (1 - LAMBDA_MOOD_V) * dv)
        self.mood_a = LAMBDA_MOOD_A * self.mood_a + (1 - LAMBDA_MOOD_A) * da
        # temperament: the attractor drifts very slowly toward the current mood
        self.setpoint_v = (LAMBDA_SETPOINT * self.setpoint_v
                           + (1 - LAMBDA_SETPOINT) * self.mood_v)
        if cause:
            self.cause = cause
        self.turns += 1
        self.history.append((self.turns, self.emotion_v, self.emotion_a,
                             self.mood_v, self.mood_a))
        return self.mood_v, self.mood_a

    def decay_one_turn(self) -> None:
        """A turn with no appraisal still lets the state relax toward the set point."""
        self.mood_v = self.setpoint_v + LAMBDA_MOOD_V * (self.mood_v - self.setpoint_v)
        self.mood_a *= LAMBDA_MOOD_A
        self.emotion_v *= LAMBDA_EMOTION
        self.emotion_a *= LAMBDA_EMOTION
        self.turns += 1

    # ── readers: every one of these is called by a wired module ───────────────
    def verbosity_bias(self) -> float:
        """Length multiplier. Arousal narrows attention (Easterbrook 1959), low mood
        withdraws effort: measured as a shortening of long answers, never extra words."""
        bias = 1.0 - 0.25 * self.mood_a - 0.15 * max(0.0, -self.mood_v)
        return max(0.55, min(1.15, bias))

    def ask_propensity(self) -> float:
        """Willingness to raise a question. Curiosity is suppressed by low mood and
        raised by arousal (the PACE loop: exploration follows appraisal)."""
        # Baseline must sit ABOVE the 0.5 gate in _ask_from_curiosity, otherwise a
        # neutral state would silently suppress every question and the reader would
        # look like it works while doing nothing.
        return max(0.05, min(1.0, 0.58 + 0.30 * self.mood_a + 0.20 * self.mood_v))

    def label(self) -> str:
        """A region label computed ON READ from the two axes -- never stored."""
        v, a = self.mood_v, self.mood_a
        if v < -0.25 and a < 0.35:
            return "low"
        if v < -0.25:
            return "wound up"
        if v > 0.25 and a < 0.35:
            return "settled"
        if v > 0.25:
            return "up"
        return "neutral"

    def state_phrase(self) -> str:
        """A phrase the self-report path can use. Composed from state, not authored."""
        lab = self.label()
        if lab == "neutral":
            return ""
        return lab
