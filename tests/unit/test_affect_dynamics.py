"""Affect must be a state with dynamics that something reads (Phase 42).

Baseline before this phase: no affect state existed at all (`None`), "i'm really low"
was answered as a topic association on the word "low", and the following answer was
untouched by it.

Refutation conditions, stated before the code: if ablating arousal changes no observable
output, arousal was never wired; and if the state does not carry a bias for about one
half-life after a strongly negative appraisal, the integrator is not integrating.
"""
import math
import os
import sys

_PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_PROJ, "ravana", "src"))
sys.path.insert(0, os.path.join(_PROJ, "ravana_ml", "src"))

from ravana.chat.affect import (  # noqa: E402
    AffectState, Appraisal, LAMBDA_MOOD_V, half_life, project,
)


def test_appraisal_sign_structure():
    """Conduciveness drives valence up, urgency drives arousal up, control damps it."""
    up, _ = project(Appraisal(conduciveness=1.0, relevance=1.0, control=1.0))
    down, _ = project(Appraisal(conduciveness=-1.0, relevance=1.0))
    assert up > 0.3 and down < -0.3
    _, a_urgent = project(Appraisal(urgency=1.0, relevance=1.0))
    _, a_controlled = project(Appraisal(urgency=1.0, relevance=1.0, control=1.0))
    assert a_urgent > a_controlled, "control must damp arousal"


def test_a_negative_appraisal_moves_the_state_and_decays_toward_setpoint():
    st = AffectState()
    st.update(Appraisal(conduciveness=-1.0, relevance=1.0), cause="correction")
    dipped = st.mood_v
    # Two channels by construction: the EMOTION takes most of the hit immediately,
    # the MOOD only 15% of it per turn (lambda 0.85). A single-turn mood swing of
    # 0.1 would mean mood is not an integrator at all.
    assert st.emotion_v < -0.35, st.emotion_v
    assert dipped < -0.05, dipped
    # crossing 3 half-lives must return most of the way, not sit there frozen
    for _ in range(int(math.ceil(3 * half_life(LAMBDA_MOOD_V)))):
        st.decay_one_turn()
    assert st.mood_v > dipped, "state did not relax toward the set point"
    assert abs(st.mood_v) < abs(dipped) * 0.6, st.mood_v


def test_the_integrator_is_not_a_constant():
    """lambda must be strictly inside (0,1): 0 = overwrite, >=1 = frozen."""
    assert 0.0 < LAMBDA_MOOD_V < 0.99
    assert 3.0 < half_life(LAMBDA_MOOD_V) < 6.0, "half-life out of the intended range"


def test_arousal_is_read_by_something():
    """The falsifier: an ablated arousal axis must change an observable."""
    calm, tense = AffectState(), AffectState()
    calm.mood_a, calm.mood_v = 0.0, 0.0
    tense.mood_a, tense.mood_v = 1.0, 0.0
    assert tense.verbosity_bias() < calm.verbosity_bias(), "verbosity ignores arousal"
    assert tense.ask_propensity() > calm.ask_propensity(), "initiative ignores arousal"


def test_low_mood_suppresses_initiative_and_lengthens_nothing():
    low = AffectState()
    low.mood_v, low.mood_a = -0.8, 0.0
    assert low.ask_propensity() < 0.5, "a low state must actually suppress questions"
    assert low.label() in ("low", "wound up")


def test_emotion_decays_faster_than_mood():
    st = AffectState()
    st.update(Appraisal(conduciveness=1.0, relevance=1.0))
    e0, m0 = st.emotion_v, st.mood_v
    for _ in range(3):
        st.decay_one_turn()
    assert abs(st.emotion_v) < abs(e0) * 0.1
    assert abs(st.mood_v) > abs(m0) * 0.4, "mood must outlast the emotion episode"
