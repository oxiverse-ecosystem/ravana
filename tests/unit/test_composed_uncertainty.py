"""Honest uncertainty must be COMPOSED from state, not drawn from a sentence pool.

The acknowledge_ignorance realization used to be a fixed tuple of four
whole-sentence variants selected by a hash.  It is now assembled from three
independently graded slots (discourse opener, epistemic stance, temporal tail),
each driven by a different state dimension.  This pins that contract:
  * a changed state changes the wording (not a random reshuffle of the state),
  * the same state is deterministic,
  * the clause only asserts the system's own (lack of) access — it never echoes
    a user's whole premise or asserts world content,
  * the follow-up question is a separate move gated by conversation openness.
"""
import pytest

from ravana.chat.speech_plan import (
    Affect, SurfaceComposer, SpeechPlanner, compose_ignorance,
)


def _compose(ref="zorblat", aff=None, rel=0.0, gap=1.0, seed="k"):
    return compose_ignorance(ref, aff or Affect(valence=0.5, arousal=0.3),
                             rel, gap, seed=seed)


def test_gap_strength_changes_epistemic_stance():
    """Real support (via gap strength) shifts the honesty wording, not a RNG."""
    strong = _compose(gap=1.0)
    weak = _compose(gap=0.1)
    assert strong != weak
    assert "solid grasp" in strong or "firm handle" in strong
    assert "not sure" in weak or "clear read" in weak


def test_affect_and_relationship_change_opener_and_tail():
    neutral = _compose(aff=Affect(0.5, 0.3), rel=0.0)
    charged = _compose(aff=Affect(0.2, 0.8), rel=0.7)
    assert neutral != charged
    # the charged state adds a discourse opener and a temporal tail
    assert charged.startswith("honestly,") or charged.startswith("to be straight")
    assert "right now" in charged or "at the moment" in charged


def test_deterministic_given_state():
    a = _compose()
    b = _compose()
    assert a == b


def test_multiword_premise_is_never_echoed():
    out = _compose(ref="when you turn on the lamp an explosion occurs")
    assert "lamp" not in out and "explosion" not in out
    assert "that" in out


def test_no_world_content_is_asserted():
    """Every realization is a statement about the system's own access only."""
    for gap in (0.0, 0.4, 0.75, 1.0):
        for seed in ("a", "b", "c"):
            out = _compose(gap=gap, seed=seed).lower()
            assert out  # non-empty
            # the only subject referred to is the named referent (or 'that')
            assert "zorblat" not in out or "grasp" in out or "know" in out \
                or "sure" in out or "read" in out or "handle" in out


def test_decline_question_is_a_separate_gated_move():
    composer = SurfaceComposer()
    open_plan = SpeechPlanner().plan(
        "decline", referent="zorblat", affect=Affect(), open_conversation=True)
    closed_plan = SpeechPlanner().plan(
        "decline", referent="zorblat", affect=Affect(), open_conversation=False)
    assert "ask_information" in open_plan.kinds()
    assert "ask_information" not in closed_plan.kinds()
    assert "?" in composer.realize(open_plan, seed="k")
    assert "?" not in composer.realize(closed_plan, seed="k")


def test_variants_recombine_not_a_fixed_pool():
    """Across seeds the opener/stance/tail slot combinations exceed the old
    four-sentence pool, and every result stays an honest 'i don't know' form."""
    seen = set()
    for s in "abcdefgh":
        text = SurfaceComposer().realize(
            SpeechPlanner().plan("decline", referent="zorblat",
                                 affect=Affect(0.2, 0.8), open_conversation=True),
            seed=s)
        seen.add(text.split(".")[0])
    assert len(seen) > 4
    for clause in seen:
        low = clause.lower()
        assert any(k in low for k in ("don't", "not sure", "haven't", "no clear")), clause
