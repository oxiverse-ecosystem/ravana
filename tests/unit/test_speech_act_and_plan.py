"""Tests for the dual-stream parser's speech-act classification and referent
extraction, and for the speech planner's move composition.

These pin the CONTRACT, not the wording: a greeting is classified as a greeting,
a knowledge question that opens with a greeting still grounds on its real
referent, and a social/self-referential utterance with no referent must not
invent one ("true", "something", "next" were the measured failures).
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))

import pytest

from ravana.language.comprehension import DualStreamComprehender, is_referent
from ravana.chat.speech_plan import (Affect, Appraisal, SpeechPlanner,
                                     SurfaceComposer, compose_social)


def _parse(text):
    return DualStreamComprehender().parse(text)


@pytest.mark.parametrize("text,act", [
    ("hi", "greeting"),
    ("good morning", "greeting"),
    ("hey ravana", "greeting"),
    ("thanks so much", "gratitude"),
    ("thank you!", "gratitude"),
    ("bye", "farewell"),
    ("goodbye, see you", "farewell"),
])
def test_pure_social_acts(text, act):
    p = _parse(text)
    assert p.speech_act == act
    assert p.focus == "", f"social act invented referent {p.focus!r}"


@pytest.mark.parametrize("text,act,focus", [
    ("what is a dog?", "wh", "dog"),
    ("why is the sky blue?", "wh", "sky"),
    ("how does rain form?", "wh", "rain"),
    ("what is the capital of France?", "wh", "france"),
    ("are you familiar with the Krebs cycle?", "epistemic", "krebs cycle"),
    ("have you ever heard of bioluminescence?", "epistemic", "bioluminescence"),
    ("is it true that octopuses have three hearts?", "verify", "octopuses"),
    ("explain gravity to me", "imperative", "gravity"),
    ("tell me a joke", "imperative", "joke"),
    ("i think learning should be fun", "opinion", "learning"),
])
def test_referent_extraction(text, act, focus):
    p = _parse(text)
    assert p.speech_act == act
    assert p.focus == focus


@pytest.mark.parametrize("text", [
    "how are you doing?",
    "are you conscious?",
    "what do you want to learn next?",
    "can you help me with something?",
    "have you ever been wrong about something?",
    "what makes you curious?",
])
def test_self_directed_questions_have_no_invented_referent(text):
    p = _parse(text)
    assert p.speech_act in ("self_query", "request")
    assert p.focus == "", f"{text!r} invented referent {p.focus!r}"


def test_mixed_utterance_strips_social_preface():
    p = _parse("good morning, what is a black hole?")
    assert p.speech_act == "wh"
    assert p.focus == "black hole"


def test_referent_rejects_indefinites():
    from ravana.language.comprehension import is_referent
    assert not is_referent("something")
    assert not is_referent("anything")
    assert not is_referent("it")
    assert is_referent("krebs cycle")
    assert is_referent("black hole")


# --------------------------------------------------------------------------
# Speech planner: plan shape and determinism
# --------------------------------------------------------------------------

def test_plan_shape_per_speech_act():
    planner = SpeechPlanner()
    assert planner.plan("greeting").kinds()[0] == "greet"
    assert "state" in planner.plan("wellbeing").kinds()
    assert "ack" in planner.plan("gratitude").kinds()
    assert "farewell" in planner.plan("farewell").kinds()


def test_composition_is_deterministic_and_state_dependent():
    low = compose_social("wellbeing", affect=Affect(valence=0.2, arousal=0.3), seed="7")
    high = compose_social("wellbeing", affect=Affect(valence=0.8, arousal=0.6), seed="7")
    assert low == compose_social("wellbeing", affect=Affect(valence=0.2, arousal=0.3), seed="7")
    assert low.split(".")[0] != high.split(".")[0]


def test_greeting_with_information_gap_invites_the_gap():
    text = compose_social("greeting", affect=Affect(), information_gap="gravity", seed="1")
    assert "gravity" in text


def test_appraisal_selects_moves_and_vad_only_marks_them():
    """F10: clamping VAD must leave the MOVE INVENTORY unchanged.

    Appraisal decides what the reply does; the affective state only sets how
    strongly it is marked.  If clamping VAD changed the inventory, the moves
    would be mood-shaped formulas rather than appraisals.
    """
    planner = SpeechPlanner()
    appraisal = Appraisal(implication=-0.7, relevance=0.8, coping=0.3)
    hot = planner.plan("affect", affect=Affect(0.95, 0.9, 0.9), appraisal=appraisal)
    cold = planner.plan("affect", affect=Affect(0.05, 0.1, 0.1), appraisal=appraisal)
    assert hot.kinds() == cold.kinds() == ["acknowledge_event", "validate"]
    composer = SurfaceComposer()
    # VAD is not allowed to change the WORDS: content comes from the appraisal.
    # (If it did, the reply would be a mood-shaped formula and the appraisal
    # would be decorative.)
    assert composer.realize(hot, seed="x") == composer.realize(cold, seed="x")


def test_appraisal_minimal_pair_changes_intensity_not_inventory():
    planner = SpeechPlanner()
    mild = planner.plan("affect", affect=Affect(0.4, 0.4), appraisal=Appraisal(implication=-0.25))
    strong = planner.plan("affect", affect=Affect(0.4, 0.4), appraisal=Appraisal(implication=-0.85))
    assert mild.kinds() == strong.kinds()
    composer = SurfaceComposer()
    assert composer.realize(mild, seed="x") != composer.realize(strong, seed="x")


def test_info_need_requires_a_named_gap():
    """Invariant: no question move without a named empty slot."""
    planner = SpeechPlanner()
    no_gap = planner.plan("affect", affect=Affect(0.2, 0.4),
                          appraisal=Appraisal(implication=-0.6), information_gap="")
    assert "ask_detail" not in no_gap.kinds()
    with_gap = planner.plan("affect", affect=Affect(0.2, 0.4),
                            appraisal=Appraisal(implication=-0.6),
                            information_gap="the deadline")
    assert "ask_detail" in with_gap.kinds()


def test_receipt_never_duplicates_the_stance_clause():
    composer = SurfaceComposer()
    plan = SpeechPlanner().plan("affect", affect=Affect(0.2, 0.4),
                                appraisal=Appraisal(implication=-0.9))
    text = composer.realize(plan, seed="x")
    clauses = [c.strip().lower() for c in text.split(".") if c.strip()]
    assert len(clauses) == len(set(clauses)), text
    assert "sounds hard" not in clauses[0]


def test_affect_response_uses_appraisal_not_a_canned_line():
    planner = SpeechPlanner()
    sad = planner.plan("affect", affect=Affect(valence=0.15, arousal=0.4))
    happy = planner.plan("affect", affect=Affect(valence=0.85, arousal=0.4))
    composer = SurfaceComposer()
    sad_text = composer.realize(sad, seed="x")
    happy_text = composer.realize(happy, seed="x")
    assert sad_text != happy_text
    assert "hard" in sad_text or "hear" in sad_text
