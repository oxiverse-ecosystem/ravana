"""A topical reply is not an answer.

Measured: "where do bees live?" and "what do bees eat?" were both answered with
the identity sentence ("bees is the only extant members of the tribe Apini"), and
"what is basalt used for?" with basalt's definition. The reply named the subject
and asserted something else -- the user asked a relation and got an encyclopedia
line.

The checker must itself avoid the containment fallacy it exists to remove. Two
rules, each from a measured false positive:

  * the relation cue must sit AFTER the subject in the SAME sentence, because a
    long Britannica answer mentions "used" somewhere and a containment test called
    the definition an answer;
  * the cue must be specific. "in " was in the used_for list and matched "rich in
    magnesium", so a definition passed as a use-answer.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana-v2", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana_ml", "src"))


def _engine(suffix):
    from ravana.chat.engine import CognitiveChatEngine
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True, user_suffix=suffix)
    eng.process_turn("hello")
    return eng


def test_definition_does_not_answer_a_use_question():
    eng = _engine("_a1")
    assert not eng._answers_asked_relation(
        "what is basalt used for?",
        "Basalt is a fine-grained extrusive igneous rock rich in magnesium and iron.",
        "basalt")


def test_a_real_use_sentence_does_answer():
    eng = _engine("_a2")
    assert eng._answers_asked_relation(
        "what is basalt used for?",
        "Basalt is a fine-grained rock. It is used for road construction.",
        "basalt")


def test_definition_does_not_answer_a_location_question():
    eng = _engine("_a3")
    assert not eng._answers_asked_relation(
        "where do bees live?",
        "bees is the only extant members of the tribe Apini", "bees")


def test_a_real_location_sentence_does_answer():
    eng = _engine("_a4")
    assert eng._answers_asked_relation(
        "where do penguins live?",
        "Penguins are flightless sea birds which live almost exclusively in "
        "the Southern Hemisphere.", "penguins")


def test_a_definition_question_is_not_gated():
    eng = _engine("_a5")
    assert eng._answers_asked_relation(
        "what is a cat?", "A cat is a small domesticated carnivorous mammal.", "cat")


def test_unknown_relation_answer_admits_and_keeps_what_it_knows():
    """"i don't know X about Y — what i do know: <identity>" is the contract."""
    eng = _engine("_a6")
    reply = eng.process_turn("what is water made of?")
    low = reply.lower()
    assert "don't know" in low, reply
    assert "what i do know" in low, reply
    assert "h2o" in low or "liquid" in low, reply
