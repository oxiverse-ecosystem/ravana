"""A correction the user makes must reach EVERY store that holds the wrong value.

Measured chain (all four defects were live):

  1. "no, a zorblat is not blue, it is a green bird" was mined as the PERSONAL
     fact "your zorblat is a." -- a world claim stored in the user's table, with
     a value mangled to the article.
  2. `parse_contrast` returned the direction backwards for the reflexive shape
     ("X is not A, it is B"), so the rejected value was the subject phrase.
  3. `_observe_retirement` refused the record because the record also contained
     the shared head noun ("bird") -- the anti-disjunction test used
     intersection instead of full containment.
  4. Retracting the props row alone did not change the answer: `_definitions`
     and graph edges still carried the old value.

This pins the pieces that can be tested without a full engine.
"""
import os
import sys
import tempfile
from types import SimpleNamespace

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))

from ravana.chat.retirement import Retraction, parse_contrast
from ravana.language.comprehension import DualStreamComprehender
from ravana.language.learned_props import LearnedProps
from ravana.chat.user_model import _first_person_ref


def test_reflexive_revision_direction():
    asserted, rejected, marker = parse_contrast(
        "no, a zorblat is not blue, it is a green bird")
    assert rejected == "blue"
    assert asserted == "a green bird"
    assert marker == "not"


def test_negation_complement_still_reads_forward():
    asserted, rejected, _ = parse_contrast(
        "nikhil plays the surbahari, not the shehnai")
    assert rejected == "the shehnai"
    assert asserted == "the surbahari"


def test_world_correction_is_not_a_personal_fact():
    assert not _first_person_ref("no, a zorblat is not blue, it is a green bird")
    assert _first_person_ref("no, my dog is not max, it is rocky")


def test_retraction_reaches_props_and_definitions():
    from ravana.chat.engine import CognitiveChatEngine

    props = LearnedProps(root=tempfile.mkdtemp())
    props.add("zorblat", "a blue bird")
    assert props.targets_for("zorblat", "is_a") == ["blue bird"]

    stub = SimpleNamespace(
        _learned_props=props,
        _definitions={"zorblat": "a blue bird that is small"},
        graph=None,
        _concept_keywords={},
        _episodic_transcript=[],
        comprehender=DualStreamComprehender(),
        _trace_enabled=False,
        user_model=SimpleNamespace(
            personal_facts=SimpleNamespace(facts={})),
    )
    retr = Retraction(retired_value="blue", replaced_by="a green bird",
                      marker="not", slot=None, turn_index=1,
                      evidence="no, a zorblat is not blue, it is a green bird")
    CognitiveChatEngine._propagate_retirement(stub, retr, {}, [])

    assert "blue bird" not in props.targets_for("zorblat", "is_a")
    assert "green bird" in props.targets_for("zorblat", "is_a")
    assert "blue" not in stub._definitions["zorblat"].lower()
