"""The self-model ontology: the four falsifiers pre-registered in
docs/research/SELF_MODEL_ONTOLOGY.md.

The point of the ontology is that an experience question is answered from DATA
about what this build contains, with presence PROBED on the live engine. These
tests exist to make that claim checkable rather than asserted:

  F1 a new faculty row changes the answer with no code change
  F2 an absent requirement is declined, and the mechanism actually present is named
  F3 a present requirement switches to the presence frame (no absence claim)
  F4 removing a mechanism changes the answer (proves probing)
"""
import os
import sys
import tempfile

import pytest

_PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_PROJ, "ravana", "src"))
sys.path.insert(0, os.path.join(_PROJ, "ravana_ml", "src"))

from ravana.chat.engine import CognitiveChatEngine  # noqa: E402


@pytest.fixture()
def eng():
    d = tempfile.mkdtemp(prefix="ravana_ontology_")
    return CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                               data_dir=d, user_suffix="_onto")


def test_f1_a_data_row_answers_a_new_faculty(eng):
    """`boredom` is a row in FACULTIES and nowhere in the engine's code paths."""
    r = eng.process_turn("do you get bored?").lower()
    assert "bored" in r and "whether" in r, r


def test_f2_absent_requirement_is_declined_and_the_real_mechanism_named(eng):
    r = eng.process_turn("do you dream?").lower()
    assert "don't sleep" in r, r            # the presupposition is declined
    assert "replay" in r, r                 # the mechanism it DOES have is named


def test_f3_a_present_requirement_uses_the_presence_frame(eng):
    # Wire the mechanism the `hope` row asks for; the answer must stop claiming
    # the absence and report what runs instead.
    eng._goal_stack = []
    r = eng.process_turn("do you have hopes?").lower()
    assert "plan" in r, r
    assert "don't hope" not in r, r


def test_f4_removing_a_mechanism_changes_the_answer(eng):
    """If presence were asserted rather than probed, this would not move."""
    before = eng.process_turn("do you dream?").lower()
    assert "replay" in before, before
    eng.hippocampal_replay = None
    after = eng.process_turn("do you dream?").lower()
    assert "replay" not in after, after
    assert "don't sleep" in after, after


def test_a_world_question_is_not_a_self_probe(eng):
    r = eng.process_turn("what is hope?").lower()
    assert "whether that counts as" not in r, r
