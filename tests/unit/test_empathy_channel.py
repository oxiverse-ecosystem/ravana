"""Empathy is a channel, not a mood (Phase 45).

Measured baseline: "i'm really low today, nothing is working" -> "Low sounds raw." --
a topic association on the word "low" -- while "i am sad" and "i feel awful" reached
the empathy composer. The difference was ONLY which gate matched first: the
self-disclosure gate claimed the phrase as a personal fact.

Refutation conditions, stated before the fix:
  (a) a distress turn must produce a receipt that names the user's own word (or
      acknowledges the event), and must NOT contain a definition or a world fact;
  (b) the same words with the AGENT's mood already low must produce the same kind of
      receipt -- empathy must not be a function of the agent's own affect, or it is
      projection;
  (c) a first-person attribute disclosure ("i am a teacher") must stay a disclosure.
"""
import os
import sys
import tempfile

import pytest

_PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_PROJ, "ravana", "src"))
sys.path.insert(0, os.path.join(_PROJ, "ravana_ml", "src"))


@pytest.fixture(scope="module")
def eng():
    from ravana.chat.engine import CognitiveChatEngine
    d = tempfile.mkdtemp(prefix="ravana_emp_")
    return CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                               data_dir=d, user_suffix="_emp")


DISTRESS = [
    "i'm really low today, nothing is working",
    "i am tired",
    "i feel awful",
]


def test_a_graded_state_report_reaches_the_empathy_channel(eng):
    for turn in DISTRESS:
        eng._last_strategy = None
        out = eng.process_turn(turn).lower()
        assert eng._last_strategy == "emotional_empathy", (turn, eng._last_strategy, out)
        # a receipt, not a topic association or a definition
        assert ("hear you" in out or "feeling" in out or "sounds" in out), (turn, out)
        assert "is a" not in out.split("?")[0] or "feeling" in out, (turn, out)


def test_the_users_own_word_is_named_not_an_invented_one(eng):
    out = eng.process_turn("i am tired").lower()
    assert "tired" in out, out


def test_empathy_is_not_a_function_of_the_agents_own_mood(eng):
    """A low agent must still recognise a low user."""
    # create the state through the engine's own accessor: under xdist the module
    # fixture may be built fresh for this test, so _affect_state can be None.
    st = eng._affect()
    st.mood_v, st.emotion_v = -0.8, -0.8
    eng._last_strategy = None
    out = eng.process_turn("i feel awful").lower()
    assert eng._last_strategy == "emotional_empathy", out
    assert "hear you" in out or "feeling" in out, out


def test_a_neutral_statement_is_not_treated_as_distress(eng):
    eng._last_strategy = None
    out = eng.process_turn("the weather changed suddenly").lower()
    assert eng._last_strategy != "emotional_empathy", out
    assert "hear you" not in out, out


def test_a_first_person_attribute_stays_a_disclosure(eng):
    eng._last_strategy = None
    out = eng.process_turn("i am a teacher")
    assert eng._last_strategy == "self_disclosure", (eng._last_strategy, out)
    # and it is actually stored
    facts = eng.user_model.personal_facts.facts
    assert any("teacher" in str(getattr(f, "value", "")) for f in facts.values()), facts
