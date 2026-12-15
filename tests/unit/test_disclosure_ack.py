"""The ack must name what happened, and must not treat the world as a feeling.

Measured, in order:

  * "i've had a long day, my exam got moved up a week" -> "got it — week": the topic
    was the LAST content word of the sentence.
  * two richer attempts failed and are recorded in the code: extract_sentence gave
    "i've had" for the first clause and leaked a RELATION name for "my sister is
    visiting" ("your sister is_a"), and the parser read "my" as the agent. Casual
    first-person speech is where both tools are weakest.
  * "the weather changed suddenly" -> "got it — weather. how are you holding up with
    it?" — a remark about the world answered as if it were a personal disclosure.

The reliable cue is shallow and structural: the possessive noun phrase ("my exam" ->
"your exam"), and whether the utterance is first-person at all.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana-v2", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana_ml", "src"))

_PERSONAL = "i've had a long day, my exam got moved up a week"


def _engine(suffix):
    from ravana.chat.engine import CognitiveChatEngine
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix=suffix)
    eng.process_turn("hello")
    return eng


def test_the_ack_names_the_possessive_thing():
    eng = _engine("_em1")
    reply = eng.process_turn(_PERSONAL).lower()
    assert "your exam" in reply, reply


def test_the_ack_never_leaks_a_relation_name():
    eng = _engine("_em2")
    reply = eng.process_turn("my sister is visiting next month").lower()
    assert "is_a" not in reply and "has_property" not in reply, reply
    assert "your sister" in reply, reply


def test_a_world_statement_is_not_treated_as_a_feeling():
    eng = _engine("_em3")
    reply = eng.process_turn("the weather changed suddenly").lower()
    assert "how are you holding up" not in reply, reply
