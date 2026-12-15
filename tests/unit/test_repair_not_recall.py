"""A repair is not a recollection, and a "gist" may not be a quotation.

Measured: "sorry, i mean they make honey from nectar" was answered
    you mentioned: "that's wrong, bees eat honey not nectar"
— the PREVIOUS turn, quoted back verbatim. The user was restating themselves; the
system treated the repair as a request to recall, picked an episode by content-word
overlap, and parroted it.

Three changes:
  * the recall path abstains on repair frames ("sorry, i mean", "i meant", "let me
    rephrase"), so the turn reaches the normal pipeline;
  * `_reconstruct_gist` returns EMPTY when it has no structured facts — a gist with
    nothing but the raw transcript is not a gist;
  * every caller treats empty as "nothing here" and falls through, instead of
    returning a blank reply (measured: that turned a repair turn into "").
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
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix=suffix)
    eng.process_turn("hello")
    eng.process_turn("what do bees eat?")
    eng.process_turn("that is wrong, bees eat honey not nectar")
    return eng


def test_a_repair_is_never_answered_by_quoting_the_previous_turn():
    eng = _engine("_rp1")
    reply = eng.process_turn("sorry, i mean they make honey from nectar")
    low = reply.lower()
    assert 'you mentioned: "that' not in low, reply
    assert reply.strip(), "empty reply is worse than an echo"


def test_a_gist_without_facts_is_not_a_quotation():
    eng = _engine("_rp2")
    assert eng._reconstruct_gist({"text": "some raw turn"}) == ""


def test_the_correction_survives_the_repair_turn():
    eng = _engine("_rp3")
    eng.process_turn("sorry, i mean they make honey from nectar")
    assert "honey" in (eng._learned_props.targets_for("bees", "eat") or [])
    assert "honey" in eng.process_turn("what do bees eat?").lower()
