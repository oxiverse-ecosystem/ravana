"""A correction is the best evidence the system ever gets — it must be learned.

Measured, in sequence:
  * "that's wrong, bees eat honey not nectar" was swallowed by the personal-ack path
    ("got it — bees. what made you think of that?") — the correction circuit never ran;
  * once that was fixed, the ack was honest but NOTHING was stored, so asking again
    repeated "i don't know what bees eat";
  * and the earlier stored target was the whole clause ("honey not nectar you are
    wrong"), which an answer then asserted back verbatim.

Now: the marker is stripped, the claim after it is extracted, and it is written with
source="correction" (which outranks chat and web by design).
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
    return eng


def test_a_correction_is_acknowledged_not_absorbed_by_the_ack_path():
    eng = _engine("_co1")
    eng.process_turn("what do bees eat?")
    reply = eng.process_turn("that is wrong, bees eat honey not nectar").lower()
    assert "more careful" in reply or "correction" in reply or "thanks" in reply, reply


def test_the_corrected_claim_is_stored_and_used():
    eng = _engine("_co2")
    eng.process_turn("what do bees eat?")
    eng.process_turn("that is wrong, bees eat honey not nectar")
    assert "honey" in (eng._learned_props.targets_for("bees", "eat") or []), \
        eng._learned_props.targets_for("bees", "eat")
    reply = eng.process_turn("what do bees eat?").lower()
    assert "honey" in reply, reply


def test_a_clause_is_never_stored_as_a_target():
    from ravana.language.learned_props import extract_sentence
    rows = extract_sentence("bees eat honey not nectar, you are wrong")
    for _s, _r, _t in rows:
        assert " you " not in f" {_t} ", rows
        assert "are wrong" not in _t, rows
