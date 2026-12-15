"""Social acts: the opening token is the act, but a question outranks it.

Measured defects, all in one probe run:

  * "thanks for talking with me" -> "got it — talking. tell me more about it?"
    The comprehender labelled the utterance topical (the trailing "for talking with
    me" carries content) and the social gate only knew its verdict.
  * "thanks, but what is a river?" -> "you're welcome. what would you like to talk
    about?" -- a real question, swallowed by the gratitude label. Then a first fix
    set intent=None, which fell straight into the regex fallback that matched
    "thanks" again, undoing the guard.
  * "goodbye" -> "bye. see you around. sources disagree — one says natural stream,
    another says natural stream of fresh water." A social act is a COMPLETE turn;
    nothing may be appended to it.
  * the self-report said "i'm currently trying to learn that's" -- a contraction had
    become a curiosity gap.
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


def test_thanks_with_trailing_content_is_gratitude():
    eng = _engine("_so1")
    reply = eng.process_turn("thanks for talking with me").lower()
    assert "welcome" in reply or "anytime" in reply or "no problem" in reply, reply
    assert "tell me more about it" not in reply, reply


def test_a_question_outranks_the_social_label():
    eng = _engine("_so2")
    reply = eng.process_turn("thanks, but what is a river?").lower()
    assert "river is" in reply, reply
    assert "welcome" not in reply[:40], reply


def test_a_farewell_is_a_complete_turn():
    eng = _engine("_so3")
    reply = eng.process_turn("goodbye").lower()
    assert "bye" in reply, reply
    assert "sources disagree" not in reply, reply
    assert "disagree" not in reply, reply


def test_contractions_are_not_curiosity_topics():
    from ravana.chat.curiosity import InformationGapTracker
    terms = InformationGapTracker.candidate_terms("that's what i thought, it's fine")
    assert not any("'" in t for t in terms), terms
    assert "thats" not in terms and "what" not in terms, terms
