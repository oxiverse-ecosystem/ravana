"""A missing measurement must never become a cheerful verdict.

Measured: after a loss turn, "i am so tired of everything" was answered
    oh nice. that's really good to hear.
Two independent paths produced it:

  * the social affect branch scored a word as positive via the evaluative-polarity
    map even though the disclosure detector had ABSTAINED — an abstention is not
    evidence of mild positive affect, so that branch now returns None and the turn
    falls through to the normal pipeline;
  * the disclosure detector's adaptive z-score compared a contentless utterance
    against a baseline that the loss turn had dragged negative, so "no affect word"
    read as positive. It now requires at least one scored affect term.

Both are the same mistake in different clothes: treating the absence of a signal as a
signal.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana-v2", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana_ml", "src"))

_CELEBRATORY = ("good to hear", "that's nice", "oh nice", "great to hear")


def _engine(suffix):
    from ravana.chat.engine import CognitiveChatEngine
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix=suffix)
    eng.process_turn("hello")
    eng.process_turn("my dog died yesterday")
    return eng


def test_distress_without_a_lexicon_word_is_not_celebrated():
    eng = _engine("_af1")
    reply = eng.process_turn("i am so tired of everything").lower()
    assert not any(c in reply for c in _CELEBRATORY), reply


def test_a_real_disclosure_still_gets_empathy():
    """Even directly after another negative turn.

    "i feel awful" is deliberately NOT used here: 'awful' is outside the affect
    lexicon, and the honest reply for an unknown affect word is that it does not have
    a grasp on it (which is what it says). Empathy is pinned on words it knows.
    """
    eng = _engine("_af2")
    reply = eng.process_turn("i feel sad today").lower()
    assert ("sorry" in reply or "hear you" in reply or "hard" in reply
            or "a lot" in reply or "raw" in reply), reply


def test_no_affect_word_means_no_disclosure():
    eng = _engine("_af3")
    assert eng._detect_emotional_disclosure(text="the table is in the room") is None
