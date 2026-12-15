"""An abstract question gets an honest answer, not an authored essay.

Measured: "what is love?" returned a fixed paragraph ("it's something each of us kind
of arrives at") — prose the system could never revise by learning, which is exactly
what the doctrine forbids. What it CAN say honestly is where the concept sits in what
it has learned, or that it has nothing settled.

Concrete concepts with stored knowledge must still answer normally (music), so this
also pins that the change did not silence the definition path.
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


def test_an_unsettled_abstract_question_is_answered_honestly():
    eng = _engine("_ab1")
    reply = eng.process_turn("what is love?").lower()
    assert "each of us kind of arrives at" not in reply, reply
    assert ("settled" in reply or "nothing" in reply or "coming up around" in reply
            or "how would you describe" in reply), reply


def test_a_concrete_concept_still_gets_its_answer():
    eng = _engine("_ab2")
    reply = eng.process_turn("what is music?").lower()
    assert "music is" in reply, reply
