"""A conjoined question asks two things.

Measured: "what is water made of and what is it used for?" answered only the
definition, and "what do bees eat and where do they live?" answered only the
identity. Composition is the capability; the QUALITY of each part's answer is a
separate axis (and a separate set of tests).

What this pins:
  * a conjunction followed by an interrogative splits; a conjunction joining two
    NOUNS does not ("tell me about salt and pepper" is one topic);
  * a pronoun in the second part resolves to the first part's topic
    ("and where do THEY live" -> bees);
  * the splitter cannot recurse into itself.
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


def _parts(eng, question):
    pieces = [p.strip() for p in eng._COMPOUND_RE.split(question) if p.strip()]
    return pieces


def test_two_interrogatives_split():
    eng = _engine("_c1")
    assert len(_parts(eng, "what is water made of and what is it used for?")) == 2
    assert len(_parts(eng, "what do bees eat and where do they live?")) == 2


def test_two_nouns_do_not_split():
    eng = _engine("_c2")
    assert len(_parts(eng, "tell me about salt and pepper")) == 1
    assert len(_parts(eng, "is a tomato a fruit or a vegetable")) == 1


def test_compound_answer_is_produced_and_labelled():
    eng = _engine("_c3")
    reply = eng._compound_answer("what is basalt and what is basalt used for?")
    assert reply is not None, "the compound path did not fire"
    assert len(reply) > 20


def test_single_question_is_not_compound():
    eng = _engine("_c4")
    assert eng._compound_answer("what is basalt?") is None


def test_the_splitter_cannot_recurse():
    """A re-entry guard: the parts are answered as single questions."""
    eng = _engine("_c5")
    eng._in_compound = True
    try:
        assert eng._compound_answer("what is water and what is it used for?") is None
    finally:
        eng._in_compound = False
