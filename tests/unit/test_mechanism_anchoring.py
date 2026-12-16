"""A mechanism answer must be about the EVENT that was asked.

Measured: "why do rivers flood?" was answered "rainfall leads to runoff, and runoff
leads to river" — adequacy 1.00 and the wrong question. The chain walked back from
the NOUN "river", so it explained what makes rivers, while the predicate "flood" was
dropped. (Same family as the attribution work: a reply can be true and still not
answer.)

Also pinned here:
  * the substance question keeps its chain ("why do we sleep?" → "leads to");
  * the honest admission is grammatical — "i don't know why it happens about plants"
    was a relation clause with the subject stapled to the end;
  * a definition may not be stored under a CLAUSE: "plants grow" was a key, and an
    answer recited "Plants grow is A plant life cycle is …".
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


def test_a_why_question_is_not_answered_about_the_noun():
    eng = _engine("_ma1")
    reply = eng.process_turn("why do rivers flood?").lower()
    assert "leads to river" not in reply, (
        "the chain explained what makes rivers, not what makes them flood: " + reply)


def test_a_cause_question_is_not_answered_with_an_effect():
    """POLICY CHANGE (Phase 20/22), deliberately pinned here.

    This test used to require "leads to" for "why do we sleep?" -- i.e. it pinned
    the defect: the chain walked OUTGOING edges, so a cause question was answered
    with sleep's consequences ("sleep leads to memory consolidation"). The invariant
    is now the opposite: a cause answer must be a CAUSE (or an honest decline), and
    if a chain is emitted its last hop must land on the event being asked about.
    """
    eng = _engine("_ma2")
    reply = eng.process_turn("why do we sleep?").lower()
    assert "sleep leads to" not in reply, reply
    assert ("know why" in reply) or ("because" in reply) or ("causes" in reply), reply


def test_the_admission_puts_the_subject_inside_the_frame():
    eng = _engine("_ma3")
    reply = eng.process_turn("what is water made of?").lower()
    assert "about water" not in reply, reply
    assert "what water is made of" in reply, reply


def test_a_clause_cannot_become_a_definition_key():
    eng = _engine("_ma4")
    ds = eng._definition_store
    before = len(ds.alternatives("plants grow") or [])
    eng._record_definition("plants grow", "A plant life cycle is a journey.", "web")
    after = ds.alternatives("plants grow") or []
    assert len(after) == before, (
        "a verb-final phrase was accepted as a definition concept: " + str(after))
