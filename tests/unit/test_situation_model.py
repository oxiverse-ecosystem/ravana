"""The situation model must separate novelty from discontinuity (Phase 41).

The refutation condition is stated up front in the design: if a topic-preserving but
lexically novel turn is segmented as an event change as readily as a genuine topic
change, then the detector is measuring lexical novelty and the mechanism is refuted.
These tests make that comparison directly.
"""
import os
import sys

_PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_PROJ, "ravana", "src"))

from ravana.chat.situation_model import SituationModel  # noqa: E402


def _warm(sm, n=8):
    """Teach the model one simple alternation so it has real predictions."""
    for i in range(n):
        if i % 2 == 0:
            sm.observe("causes", "flood", "silt")
        else:
            sm.observe("has_property", "flood", "wet")


def test_a_novel_entity_in_the_predicted_relation_is_not_an_event_boundary():
    sm = SituationModel()
    _warm(sm)
    # lexically NEW (different subject and target) but the relation is exactly what
    # the forward model predicts -> surprise must be low
    r = sm.observe("causes", "harvest", "late")
    assert r.pe < 0.5, r
    assert not r.boundary, f"novelty was mistaken for discontinuity: {r}"


def test_a_genuine_topic_change_is_an_event_boundary():
    sm = SituationModel()
    _warm(sm)
    # same "fresh subject" shape, but a relation the model does not predict here
    r = sm.observe("is_a", "quokka", "marsupial")
    assert r.boundary, f"a real shift was not segmented: {r}"


def test_the_dissociation_is_the_falsifier():
    """A and B differ only in predictedness, not in lexical novelty."""
    a = SituationModel(); _warm(a)
    ra = a.observe("causes", "harvest", "late")            # novel, predicted
    b = SituationModel(); _warm(b)
    rb = b.observe("is_a", "quokka", "marsupial")          # novel, unpredicted
    assert ra.boundary is False and rb.boundary is True, (ra, rb)
    assert rb.pe > ra.pe, (ra, rb)


def test_slot_substitution_keeps_the_event_open():
    """Same centre, familiar relation, new filler = the event continues."""
    sm = SituationModel()
    sm.observe("causes", "flood", "silt")
    sm.observe("causes", "flood", "erosion")
    r = sm.observe("causes", "flood", "damage")
    assert not r.boundary
    assert len(sm.episodes) == 0


def test_a_boundary_archives_the_closed_episode():
    sm = SituationModel()
    _warm(sm)
    closed_before = len(sm.episodes)
    r = sm.observe("is_a", "quokka", "marsupial")
    assert r.episode_closed
    assert len(sm.episodes) == closed_before + 1
    ep = sm.episodes[-1]
    assert ep["props"], "the closed episode kept no propositions"
    assert ep["turns"][0] <= ep["turns"][1]


def test_transitions_continue_retain_shift():
    sm = SituationModel()
    assert sm.observe("causes", "flood", "silt").transition == "continue"
    assert sm.observe("causes", "flood", "erosion").transition == "continue"
    assert sm.observe("has_property", "flood", "wet").transition == "retain"


def test_a_return_to_an_earlier_topic_resumes_instead_of_shifting():
    """A lexical-distance classifier calls a return a shift; the frame rule does not."""
    sm = SituationModel()
    _warm(sm)
    sm.observe("causes", "flood", "silt")
    # leave the thread entirely
    r_shift = sm.observe("is_a", "quokka", "marsupial")
    assert r_shift.boundary
    # come back
    r_back = sm.observe("causes", "flood", "erosion")
    assert r_back.transition in ("resume", "continue"), r_back
    assert not r_back.boundary
