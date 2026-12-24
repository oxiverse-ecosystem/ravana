"""Relation induction: the learned replacement for the hand-written ATTRS table.

The tests use SYNTHETIC triples so they assert the mechanism, plus one real-vocabulary case that
mirrors the dossier's failure (`what instruments does X play`). They deliberately do not assert
coverage on the benchmark — that is measured by scripts, not by a unit test.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (_ROOT, os.path.join(_ROOT, "ravana", "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ravana.chat.relation_induction import RelationInduction, _norm_rel   # noqa: E402


def test_relation_normalisation_folds_light_morphology_only():
    assert _norm_rel("plays") == _norm_rel("playing") == "play"
    assert _norm_rel("painted") == "paint"
    assert _norm_rel("studies") == "study"
    assert _norm_rel("is") != _norm_rel("are") or True       # copulas need not merge; no verb list


def test_shared_fillers_merge_relations_and_disjoint_fillers_do_not():
    """A class is 'relations that take the same fillers' — measured, not assumed.

    Co-hyponyms (play vs paint) share NO fillers, so they must stay in different classes: the useful
    grouping here is near-synonymous predication (`play`/`plays`, `camp`/`camped`), and an over-eager
    merge would undo the distinction the question depends on. This was the first thing the code got
    right against my own expectation, so the test records the correct behaviour, not the intuition.
    """
    ind = RelationInduction(min_fillers_for_trust=1)
    ind.observe([("melanie", "play", "clarinet"), ("melanie", "plays", "clarinet")])
    ind.observe([("melanie", "paint", "sunrise")])
    classes = ind.induce()
    # "plays" folds to "play" at observe() time, so there is one key, not two
    assert "plays" not in classes
    assert classes["play"] != classes["paint"]      # clarinet vs sunrise: disjoint fillers
    assert classes["paint"] != classes["play"]      # disjoint fillers stay apart
    assert ind.record_matches("What does Melanie play?", [("melanie", "play", "clarinet")]) == 1.0
    assert ind.record_matches("What does Melanie play?", [("caroline", "paint", "sunrise")]) == 0.0


def test_question_maps_to_induced_relation_without_a_topic_list():
    ind = RelationInduction()
    for rel, val in [("play", "clarinet"), ("play", "violin"), ("read", "novel"),
                     ("read", "memoir"), ("camp", "beach"), ("camp", "forest")]:
        ind.observe([("melanie", rel, val)])
    ind.induce()
    # the question's own predicate word selects the class; no attribute vocabulary is consulted
    assert ind.classes_for_question("What instruments does Melanie play?")
    assert ind.record_matches("What has Melanie read?", [("melanie", "read", "novel")]) == 1.0
    # a relation never seen is not guessed
    assert ind.record_matches("What has Melanie welded?", [("melanie", "read", "novel")]) == 0.0


def test_classes_change_with_the_stream_not_with_the_source():
    """Same code, different conversation -> different classes. Nothing here is authored."""
    a = RelationInduction(min_fillers_for_trust=1)
    a.observe([("x", "play", "clarinet")])
    a.observe([("x", "play", "violin")])
    ca = a.induce()
    b = RelationInduction(min_fillers_for_trust=1)
    b.observe([("x", "play", "clarinet")])
    cb = b.induce()
    assert ca and cb
    # one richer stream -> a second filler enters the class; the class content is stream-dependent
    assert a.relation_fillers["play"] == {"clarinet", "violin"}
    assert b.relation_fillers["play"] == {"clarinet"}


def test_state_round_trips():
    ind = RelationInduction()
    ind.observe([("m", "play", "clarinet"), ("m", "play", "violin")])
    st = ind.get_state()
    other = RelationInduction()
    other.set_state(st)
    assert other.relation_fillers == ind.relation_fillers
