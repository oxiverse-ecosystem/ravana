"""Induced attribute classes must be learned from adjacency alone and must abstain honestly."""
from __future__ import annotations

from ravana.chat import attribute_classes as ac


def _records():
    return [
        {"owner": "a", "text": "I go hiking every weekend.", "prev_question": False},
        {"owner": "b", "text": "What do you do for fun?", "prev_question": False},
        {"owner": "a", "text": "I also love painting and camping.", "prev_question": False},
        {"owner": "b", "text": "What is your job?", "prev_question": False},
        {"owner": "a", "text": "I work in a bank as an accountant.", "prev_question": False},
    ]


def test_stem_is_rule_based_and_safe():
    assert ac.stem("camping") == "camp"
    assert ac.stem("hobbies") == "hobby"
    assert ac.stem("painted") == "paint"
    assert ac.stem("glass") == "glass"


def test_induce_uses_adjacency_when_question_text_is_missing():
    classes = ac.induce(_records(), min_value_support=1, min_overlap=1, jaccard=0.3)
    assert classes, "adjacent turns must supply the cue/value pairs"


def test_no_adjacency_means_no_classes():
    """A single record has no neighbour, so the honest answer is abstention, not a guess."""
    assert ac.induce([{"owner": "a", "text": "I go hiking."}]) == {}


def test_match_returns_empty_when_nothing_overlaps():
    classes = ac.induce(_records(), min_value_support=1, min_overlap=1, jaccard=0.3)
    k, n = ac.match("quantum chromodynamics", classes)
    assert n == 0


def test_match_reports_overlap_count_so_callers_can_require_two_cues():
    classes = ac.induce(_records(), min_value_support=1, min_overlap=1, jaccard=0.3)
    _, n = ac.match("what do you do for fun", classes)
    assert isinstance(n, int)


def test_max_class_size_drops_topic_blobs():
    records = _records()
    big = ac.induce(records, min_value_support=1, min_overlap=1, jaccard=0.0, max_class_size=0)
    small = ac.induce(records, min_value_support=1, min_overlap=1, jaccard=0.0, max_class_size=2)
    assert sum(len(v) for _, v in small.values()) <= sum(len(v) for _, v in big.values())


def test_members_and_cues_are_sets_not_lists():
    classes = ac.induce(_records(), min_value_support=1, min_overlap=1, jaccard=0.3)
    for k in classes:
        assert isinstance(ac.members(classes, k), set)
        assert isinstance(ac.cues(classes, k), set)
