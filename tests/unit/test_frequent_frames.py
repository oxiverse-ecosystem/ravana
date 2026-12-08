"""Tests for the frequent-frame inducer (`ravana.language.frequent_frames`).

The properties that matter (Task 4a, D22 step 2):

- known frames induce coherent categories on a fixture corpus;
- an ambiguous word (`form`) gets *different* categories in different
  frames — there is no per-word label to disagree with itself;
- the same stream always yields the same categories (determinism);
- categories emerge only after enough evidence accumulates online, and
  occurrences in infrequent frames / at edges stay unassigned.

These tests never boot the engine: the inducer is a pure stream counter.
"""
import pytest

from ravana.language.frequent_frames import (
    FrequentFrameInducer,
    split_sequences,
    tokenize,
)

NOUNS = ["gear", "wheel", "alarm", "motor", "lever"]
VERBS = ["lift", "turn", "check", "move", "hold"]


def _fixture_stream():
    """Deterministic fixture stream.

    `the _ is` is filled by NOUNS (+ `form`); `must _ the` by VERBS
    (+ `form`). `form` therefore occurs in both frames, repeatedly.
    """
    seqs = [["the", n, "is", "ready"] for n in NOUNS]
    seqs += [["we", "must", v, "the", "panel"] for v in VERBS]
    for _ in range(3):
        seqs.append(["the", "form", "is", "ready"])
        seqs.append(["we", "must", "form", "the", "panel"])
    return seqs


def _inducer(stream=None, **kw):
    kw.setdefault("min_frame_count", 3)
    kw.setdefault("min_frame_members", 2)
    ind = FrequentFrameInducer(**kw)
    ind.observe_stream(_fixture_stream() if stream is None else stream)
    return ind


def test_known_frames_induce_coherent_categories():
    ind = _inducer()
    frequent = ind.frequent_frames()

    assert ("the", "is") in frequent
    assert ("must", "the") in frequent
    # Coherent: each frame's fillers are exactly one fixture class (+ form).
    assert set(NOUNS) <= set(frequent[("the", "is")])
    assert set(VERBS) <= set(frequent[("must", "the")])
    assert not (set(NOUNS) & set(VERBS))

    assert ind.category_for_occurrence(["the", "gear", "is", "ready"], 1) == ("the", "is")
    assert (
        ind.category_for_occurrence(["we", "must", "lift", "the", "panel"], 2)
        == ("must", "the")
    )


def test_ambiguous_word_gets_different_categories_per_frame():
    ind = _inducer()
    as_noun = ind.category_for_occurrence(["the", "form", "is", "ready"], 1)
    as_verb = ind.category_for_occurrence(
        ["we", "must", "form", "the", "panel"], 2
    )
    assert as_noun == ("the", "is")
    assert as_verb == ("must", "the")
    assert as_noun != as_verb

    # The word's history spans both categories; there is no single label.
    history = {frame for frame, _ in ind.frames_for_word("form")}
    assert {("the", "is"), ("must", "the")} <= history


def test_determinism_same_stream_same_categories():
    a = _inducer()
    b = _inducer()
    assert list(a.frequent_frames()) == list(b.frequent_frames())
    assert a.frequent_frames() == b.frequent_frames()
    probe = ["we", "must", "form", "the", "panel"]
    assert a.assign(probe) == b.assign(probe)
    assert a.assign(["the", "form", "is", "ready"]) == b.assign(
        ["the", "form", "is", "ready"]
    )


def test_online_accumulation_unassigned_until_threshold():
    ind = FrequentFrameInducer(min_frame_count=3, min_frame_members=2)
    probe = ["the", "gear", "is", "ready"]
    assert ind.category_for_occurrence(probe, 1) is None  # nothing seen yet

    ind.observe_tokens(["the", "gear", "is", "ready"])
    assert ind.category_for_occurrence(probe, 1) is None  # total 1 < 3

    ind.observe_tokens(["the", "wheel", "is", "ready"])
    assert ind.category_for_occurrence(probe, 1) is None  # total 2 < 3

    ind.observe_tokens(["the", "alarm", "is", "ready"])
    assert ind.category_for_occurrence(probe, 1) == ("the", "is")  # threshold met


def test_single_member_frame_is_a_collocation_not_a_category():
    ind = FrequentFrameInducer(min_frame_count=3, min_frame_members=2)
    for _ in range(5):
        ind.observe_tokens(["the", "gear", "is", "ready"])
    # Frequent by count, but filled by one word only: not a category.
    assert ("the", "is") not in ind.frequent_frames()
    assert ind.category_for_frame("the", "is") is None

    ind.observe_tokens(["the", "wheel", "is", "ready"])
    assert ind.category_for_frame("the", "is") == ("the", "is")


def test_edges_and_unseen_frames_are_unassigned():
    ind = _inducer()
    assigned = ind.assign(["the", "gear", "is", "ready"])
    assert assigned[0] is None  # no left neighbour
    assert assigned[-1] is None  # no right neighbour
    assert assigned[1] == ("the", "is")

    # A frame never observed is unassigned, not guessed.
    assert ind.category_for_occurrence(["the", "gear", "was", "ready"], 1) is None
    assert ind.category_for_frame("the", "was") is None


def test_assign_length_matches_tokens():
    ind = _inducer()
    toks = ["we", "must", "form", "the", "panel"]
    assert len(ind.assign(toks)) == len(toks)


def test_observe_text_and_tokenizer_keeps_single_letter_words():
    assert tokenize("A gear is here.") == ["a", "gear", "is", "here"]
    seqs = split_sequences("The gear is ready. We must lift the panel!")
    assert ["the", "gear", "is", "ready"] in seqs
    assert ["we", "must", "lift", "the", "panel"] in seqs

    ind = FrequentFrameInducer(min_frame_count=3, min_frame_members=2)
    ind.observe_text("The gear is ready. We must lift the panel.")
    assert ind.sequences_seen == 2
    assert ind.tokens_seen == 9


def test_invalid_thresholds_rejected():
    with pytest.raises(ValueError):
        FrequentFrameInducer(min_frame_count=0)
    with pytest.raises(ValueError):
        FrequentFrameInducer(min_frame_members=0)
