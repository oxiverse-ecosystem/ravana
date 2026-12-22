"""Duration questions must be answered from the turn that states the duration.

Measured motivation (docs/ANALYSIS_CAT2.md): "how long ago was Caroline's 18th birthday?" was answered
with a dictionary refusal while the transcript said "for my 18th birthday ten years ago". The fix has
three failure modes of its own, and each is pinned here so a later refactor cannot quietly reintroduce
them: answering a non-duration question, matching a turn that shares only a generic word ("year"), and
failing on the index attribute the engine actually exposes.
"""
from __future__ import annotations

from ravana.chat.participant_recall import ParticipantRecall


def _pr(records):
    pr = ParticipantRecall.__new__(ParticipantRecall)
    pr.records = records
    return pr


def _records():
    return [
        {"owner": "caroline", "session": 4,
         "text": "A friend made it for my 18th birthday ten years ago. The pattern is lovely."},
        {"owner": "caroline", "session": 6,
         "text": "I started playing acoustic guitar about five years ago."},
        {"owner": "melanie", "session": 2,
         "text": "I love the ocean and go camping whenever I can."},
    ]


def test_duration_question_uses_the_stated_duration():
    assert _pr(_records()).duration_answer("How long ago was Caroline's 18th birthday?") == "10 years ago"


def test_number_words_are_normalised_to_digits():
    out = _pr(_records()).duration_answer("How long ago did Caroline start playing acoustic guitar?")
    assert out == "5 years ago"


def test_non_duration_question_returns_none():
    pr = _pr(_records())
    assert pr.duration_answer("What did Caroline paint?") is None
    assert pr.duration_answer("When did Melanie go camping?") is None


def test_generic_word_alone_cannot_match():
    """A turn that shares only `year` with the question must not answer a duration question."""
    pr = _pr([{"owner": "melanie", "session": 1,
               "text": "Every year we celebrate with a big party and lots of songs."}])
    assert pr.duration_answer("How long ago was Caroline's 18th birthday?") is None


def test_empty_memory_is_not_an_error():
    assert _pr([]).duration_answer("How long ago was Caroline's 18th birthday?") is None
