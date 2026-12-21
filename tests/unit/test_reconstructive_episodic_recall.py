"""Tests for reconstructive episodic recall (RESEARCH_RECONSTRUCTIVE_EPISODIC_RECALL.md).

Covers:
- event-complete turn indexing (no sentence-fragment competition)
- question-focus clause extraction (gist rather than verbatim turn replay)
- grammatical set-valued query integration across episodes
- third-person deictic re-centering with morphosyntactic agreement
"""
from ravana.chat.participant_recall import (
    ParticipantRecall,
    _is_set_valued_question,
    _recenter_first_person,
)


def _seed_context(pr, owner="melanie", n=40):
    """Unrelated episodes establish corpus statistics for BM25 IDF/floor."""
    fillers = [
        "The garden grew quiet beside the river at dusk.",
        "A yellow kite drifted above the old wooden bridge.",
        "Winter snow covered the northern hills before dawn.",
        "Fresh bread cooled on the kitchen windowsill.",
        "The copper kettle whistled softly near the stove.",
    ]
    for k in range(n):
        pr.add_turn(owner, f"{fillers[k % len(fillers)]} Marker {k}.", session=99)


def test_long_turn_stays_one_event_and_focus_finds_answer_clause():
    pr = ParticipantRecall()
    _seed_context(pr)
    long_turn = (
        "Hey! That sounds like a lot of fun. I have been thinking a lot about "
        "my career lately and talking with friends about different options. "
        "The other day I went to a community event that was really inspiring "
        "and met several people who work in mental health. They talked about "
        "different therapeutic methods and how to best work with trans people, "
        "which I found fascinating. I hope to find a way to help people too."
    )
    assert len(long_turn) > 400
    before = len(pr.records)
    pr.add_turn("melanie", long_turn, session=4)
    assert len(pr.records) == before + 1, "a conversational turn is one episodic event"
    ans = pr.answer("What therapeutic methods did Melanie's event discuss?")
    assert ans
    assert "therapeutic methods" in ans.lower()
    assert "how to best work with trans people" in ans.lower()


def test_focus_extraction_drops_greeting_and_unrelated_sentence():
    pr = ParticipantRecall()
    _seed_context(pr)
    pr.add_turn("melanie", "That sounds nice. My favorite book is Becoming Nicole "
                           "and I highly recommend it. What are you reading?",
                session=7)
    ans = pr.answer("What book did Melanie recommend?")
    assert ans
    assert "Becoming Nicole" in ans
    assert "That sounds nice" not in ans


def test_plural_set_valued_question_integrates_two_episodes():
    assert _is_set_valued_question("What instruments does Melanie play?")
    assert not _is_set_valued_question("What did Melanie recommend?")
    assert not _is_set_valued_question("What is Caroline's relationship status?")
    pr = ParticipantRecall()
    _seed_context(pr)
    pr.add_turn("melanie", "I play clarinet every week.", session=15)
    pr.add_turn("melanie", "I also love playing my violin in the park.", session=2)
    ans = pr.answer("What instruments does Melanie play?")
    assert ans
    assert "clarinet" in ans.lower()
    assert "violin" in ans.lower()


def test_deictic_recentering_possessive_and_agreement():
    assert (_recenter_first_person("He hid his bone in my slipper once!", "melanie")
            == "He hid his bone in Melanie's slipper once!")
    assert _recenter_first_person("I am starting to realize self-care matters.", "melanie") \
        == "Melanie is starting to realize self-care matters."
    assert _recenter_first_person("I have two kids and I don't work full time.", "caroline") \
        == "Caroline has two kids and Caroline doesn't work full time."
    assert _recenter_first_person("I went to the shelter last week.", "caroline") \
        == "Caroline went to the shelter last week."
    ans_pr = ParticipantRecall()
    _seed_context(ans_pr)
    ans_pr.add_turn("melanie", "He hid his bone in my slipper once!", session=13)
    ans = ans_pr.answer("Where did Melanie's dog hide his bone?")
    assert ans and "Melanie's slipper" in ans


def test_third_person_question_recenters_but_first_person_question_does_not():
    pr = ParticipantRecall()
    _seed_context(pr)
    pr.add_turn("melanie", "I love painting landscapes on weekends.", session=1)
    ans_third = pr.answer("What does Melanie love painting?")
    assert ans_third and "Melanie" in ans_third and "my" not in ans_third.lower()
    ans_first = pr.answer("What did I say I love painting?")
    assert ans_first is None or "I love painting" in ans_first
