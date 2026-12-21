"""Tests for the second reconstructive/episodic recall pass (2026-12-21).

Design and citations: docs/RESEARCH_RECONSTRUCTIVE_EPISODIC_RECALL.md §2.6.
Each test exercises a mechanism, not a phrase lookup table.
"""
from ravana.chat.engine_reasoning import ReasoningMixin
from ravana.chat.participant_recall import ParticipantRecall
from ravana.core.hippocampal_buffer import FactTriple


def _seed(pr, owner="melanie", n=30):
    fillers = [
        "The garden grew quiet beside the river at dusk.",
        "A yellow kite drifted above the old wooden bridge.",
        "Winter snow covered the northern hills before dawn.",
        "Fresh bread cooled on the kitchen windowsill.",
        "The copper kettle whistled softly near the stove.",
    ]
    for k in range(n):
        pr.add_turn(owner, f"{fillers[k % len(fillers)]} Marker {k}.", session=99)


def test_recency_deictic_selects_latest_event_with_caption_subject():
    pr = ParticipantRecall()
    _seed(pr)
    pr.add_turn(
        "melanie",
        "Sunflowers mean warmth and happiness. Here's a painting I did recently.",
        session=14,
        caption="a painting of a sunflower on a canvas",
    )
    pr.add_turn(
        "melanie",
        "I've been painting a lot lately. Here's my latest piece.",
        session=17,
        caption="a painting of a sunset with a pink sky",
    )
    ans = pr.answer("What is Melanie painting recently?")
    assert ans and "sunset" in ans.lower()
    assert "sunflower" not in ans.lower()


def test_recency_deictic_does_not_override_explicit_date_scope():
    pr = ParticipantRecall()
    _seed(pr)
    pr.add_turn(
        "melanie",
        "Here's a painting I did recently.",
        session=14,
        date="1 October, 2023",
        caption="a painting of a sunflower on a canvas",
    )
    pr.add_turn(
        "melanie",
        "I've been painting lately. Here's my latest piece.",
        session=17,
        date="13 October, 2023",
        caption="a painting of a sunset with a pink sky",
    )
    # An explicit date is an event-time anchor, not a recency deictic.
    assert pr._recency_pick(
        [(1.0, 1, pr.records[-1])],
        "what did melanie paint on october 13, 2023?",
        "melanie",
        {"paint", "melanie"},
        set(),
    ) is None
    ans = pr.answer("What did Melanie paint on October 13, 2023?")
    assert ans and "sunset" in ans.lower()


def test_anaphoric_elaboration_after_listener_backchannel():
    pr = ParticipantRecall()
    _seed(pr)
    pr.add_turn(
        "melanie",
        "The meteor shower was amazing - it felt like the sky was showing off.",
        session=10,
        caption="a photo of a meteor shower",
    )
    pr.add_turn("caroline", "That sounds incredible!", session=10)
    pr.add_turn(
        "melanie",
        "It was one of those moments where I felt tiny and in awe of the universe.",
        session=10,
    )
    ans = pr.answer("How did Melanie feel while watching the meteor shower?")
    assert ans and "awe of the universe" in ans.lower()


def test_pronominal_object_binds_to_preceding_presentation_np():
    pr = ParticipantRecall()
    _seed(pr)
    pr.add_turn(
        "caroline",
        "I made this stained glass window to remind people of resilience.",
        session=14,
    )
    pr.add_turn(
        "caroline",
        "It was made for a local church and shows time changing their lives.",
        session=14,
    )
    ans = pr.answer("What did Caroline make for a local church?")
    assert ans == "a stained glass window"


def test_identity_question_does_not_inherit_presented_object_np():
    pr = ParticipantRecall()
    _seed(pr)
    pr.add_turn(
        "caroline",
        "I made this stained glass window to remind people of resilience.",
        session=14,
    )
    pr.add_turn(
        "caroline",
        "I made it to show my own journey as a transgender woman.",
        session=14,
    )
    ans = pr.answer("What is Caroline's identity?")
    assert ans and "transgender woman" in ans.lower()
    assert "stained glass" not in ans.lower()


def test_joint_shared_painting_integrates_two_speakers():
    pr = ParticipantRecall()
    _seed(pr)
    pr.add_turn(
        "melanie",
        "We love painting together lately. Here's our latest work.",
        session=8,
        caption="a painting of a sunset with a palm tree",
    )
    pr.add_turn(
        "caroline",
        "I've been busy painting - here's something I just finished.",
        session=14,
        caption="a painting of a sunset on a small easel",
    )
    ans = pr.answer("What subject have Caroline and Melanie both painted?")
    assert ans == "They both painted sunsets."


class _Buf:
    def __init__(self, facts):
        self._facts = list(facts)
        self.facts = {"caroline": list(facts)}

    def retrieve_dated(self, subject):
        return [f for f in self._facts if subject in (f.subject or "").lower()
                and f.absolute_date is not None]

    def retrieve_any(self, toks):
        return []


class _Host:
    _answer_temporal_recall = ReasoningMixin._answer_temporal_recall

    def __init__(self, facts):
        self.hippocampal_buffer = _Buf(facts)
        self._date_grounder = None


def test_explicit_duration_in_episodic_fact_answers_how_long():
    fact = FactTriple(
        subject="caroline",
        predicate="is_about",
        object=("they've been there through everything, caroline has known "
                "these friends for 4 years, since caroline moved from "
                "caroline's home country."),
        turn_number=0,
        session_date=None,
        absolute_date=None,
        context_entity="",
        encoding_context=None,
    )
    host = _Host([fact])
    out = host._answer_temporal_recall(
        "How long has Caroline had her current group of friends for?",
        "caroline",
    )
    assert out == "4 years"
