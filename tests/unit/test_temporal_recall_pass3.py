"""Tests for source-monitored temporal recall in the reasoning mixin.

Research: docs/RESEARCH_EVENT_TIME_BINDING.md §2.1, §2.5 (event time;
Johnson et al. 1993 source monitoring; Tulving & Pearlstone 1966 cue-driven
recall; WordNet lexical relations). These tests use a minimal fake host so
they exercise the pure recall/scoring logic without booting the full engine.
"""
from datetime import datetime

from ravana.chat.engine_reasoning import ReasoningMixin
from ravana.core.hippocampal_buffer import FactTriple


class _Buf:
    def __init__(self, facts):
        self._facts = list(facts)
        self.facts = {}
        for f in facts:
            self.facts.setdefault(f.said_by or "melanie", []).append(f)

    def retrieve_dated(self, subject):
        return [f for f in self._facts if f.absolute_date is not None]

    def retrieve_any(self, toks):
        return []


class _Host:
    _answer_temporal_recall = ReasoningMixin._answer_temporal_recall
    _format_temporal_anchor_answer = ReasoningMixin._format_temporal_anchor_answer

    def __init__(self, facts, episodes=None):
        self.hippocampal_buffer = _Buf(facts)
        self._episodes = list(episodes or [])
        self._date_grounder = None
        self._last_strategy = ""
        self._current_session_date = datetime(2023, 10, 20, 18, 55)

    def _all_episodic_records(self):
        return self._episodes


def _fact(obj, said_by, when, sess):
    return FactTriple(
        subject="melanie", predicate="is_about", object=obj, turn_number=0,
        session_date=sess, absolute_date=when, context_entity="",
        encoding_context=None, said_by=said_by,
    )


def test_source_monitoring_prefers_own_speaker_event():
    sess = datetime(2023, 10, 20, 18, 55)
    own = _fact(
        "Hey Caroline, that roadtrip this past weekend was insane! My son got "
        "into an accident.", "melanie", datetime(2023, 10, 14), sess)
    other = _fact(
        "Oops, sorry about the roadtrip and the accident! When did that "
        "happen?", "caroline", datetime(2023, 10, 2), sess)
    host = _Host([other, own])
    out = host._answer_temporal_recall(
        "When did Melanie's family go on a roadtrip?", "melanie")
    assert out is not None
    assert "14 October 2023" in out


def test_unattributed_fact_survives_source_filter():
    """Normalized third-person traces often have empty said_by; they are still
    the speaker's own memory and must outrank an explicitly other-speaker
    hearsay trace (pass-3 regression Q25/Q9)."""
    sess = datetime(2023, 7, 12, 16, 33)
    correct = _fact(
        "so much has happened since we last spoke - caroline went to an lgbtq "
        "conference two days ago and it was really special.", "",
        datetime(2023, 7, 10), sess)
    own_other = _fact(
        "caroline likes tea in the afternoon.", "caroline",
        datetime(2023, 6, 1), sess)
    hearsay = _fact(
        "last weekend caroline joined a mentorship program for lgbtq youth. "
        "caroline also attended a conference.", "melanie",
        datetime(2023, 7, 17), sess)
    host = _Host([hearsay, own_other, correct])
    out = host._answer_temporal_recall(
        "When did Caroline go to the LGBTQ conference?", "caroline")
    assert out is not None
    assert "10 July 2023" in out


def test_duration_disclosure_returns_grounded_since_year():
    sess = datetime(2023, 9, 13, 15, 0)
    f = FactTriple(
        subject="melanie", predicate="is_about",
        object="Seven years now, I've been doing painting and pottery.",
        turn_number=0, session_date=sess, absolute_date=None,
        context_entity="", encoding_context=None, said_by="melanie")
    host = _Host([f])
    host._current_session_date = sess
    out = host._answer_temporal_recall(
        "How long has Melanie been practicing art?", "melanie")
    assert out is not None
    assert "Since 2016" in out


def test_duration_question_prefers_direct_disclosure_over_speaker_and_community_match():
    """Speaker names in the question are not content cues, and a single
    broad WordNet neighbour (group ~ community) must not beat a direct
    duration disclosure ("friends for 4 years")."""
    sess = datetime(2023, 7, 12, 16, 33)
    friends = _fact(
        "I've known these friends for 4 years now and they're like family.",
        "caroline", None, sess)
    conference = _fact(
        "I went to an LGBTQ conference two days ago and it was such a "
        "welcoming community - it's shown me how important it is to fight "
        "for trans rights.", "caroline", datetime(2023, 7, 10), sess)
    host = _Host([conference, friends])
    host._current_session_date = sess
    out = host._answer_temporal_recall(
        "How long has Caroline had her current group of friends for?",
        "caroline")
    assert out == "4 years"


def test_explicit_event_time_beats_wordnet_neighbour_on_exact_tie():
    """On equal exact cue overlap, the explicitly grounded episode (talent
    show next month -> 28 September) must outrank a semantically nearby
    episode defaulted to the session date (28 August); semantic associates
    are only a tie-breaker after exact cues and event-time grounding."""
    sess = datetime(2023, 8, 28, 15, 19)
    exp = datetime(2023, 9, 28, 15, 19)
    f = _fact(
        "we're putting together a talent show for the kids next month.",
        "", exp, sess)
    park = {
        "text": (
            "Caroline: Wow, your kids had so much fun at the park! Being "
            "outdoors can be really enjoyable. I had the chance to volunteer "
            "at an LGBTQ+ youth center and show support."),
        "event_date": sess, "session_date": sess, "said_by": "caroline",
    }
    talent = {
        "text": (
            "Caroline: We're putting together a talent show for the kids "
            "next month. I'm looking forward to seeing how proud they'll "
            "feel of their talents!"),
        "event_date": exp, "session_date": sess, "said_by": "caroline",
    }
    host = _Host([f], episodes=[park, talent])
    host._current_session_date = sess
    out = host._answer_temporal_recall(
        "When is Caroline's youth center putting on a talent show?",
        "caroline")
    assert out is not None
    assert "28 September 2023" in out


def test_weekday_source_realizes_sunday_weekend_endpoint():
    sess = datetime(2023, 5, 25, 13, 14)
    f = _fact("I ran a charity race for mental health last Saturday.",
              "melanie", datetime(2023, 5, 20), sess)
    host = _Host([f])
    host._current_session_date = sess
    out = host._answer_temporal_recall(
        "When did Melanie run a charity race?", "melanie")
    assert out is not None
    assert "sunday before 25 may 2023" in out.lower()


def test_last_weekend_source_keeps_weekend_label():
    sess = datetime(2023, 7, 17, 14, 31)
    f = _fact("Last weekend I joined a mentorship program.",
              "caroline", datetime(2023, 7, 15), sess)
    host = _Host([f])
    host._current_session_date = sess
    out = host._answer_temporal_recall(
        "When did Caroline join a mentorship program?", "caroline")
    assert out is not None
    assert "weekend before 17 july 2023" in out.lower()


def test_joint_last_year_event_returns_event_year():
    sess = datetime(2023, 7, 3, 13, 36)
    fact = _fact("Last week I went to an LGBTQ+ pride parade.",
                 "caroline", datetime(2023, 6, 26), sess)
    other = _fact("I am Caroline's friend.", "melanie", None, sess)
    ep = {
        "text": "Caroline: We had a blast last year at the Pride fest.",
        "said_by": "caroline",
        "session_date": datetime(2023, 8, 17, 13, 50),
        "event_date": datetime(2022, 8, 17, 13, 50),
    }
    host = _Host([fact, other], episodes=[ep])
    host._current_session_date = sess
    out = host._answer_temporal_recall(
        "When did Caroline and Melanie go to a pride festival together?",
        "caroline")
    assert out == "2022"
