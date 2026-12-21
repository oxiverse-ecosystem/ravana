"""Tests for conversational temporal grounding aliases and weekend spans.

Research: docs/RESEARCH_EVENT_TIME_BINDING.md (event time, Friedman 1993;
Grosz et al. 1995 Centering). The LongMemEval/LoCoMo event-recall planner
needs event-time onsets for conversational abbreviations ("last Fri",
"last Tues") and multi-day windows ("two weekends ago") so episodic ordering
compares when events happened rather than when they were reported.
"""
from datetime import datetime

from ravana.core.temporal_grounding import DateGrounder


def test_weekday_abbreviations_resolve_like_full_weekday_names():
    g = DateGrounder()
    # Wednesday 23 Aug 2023: previous Friday is 18 Aug; previous Tuesday 22 Aug.
    wed = datetime(2023, 8, 23, 15, 31)
    fri = g.resolve_relative("last Fri", wed)
    tue = g.resolve_relative("last Tues", wed)
    assert fri is not None and fri.date.date() == datetime(2023, 8, 18).date()
    assert tue is not None and tue.date.date() == datetime(2023, 8, 22).date()
    full_fri = g.resolve_relative("last Friday", wed)
    full_tue = g.resolve_relative("last Tuesday", wed)
    assert full_fri is not None and fri.date.date() == full_fri.date.date()
    assert full_tue is not None and tue.date.date() == full_tue.date.date()


def test_thursday_alias_and_bare_weekday():
    g = DateGrounder()
    thu = datetime(2023, 8, 17, 14, 24)
    # "last Tues" from Thursday 17 Aug is Tuesday 15 Aug.
    tue = g.resolve_relative("last Tues", thu)
    assert tue is not None and tue.date.date() == datetime(2023, 8, 15).date()
    # "this Thurs" on Thursday is the same day (most recent occurrence).
    th = g.resolve_relative("this Thurs", thu)
    assert th is not None and th.date.date() == datetime(2023, 8, 17).date()


def test_last_night_is_previous_calendar_day():
    g = DateGrounder()
    mon = datetime(2023, 8, 14, 14, 24)
    r = g.resolve_relative("last night was amazing", mon)
    assert r is not None and r.date.date() == datetime(2023, 8, 13).date()


def test_narrative_order_resolves_earlier_event_relative_before_later_background_ago():
    """A turn narrates its main event first, then appends an interval that
    reaches into the present ("last week ... since I started transitioning
    three years ago").  Event time comes from the first mentioned clause,
    not from regex-family priority that would let the later "N ago" win
    (Friedman 1993; Zwaan & Radvansky 1998)."""
    g = DateGrounder()
    text = (
        "Hey Melanie! How's it going? I wanted to tell you about my school "
        "event last week. It was awesome! It talked about my transgender "
        "journey and encouraged students to get involved in the LGBTQ "
        "community. It was great to see their reactions. It made me reflect "
        "on how far I've come since I started transitioning three years ago."
    )
    r = g.ground_utterance(text, datetime(2023, 6, 9, 11, 0))
    assert r is not None
    assert r.date.date() == datetime(2023, 6, 2).date()
    assert r.granularity == "week"


def test_weekends_ago_shifts_by_calendar_weeks():
    g = DateGrounder()
    mon = datetime(2023, 7, 17, 14, 31)
    r = g.resolve_relative("we went camping with my fam two weekends ago", mon)
    assert r is not None and r.date.date() == datetime(2023, 7, 3).date()
    one = g.resolve_relative("that roadtrip this past weekend", datetime(2023, 10, 20))
    assert one is not None and one.date.date() == datetime(2023, 10, 14).date()
