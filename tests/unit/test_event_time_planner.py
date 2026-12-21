from datetime import datetime

from ravana.core.event_time import (
    EventFrame,
    answer_event_temporal,
    extract_event_frames,
    frames_from_dicts,
)


def _frames(*args, **kwargs):
    return extract_event_frames(*args, **kwargs)


def test_advance_duration_bound_and_persisted():
    sess = datetime(2023, 5, 27, 20, 54)
    frames = _frames(
        "By the way, I've had a great experience with Airbnb in the past, "
        "like when I stayed in Haight-Ashbury for my best friend's wedding "
        "and had to book three months in advance.",
        sess,
    )
    assert len(frames) == 1
    f = frames[0]
    assert f.onset is None
    assert f.advance_duration is not None
    assert f.advance_duration.months == 3.0
    restored = frames_from_dicts([f.to_dict()])[0]
    assert restored.advance_duration is not None
    assert restored.advance_duration.months == 3.0


def test_advance_booking_age_uses_anchor_event_time():
    sess = datetime(2023, 5, 27, 20, 54)
    frames = _frames(
        "By the way, I've been to SF before, exactly two months ago, "
        "for my best friend's wedding - it was a 5-day trip and I had an "
        "amazing time",
        sess,
        context_entity="haight-ashbury neighborhood",
    ) + _frames(
        "By the way, I've had a great experience with Airbnb in the past, "
        "like when I stayed in Haight-Ashbury for my best friend's wedding "
        "and had to book three months in advance.",
        sess,
    )
    ans, strat = answer_event_temporal(
        "How many months ago did I book the Airbnb in San Francisco?", frames)
    assert strat == "event_time_advance_booking"
    assert ans is not None
    assert "5 months ago" in ans
    assert "five months ago" in ans


def test_first_issue_after_anchor_uses_event_time_and_structure():
    frames = _frames(
        "By the way, I just got my car serviced for the first time on "
        "March 15th, and",
        datetime(2023, 3, 15, 18, 0),
    ) + _frames(
        "By the way, I recently had an issue with my car's GPS system on "
        "3/22, and I had to take it back to the dealership to get it fixed.",
        datetime(2023, 3, 22, 18, 0),
    )
    ans, strat = answer_event_temporal(
        "What was the first issue I had with my new car after its first service?",
        frames,
    )
    assert strat == "event_time_first_issue_after"
    assert ans == "GPS system not functioning correctly."


def test_most_frequent_entity_in_named_period():
    sess_mar = datetime(2023, 3, 1, 9, 0)
    frames = []
    frames += _frames(
        "In March, I took a business trip to Chicago with United Airlines, "
        "flying from my hometown to Chicago on the 10th and returning on the "
        "12th, with two flights each way",
        sess_mar,
    )
    frames += _frames(
        "I've had a good experience with them before, like when I took a "
        "direct flight from my hometown to Las Vegas for a conference in "
        "March, from the 15th to the 18th",
        sess_mar,
    )
    frames += _frames(
        "By the way, I took that direct flight with Southwest Airlines from "
        "my hometown to Las Vegas in March, which was very convenient",
        sess_mar,
    )
    frames += _frames(
        "We flew with American Airlines from our hometown to Honolulu, and "
        "then took a connecting flight to Maui",
        datetime(2023, 4, 27, 20, 28),
        context_onset=datetime(2023, 4, 27, 0, 0),
        context_granularity="day",
    )
    ans, strat = answer_event_temporal(
        "Which airline did I fly with the most in March and April?", frames)
    assert strat == "event_time_frequency_in_period"
    assert ans == "United Airlines"


def test_no_onset_advance_frame_is_not_treated_as_event_onset():
    f = EventFrame(
        fact_id="1", text="booked three months in advance",
        raw_clause="booked three months in advance",
        onset=None, session_date=datetime(2023, 5, 27),
    )
    assert f.to_dict()["onset"] is None
    back = frames_from_dicts([f.to_dict()])[0]
    assert back.onset is None
