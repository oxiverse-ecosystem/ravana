"""Tests for pass-7 co-constructed self-description and situation-model binding.

Research: docs/RESEARCH_EVENT_TIME_BINDING.md §7 (Clark & Brennan 1991;
Zwaan & Radvansky 1998; Grosz et al. 1995; Johnson 1993).
"""
from ravana.chat.participant_recall import ParticipantRecall


def _recall_with(turns):
    idx = ParticipantRecall()
    for i, (speaker, text) in enumerate(turns):
        idx.add_turn(speaker, text, session=i // 2 + 1,
                     date=f"10:30 am on {i // 2 + 1} October, 2023")
    return idx


def test_present_self_description_combines_both_speakers_adjacent_turns():
    idx = _recall_with([
        ("melanie", "I had a nice day today."),
        ("caroline", "That sounds lovely."),
        ("caroline", "Being ourselves is such a great feeling. It's an ongoing "
                     "adventure of learning and growing."),
        ("melanie", "Life's about learning and exploring. Glad we can be on "
                    "this trip together."),
    ])
    ans = idx.answer(
        "How do Melanie and Caroline describe their journey through life together?")
    assert ans is not None
    low = ans.lower()
    assert "ongoing adventure of learning and growing" in low
    assert "trip together" in low


def test_neighbor_context_records_following_turn():
    idx = _recall_with([
        ("melanie", "We always look forward to our family camping trip. We "
                    "roast marshmallows and tell stories."),
        ("caroline", "That sounds peaceful and calming."),
    ])
    first = idx.records[0]
    assert first.get("nbr_tk")
    assert any(t.startswith("peac") or t.startswith("calm") or t.startswith("sound")
               for t in first["nbr_tk"])
