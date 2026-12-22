"""Why-questions must consult ranked evidence before refusing.

Measured (docs/ANALYSIS_CAT4.md): q116 "Why are flowers important to Melanie?" was answered
"honestly, not totally sure about flowers so far" under `metacognitive_uncertainty` while the top-ranked
record already said "Flowers bring joy. They represent growth, beauty and reminding us to appreciate the
small moments". The why path never looked at the evidence.
"""
from __future__ import annotations

from ravana.chat.participant_recall import ParticipantRecall


def _pr(records, owner="melanie"):
    pr = ParticipantRecall.__new__(ParticipantRecall)
    pr.records = records
    pr.speakers = {owner}
    return pr


def _recs():
    return [
        {"owner": "melanie", "session": 8, "ack": False, "question": False,
         "tk": ["flower", "bring", "joy", "represent", "growth", "beauty", "remind", "appreciate"],
         "text": "Flowers bring joy. They represent growth, beauty and reminding us to appreciate the small moments."},
        {"owner": "melanie", "session": 3, "ack": False, "question": False,
         "tk": ["running", "stress", "mind"],
         "text": "I've been running farther to de-stress, which has been great for my head."},
    ]


def test_why_question_returns_the_reason_clause_not_the_opening_clause():
    out = _pr(_recs()).why_answer("Why are flowers important to Melanie?")
    assert out
    assert "appreciate the small moments" in out.lower()
    assert out.lower().strip() != "flowers bring joy"


def test_non_why_question_is_not_answered_here():
    assert _pr(_recs()).why_answer("What flowers does Melanie like?") is None


def test_why_question_without_matching_evidence_fails_open():
    assert _pr(_recs()).why_answer("Why did Melanie move to Portugal?") is None


def test_why_question_with_empty_memory_is_safe():
    assert _pr([]).why_answer("Why are flowers important to Melanie?") is None
