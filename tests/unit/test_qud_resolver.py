"""Unit tests for QUD discourse adjacency resolver (Roberts 2012)."""
from __future__ import annotations

from ravana.chat.participant_recall import ParticipantRecall, stem
from ravana.chat.qud_resolver import is_interlocutor_qud_prompt, resolve_qud_adjacency


def test_interlocutor_prompt_propagates_to_adjacent_owner_turn():
    rec_prompt = {
        "owner": "caroline",
        "session": 3,
        "text": "How do you prioritize self-care with such a busy schedule?",
        "tk": ["prioritize", "self", "care", "busy", "schedule"],
        "question": True,
        "ack": False,
    }
    rec_answer = {
        "owner": "melanie",
        "session": 3,
        "text": "I carve out quiet mornings for painting and long runs.",
        "tk": ["carve", "quiet", "mornings", "painting", "long", "runs"],
        "question": False,
        "ack": False,
    }
    rec_distractor = {
        "owner": "melanie",
        "session": 1,
        "text": "Self-care is important for everyone.",
        "tk": ["self", "care", "important", "everyone"],
        "question": False,
        "ack": False,
    }
    records = [rec_distractor, rec_prompt, rec_answer]
    q_stems = {stem(w) for w in ("prioritize", "self", "care")}
    scored = [
        (3.0, len(rec_prompt["text"]), rec_prompt),
        (1.4, len(rec_distractor["text"]), rec_distractor),
        (0.2, len(rec_answer["text"]), rec_answer),
    ]
    updated, fired = resolve_qud_adjacency(records, scored, "melanie", q_stems, stem)
    assert fired is True
    assert updated[0][2] is rec_answer


def test_qud_does_not_cross_session_boundary():
    rec_prompt = {
        "owner": "caroline",
        "session": 1,
        "text": "How do you prioritize self-care?",
        "tk": ["prioritize", "self", "care"],
        "question": True,
        "ack": False,
    }
    rec_next_session = {
        "owner": "melanie",
        "session": 2,
        "text": "We went to the beach yesterday.",
        "tk": ["went", "beach", "yesterday"],
        "question": False,
        "ack": False,
    }
    q_stems = {stem(w) for w in ("prioritize", "self", "care")}
    scored = [(2.0, len(rec_next_session["text"]), rec_next_session)]
    updated, fired = resolve_qud_adjacency(
        [rec_prompt, rec_next_session], scored, "melanie", q_stems, stem
    )
    assert fired is False
    assert updated == scored


def test_why_answer_admits_frequent_topic_with_causal_marker():
    pr = ParticipantRecall()
    # Add several turns mentioning adoption so its df > 5%
    for i in range(6):
        pr.add_turn("Caroline", f"We talked about adoption plans in session {i}.", session=i + 1)
    pr.add_turn(
        "Caroline",
        "I chose that adoption agency because they are inclusive and supportive of all families.",
        session=7,
    )
    ans = pr.why_answer("Why did Caroline choose the adoption agency?")
    assert ans is not None
    assert "inclusive" in ans.lower() or "supportive" in ans.lower()


def test_tcm_anaphor_bridging_and_action_resolution():
    pr = ParticipantRecall()
    pr.add_turn("Caroline", "Have you looked into an adoption agency yet?", session=1)
    pr.add_turn(
        "Caroline",
        "I chose them 'cause they help families with adoption and support everyone.",
        session=1,
    )
    ans = pr.why_answer("Why did Caroline choose the adoption agency?")
    assert ans is not None
    assert "help families" in ans.lower()

    pr2 = ParticipantRecall()
    pr2.add_turn("Melanie", "We went to the store earlier today.", session=1)
    pr2.add_turn("Melanie", "The weather was sunny all morning.", session=1)
    pr2.add_turn("Melanie", "We went on a nature walk after the trip!", session=2)
    pr2.add_turn("Caroline", "That sounds so relaxing!", session=2)
    pr2.add_turn("Melanie", "Yup, we just did it yesterday! It was a nice way to relax.", session=2)
    ans2 = pr2.answer("What did Melanie do after the trip to relax?")
    assert ans2 is not None
    assert "nature walk" in ans2.lower()


def test_distill_answer_core():
    from ravana.chat.qud_resolver import distill_answer_core

    assert (
        distill_answer_core(
            "Melanie is starting to realize that self-care is really important.",
            "What did Melanie realize after the race?",
        )
        == "self-care is really important."
    )
    assert (
        distill_answer_core(
            "BTW, recently Melanie got hurt and had to take a break from pottery, which Melanie uses for peace.",
            "What setback did Melanie face?",
        )
        == "Melanie got hurt and had to take a break from pottery"
    )
