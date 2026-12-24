"""Unit tests for REMERGE recurrent cross-episode integrator with IOR."""
from __future__ import annotations

from ravana.chat.participant_recall import stem
from ravana.chat.remerge_integrator import (
    is_multi_episode_query,
    remerge_order_scored_candidates,
    remerge_select_episodes,
)


def test_is_multi_episode_query_structural_cues():
    assert is_multi_episode_query("What activities does Melanie partake in?") is True
    assert is_multi_episode_query("Where has Melanie camped?") is True
    assert is_multi_episode_query("What books has Melanie read?") is True
    assert is_multi_episode_query("What does Melanie do to destress?") is True
    assert is_multi_episode_query("What is Caroline's relationship status?") is False
    assert is_multi_episode_query("Who is Melanie's best friend?") is False


def test_remerge_ior_spreads_across_sessions_instead_of_saturating():
    # Two high-scoring camping turns in session 1, and pottery/painting in sessions 2 & 3
    r_camp1 = {
        "session": 1,
        "text": "I love camping in the mountains with my family.",
        "tk": ["love", "camping", "mountains", "family"],
    }
    r_camp2 = {
        "session": 1,
        "text": "Camping in the mountains is our favorite weekend trip.",
        "tk": ["camping", "mountains", "favorite", "weekend", "trip"],
    }
    r_pottery = {
        "session": 2,
        "text": "I started a pottery class to relax after work.",
        "tk": ["started", "pottery", "class", "relax", "work"],
    }
    r_paint = {
        "session": 3,
        "text": "Painting landscapes on Sunday mornings keeps me grounded.",
        "tk": ["painting", "landscapes", "sunday", "mornings", "grounded"],
    }
    scored = [
        (5.0, len(r_camp1["text"]), r_camp1),
        (4.5, len(r_camp2["text"]), r_camp2),
        (3.2, len(r_pottery["text"]), r_pottery),
        (3.0, len(r_paint["text"]), r_paint),
    ]
    selected = remerge_select_episodes(
        scored,
        class_members={stem(w) for w in ("camping", "pottery", "painting")},
        stem_fn=stem,
        max_episodes=3,
    )
    sessions = [r["session"] for r in selected]
    assert 1 in sessions
    assert 2 in sessions
    assert 3 in sessions
    assert len(selected) == 3


def test_remerge_stops_early_when_only_one_relevant_episode():
    r_main = {
        "session": 1,
        "text": "I read Charlotte's Web last summer.",
        "tk": ["read", "charlotte", "web", "last", "summer"],
    }
    r_weak = {
        "session": 2,
        "text": "The weather was sunny today.",
        "tk": ["weather", "sunny", "today"],
    }
    scored = [
        (6.0, len(r_main["text"]), r_main),
        (0.5, len(r_weak["text"]), r_weak),
    ]
    selected = remerge_select_episodes(scored, stem_fn=stem)
    assert len(selected) == 1
    assert selected[0] is r_main


def test_remerge_set_order_keeps_evidence_floor_and_needs_cross_session_class_support():
    seed = {"session": 1, "text": "Camping in the mountains.",
            "tk": ["camping", "mountains"]}
    same_session = {"session": 1, "text": "Camping with family.",
                    "tk": ["camping", "family"]}
    pottery = {"session": 2, "text": "I started pottery.",
               "tk": ["started", "pottery"]}
    painting = {"session": 3, "text": "I enjoy painting.",
                "tk": ["enjoy", "painting"]}
    weak = {"session": 4, "text": "I went swimming.",
            "tk": ["went", "swimming"]}
    scored = [
        (5.0, 3, seed),
        (4.5, 3, same_session),
        (3.2, 3, pottery),
        (3.0, 3, painting),
        (1.0, 3, weak),
    ]

    selected = remerge_order_scored_candidates(
        scored,
        class_members={stem("pottery"), stem("painting")},
        stem_fn=stem,
        min_score=2.75,
        max_episodes=3,
    )

    assert [record for _, _, record in selected] == [seed, pottery, painting]
    assert all(score >= 2.75 for score, _, _ in selected)

    unsupported = remerge_order_scored_candidates(
        scored,
        class_members={stem("swimming")},
        stem_fn=stem,
        min_score=2.75,
        max_episodes=3,
    )
    assert unsupported == scored


def test_extract_predicate_values():
    from ravana.chat.remerge_integrator import extract_predicate_values

    recs = [
        {"text": "I took my family camping at the beach.", "caption": ""},
        {"text": "We went camping in the mountains last week.", "caption": ""},
        {"text": "Another camping trip in the forest.", "caption": ""},
    ]
    vals = extract_predicate_values(recs, "Where has Melanie camped?", {"camp", "camped"}, {"beach", "mountains", "forest"})
    assert vals == ["beach", "mountains", "forest"]

    recs_paint = [
        {"text": "Look at this!", "caption": "a photo of a painting of a sunset over a lake"},
        {"text": "Here is another.", "caption": "a painting of a horse on canvas"},
    ]
    pvals = extract_predicate_values(recs_paint, "What has Melanie painted?", {"paint", "painted"})
    assert "sunset" in pvals and "horse" in pvals
