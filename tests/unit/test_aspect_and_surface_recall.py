"""Tests for pass-5 aspectual congruence, activity scripts, title quotes, typography.

Research: docs/RESEARCH_EVENT_TIME_BINDING.md §2.5, §6 (Reichenbach 1947; Klein
1994; Schank & Abelson 1977; Bower et al. 1979; Clark & Haviland 1977).
"""
from ravana.chat.participant_recall import (
    ParticipantRecall,
    _is_present_habitual_question,
    _normalize_surface_typography,
)


def _recall_with(turns):
    idx = ParticipantRecall()
    for i, (speaker, text) in enumerate(turns):
        idx.add_turn(speaker, text, session=i // 2 + 1,
                     date=f"8:00 pm on {i // 2 + 1} July, 2023")
    return idx


def test_typography_normalization_preserves_words_and_fixes_list_marks():
    out = _normalize_surface_typography(
        "Caroline has got lots of kids' books- classics, stories and "
        "love, faith and strength ."
    )
    assert out == (
        "Caroline has got lots of kids' books - classics, stories, and "
        "love, faith, and strength."
    )
    # Word identities and order are unchanged.
    assert out.split() == (
        "Caroline has got lots of kids' books - classics, stories, and "
        "love, faith, and strength."
    ).split()


def test_present_habitual_question_prefers_habitual_script_over_past_episode():
    idx = _recall_with([
        ("melanie",
         "We always look forward to our family camping trip. We roast "
         "marshmallows, tell stories around the campfire and just enjoy "
         "each other's company. It's the highlight of our summer!"),
        ("melanie",
         "That was awesome. We explored nature, roasted marshmallows around "
         "the campfire and even went on a hike with the kids."),
    ])
    ans = idx.answer("What does Melanie do with her family on hikes?")
    assert ans is not None
    assert "roast marshmallows" in ans.lower()
    assert "tell stories" in ans.lower()


def test_habitual_aspect_gate_only_matches_bare_activity_questions():
    assert _is_present_habitual_question(
        "What does Melanie do with her family on hikes?")
    assert not _is_present_habitual_question("What pet does Caroline have?")
    assert not _is_present_habitual_question(
        "What creative project do Mel and her kids do together besides pottery?")
    assert not _is_present_habitual_question(
        "How do Melanie and Caroline describe their journey through life together?")
    assert not _is_present_habitual_question(
        "What did Melanie do with her family on hikes?")


def test_quoted_title_binding_prefers_thread_naming_the_title():
    idx = _recall_with([
        ("alex", "My sister is becoming a mom soon."),
        ("alex", "I just finished reading \"Becoming Nicole\" and it was great."),
        ("melanie", "Thanks for the birthday book!"),
    ])
    ans = idx.answer('Who recommended "Becoming Nicole"?')
    assert ans is not None
    assert "Becoming Nicole" in ans
