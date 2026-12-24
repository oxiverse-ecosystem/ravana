"""Discourse-grounded participant recall mechanisms (2026-12-20).

Each test names the computation from docs/RESEARCH_DISCOURSE_RECALL_20261220.md.
"""
from ravana.chat.dialogue_focus import DialogueFocus
from ravana.chat.participant_recall import ParticipantRecall, _is_pure_question


def test_speaker_transcript_lines_are_not_rewritten_by_focus():
    f = DialogueFocus()
    line = "Caroline: my family's been great - their love keeps me going."
    assert f.resolve(line) == line


def test_plural_pronoun_is_not_bound_to_singular_focus_entity():
    f = DialogueFocus()
    f.entity = "biscuit"
    assert f.resolve("they went home") == "they went home"


def test_pure_question_vs_declarative_tag_question():
    assert _is_pure_question("What did Caroline research?") is True
    # Interrogativity is per clause, not per whole-turn '?': declarative
    # clauses with tag questions remain episodic records.
    assert _is_pure_question(
        "Sunflowers mean warmth and happiness, right? While roses stand for "
        "love and beauty?"
    ) is False
    assert _is_pure_question("I love sunflowers. What do you think?") is False


def test_qud_context_bridges_prompt_to_anaphoric_answer():
    idx = ParticipantRecall()
    idx.add_turn("Melanie", "Any fun plans for the summer?")
    idx.add_turn("Caroline", "Researching adoption agencies — it's been a dream "
                             "to have a family.")
    ans = idx.answer("What are Caroline's plans for the summer?")
    assert ans and "adoption" in ans.lower()


def test_declarative_tag_question_is_searchable():
    idx = ParticipantRecall()
    idx.add_turn(
        "Melanie",
        "Sunflowers mean warmth and happiness, right? While roses stand for "
        "love and beauty?",
    )
    ans = idx.answer("What do Melanie's sunflowers mean?")
    assert ans and "warmth" in ans.lower()


def test_participant_name_is_not_topic_evidence():
    idx = ParticipantRecall()
    idx.add_turn("Melanie", "That book cover is pretty.")
    idx.add_turn("Caroline", "I recommended Becoming Nicole to Melanie.")
    ans = idx.answer("What book did Caroline recommend to Melanie?")
    assert ans and "Becoming Nicole" in ans


def test_possessive_appositive_bridge_resolves_location():
    idx = ParticipantRecall()
    idx.add_turn("Caroline", "I moved from my home country, Sweden, four years ago.")
    assert idx.entity_attrs["caroline"]["home country"] == "Sweden"
    assert idx.answer("Where did Caroline move from?") == "Sweden"


import pytest
from ravana.chat.participant_recall import ParticipantRecall, _HAS_WN


@pytest.mark.skipif(not _HAS_WN, reason="WordNet corpus unavailable")
def test_contrastive_exclusion_skips_excluded_record():
    idx = ParticipantRecall()
    idx.add_turn("Melanie", "Creative project: pottery together with kids.")
    idx.add_turn("Melanie", "Creative project: painting together with kids.")
    ans = idx.answer("What creative project do Mel and her kids do together "
                     "besides pottery?")
    assert ans and "painting" in ans.lower() and "pottery" not in ans.lower()


def test_hypothetical_projection_uses_semantic_expansion():
    idx = ParticipantRecall()
    idx.add_turn("Melanie", "I'm a fan of classical music like Bach and Mozart.")
    ans = idx.simulate_hypothetical(
        "Would Melanie likely enjoy the song 'The Four Seasons' by Vivaldi?"
    )
    assert ans and ans.lower().startswith("likely no")
