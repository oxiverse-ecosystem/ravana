"""Unit tests for participant-scoped attribute recall.

These pin the properties the LoCoMo diagnosis depends on:

* deixis/owner scoping — a record is retrieved only for the person the question
  names (the traced defect was `what activities does Melanie partake in` being
  answered by a *Caroline* turn that merely addressed her);
* stem matching — `researching` must match the query token `research` (an
  unstemmed index scored the gold clause at 0.0);
* acknowledgement rejection — an ack introduces no referent;
* fail-closed behaviour — no participant named, or no record above the floor,
  returns None so the caller's pipeline runs unchanged.
"""
from ravana.chat.participant_recall import ParticipantRecall, ack_shaped, toks


def _idx():
    pr = ParticipantRecall()
    pr.add_turn("caroline", "Researching adoption agencies — it's been a dream to have a family.")
    pr.add_turn("melanie", "I love pottery and camping on weekends.")
    pr.add_turn("caroline", "I'm single and I moved from Sweden 4 years ago.")
    pr.add_turn("melanie", "My kids love dinosaurs and nature.")
    return pr


def test_owner_scoped_retrieval():
    pr = _idx()
    out = pr.answer("What did Caroline research?")
    assert out is not None
    assert "adoption agencies" in out.lower()


def test_stemmed_match_not_surface_match():
    # `researching` is the only surface form in the store.
    pr = _idx()
    assert pr.answer("What has Caroline researched?") is not None


def test_other_participant_does_not_answer():
    # Melanie's activity question must not be answered by Caroline's clauses.
    pr = ParticipantRecall()
    pr.add_turn("caroline", "I love painting landscapes.")
    pr.add_turn("melanie", "I enjoy pottery and camping.")
    out = pr.answer("What activities does Melanie partake in?")
    assert out is not None and "caroline" not in out.lower().split(":")[0]


def test_acknowledgement_rejected():
    assert ack_shaped("Thanks, Mel!")
    assert ack_shaped("That's great news, Caroline!")
    assert not ack_shaped("I applied to adoption agencies last Friday.")


def test_fail_closed_without_participant():
    pr = _idx()
    assert pr.answer("What is the capital of France?") is None


def test_fail_closed_on_empty_store():
    assert ParticipantRecall().answer("What did Caroline research?") is None


def test_possessive_name_does_not_survive_as_vocative():
    # `Caroline's` must tokenise to `caroline`, otherwise the owner filter leaks
    # the vocative into the query and the category-only branch never runs.
    assert "caroline" in toks("What is Caroline's relationship status?")


def test_quoted_title_not_person_name():
    from ravana.chat.participant_recall import _has_mid_proper_name

    assert not _has_mid_proper_name('I loved "Becoming Nicole" so much.')
    assert _has_mid_proper_name("Thanks, Caroline! It was Matt Patterson, he is so talented!")


def test_irregular_past_verb_forms_match_base():
    from ravana.chat.participant_recall import _predicate_forms, _word_forms

    assert "see" in _word_forms("saw")
    assert _word_forms("saw") & _predicate_forms(["see"])
    assert "make" in _word_forms("made")


def test_used_to_habitual_is_not_purpose_question():
    from ravana.chat.participant_recall import _question_asks_purpose

    assert not _question_asks_purpose("What activity did Caroline used to do with her dad?")
    assert _question_asks_purpose("What are the new shoes that Melanie got used for?")
    assert _question_asks_purpose("What did she buy the shoes for?")


def test_title_question_detection_is_semantic_not_quoted_anywhere():
    from ravana.chat.participant_recall import _question_expects_title

    assert _question_expects_title("What was Melanie's favorite book from her childhood?")
    assert _question_expects_title("What book did Caroline recommend to Melanie?")
    assert not _question_expects_title(
        "What did Mel and her kids make during the pottery workshop?")


def test_short_alternative_answer_echo_and_purpose_binding():
    pr = ParticipantRecall()
    pr.add_turn("melanie", "I just got some new shoes for my morning walks.")
    pr.add_turn("caroline", "Love that purple color! For walking or running?")
    pr.add_turn("melanie",
                "These are for running. I have been running longer since our last chat.")
    out = pr.answer("What are the new shoes that Melanie got used for?")
    assert out is not None and "running" in out.lower()


def test_qud_recurrence_prefers_reply_to_prior_question():
    pr = ParticipantRecall()
    pr.add_turn("caroline", "I struggled with mental health, and the support I got was helpful.")
    pr.add_turn("melanie", "What kind of counseling and mental health services do you want to pursue?")
    pr.add_turn("caroline",
                "I'm thinking of working with trans people, helping them accept "
                "themselves and supporting their mental health.")
    out = pr.answer(
        "What kind of counseling and mental health services is Caroline interested in pursuing?")
    assert out is not None and "trans people" in out.lower()


def test_category_words_do_not_leak_wordnet_gloss_matches(monkeypatch):
    # A category-only question is solved by category membership/triples, not
    # by WordNet gloss words of the category label. Expanding "relationship"
    # into gloss terms like "face"/"light" once let an unrelated clause win.
    import ravana.chat.participant_recall as pr_mod

    pr = ParticipantRecall()
    pr.add_turn("caroline",
                "I'm thrilled to make a family for kids who need one. "
                "It'll be tough as a single parent, but I'm up for the challenge!")
    pr.add_turn("caroline",
                "Seeing my mentee's face light up when they saw the support "
                "was the best! Such a special moment.")
    monkeypatch.setattr(pr_mod, "_wn_spread",
                        lambda w: ["face", "light"] if w in {"relationship", "status"} else [])
    out = pr.answer("What is Caroline's relationship status?")
    assert out is not None
    assert "single parent" in out.lower()
    assert "mentee" not in out.lower()


def test_manner_question_prefers_coherent_pronominal_response_chain():
    pr = ParticipantRecall()
    pr.add_turn(
        "melanie",
        "They were scared but the children were reassured and we explained "
        "their brother would be OK. They're resilient children after the accident.",
    )
    pr.FLOOR = 0.0  # Isolate clause focus from the unrelated retrieval-admission threshold.

    out = pr.answer("How did Melanie's children handle the accident?")

    assert out is not None, pr.last_evidence
    assert "scared" in out.lower()
    assert "reassured" in out.lower()


def test_manner_focus_does_not_cross_a_pronominal_center_change():
    pr = ParticipantRecall()
    pr.add_turn(
        "melanie",
        "She was scared but the children were reassured by us. They are "
        "resilient children after the accident.",
    )
    pr.FLOOR = 0.0  # Isolate clause focus from the unrelated retrieval-admission threshold.

    out = pr.answer("How did Melanie's children handle the accident?")

    assert out is not None
    assert "resilient children" in out.lower()
    assert "scared" not in out.lower()
