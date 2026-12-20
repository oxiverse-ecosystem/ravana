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
