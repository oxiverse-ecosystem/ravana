"""Stance and warrant selection for hypothetical ("Would X ...?") questions.

Measured motivation (docs/ANALYSIS_CAT3.md): cat-3 golds are polarity + warrant ("Yes, since she
collects classic children's books"). The engine decided polarity by asking whether the question's own
words appear in the retrieved turn — the wrong test for an inference question — and returned the whole
turn as the reason, burying the warrant.
"""
from __future__ import annotations

from ravana.chat.participant_recall import _best_clause, stance_from_evidence


def test_first_person_evidence_supports_the_owner():
    assert stance_from_evidence(
        "i've got lots of kids' books - classics, stories from different cultures", "caroline") == "Yes"


def test_recentred_third_person_is_also_self_attribution():
    # stored turns are often rewritten to third person; the owner as subject is the same statement
    assert stance_from_evidence(
        "caroline has got lots of kids' books - classics", "caroline") == "Yes"


def test_second_person_about_someone_else_does_not_support_the_owner():
    # q31: Melanie praising Caroline's show does not make Melanie a member of the community
    assert stance_from_evidence(
        "can't wait to see your show - the lgbtq community needs more platforms", "melanie") == "Likely no"


def test_no_attribution_cue_defers_to_the_caller():
    assert stance_from_evidence("the parade was crowded this year", "melanie") is None


def test_best_clause_prefers_the_warrant_clause():
    turn = ("Hey Mel! Thanks. I've got lots of kids' books - classics, stories from different cultures. "
            "Talk soon!")
    clause = _best_clause(turn, ["books", "classics"])
    assert "kids' books" in clause
    assert "talk soon" not in clause.lower()


def test_best_clause_passes_through_a_single_clause():
    assert _best_clause("Likely no", ["x"]) == "Likely no"
