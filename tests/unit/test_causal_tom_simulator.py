"""Unit tests for causal counterfactual, SMF/ToM attribution, and sense disambiguation."""
from __future__ import annotations

from ravana.chat.causal_tom_simulator import (
    agentive_attribution_weight,
    contextual_sense_attenuation,
    extract_counterfactual_antecedent,
    should_invert_counterfactual,
)
from ravana.chat.participant_recall import stem, toks


def test_counterfactual_antecedent_and_causal_inversion():
    q = "Would Caroline still pursue counseling if she hadn't attended the LGBTQ support group?"
    ant = extract_counterfactual_antecedent(q)
    assert ant is not None
    assert "lgbtq" in ant.lower() or "support" in ant.lower()

    ev_dependent = "Attending the LGBTQ support group inspired me to pursue counseling."
    invert, dep = should_invert_counterfactual(q, ev_dependent, toks, stem)
    assert invert is True
    assert dep >= 0.25

    ev_independent = "I like painting landscapes on sunny weekends."
    invert2, _ = should_invert_counterfactual(q, ev_independent, toks, stem)
    assert invert2 is False


def test_smf_tom_distinguishes_self_ascription_from_third_person_praise():
    q_stems = {stem(w) for w in ("lgbtq", "community", "member")}
    praise = "Wow, Caroline, you are so brave for speaking up for the LGBTQ community!"
    w_praise = agentive_attribution_weight(
        praise, "melanie", ["caroline", "melanie"], q_stems, toks, stem
    )
    assert w_praise < 0.5

    self_report = "I am proud to be part of the LGBTQ community."
    w_self = agentive_attribution_weight(
        self_report, "caroline", ["caroline", "melanie"], q_stems, toks, stem
    )
    assert w_self == 1.0


def test_contextual_sense_disambiguation_attenuates_polysemous_collision():
    q_stems = {stem(w) for w in ("fields", "pursue", "education")}
    q_exp = {stem(w) for w in ("academic", "study", "degree", "counseling", "career")}

    horseback = {stem(w) for w in ("horseback", "riding", "through", "fields", "sunset")}
    assert contextual_sense_attenuation(horseback, q_stems, q_exp) < 0.5

    counseling = {stem(w) for w in ("fields", "counseling", "degree", "study")}
    assert contextual_sense_attenuation(counseling, q_stems, q_exp) == 1.0



def test_interrogative_and_object_np_theta_binding():
    w_q = agentive_attribution_weight(
        "Any other exciting LGBTQ advocacy stuff coming up?",
        owner="melanie",
        other_speakers={"caroline", "melanie"},
        query_stems={stem("lgbtq"), stem("community")},
        toks_fn=toks,
        stem_fn=stem,
    )
    assert w_q <= 0.15

    w_obj = agentive_attribution_weight(
        "I ran into a group of religious conservatives who said something that upset me.",
        owner="caroline",
        other_speakers={"caroline", "melanie"},
        query_stems={stem("religious")},
        toks_fn=toks,
        stem_fn=stem,
    )
    assert w_obj <= 0.30


import pytest
from ravana.chat.participant_recall import _HAS_WN


@pytest.mark.skipif(not _HAS_WN, reason="WordNet corpus unavailable")
def test_somatic_prospective_and_ally_checks():
    from ravana.chat.causal_tom_simulator import (
        check_somatic_inhibition,
        is_ally_not_member,
        prospective_goal_conflict,
    )

    recs = [
        {"session": 1, "tk": ["roadtrip", "son", "accident", "scary"], "text": "That roadtrip was scary when my son got into an accident."},
        {"session": 2, "tk": ["passed", "adoption", "agency", "interviews"], "text": "I passed the adoption agency interviews last Friday!"},
    ]
    som = check_somatic_inhibition(
        "Would Melanie go on another roadtrip soon?",
        recs,
        {stem("roadtrip")},
        toks,
        stem,
    )
    assert som is not None and "accident" in som.lower()

    goal = prospective_goal_conflict(
        "Would Caroline want to move back to her home country soon?",
        recs,
    )
    assert goal is not None and "adoption" in goal.lower()

    assert is_ally_not_member(
        "Would Melanie be considered a member of the LGBTQ community?",
        "It's great to see the love and support for the LGBTQ+ community.",
    ) is True


@pytest.mark.skipif(not _HAS_WN, reason="WordNet corpus unavailable")
def test_induce_bipolar_stance():
    from ravana.chat.causal_tom_simulator import induce_bipolar_stance

    recs = [
        {
            "session": 1,
            "text": "I ran into a group of religious conservatives who said something that really upset me.",
        }
    ]
    # Simple orthogonal vector mock where political <-> conservatives > 0.35
    def _mock_vec(w):
        if w in ("political", "conservatives", "conservative"):
            return [1.0, 0.0]
        if w == "caroline":
            return None
        return [0.0, 1.0]

    ans = induce_bipolar_stance(
        "What would Caroline's political leaning likely be?",
        recs,
        toks,
        stem,
        _mock_vec,
    )
    assert ans is not None and ans.lower() == "liberal"
