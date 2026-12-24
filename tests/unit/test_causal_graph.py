"""Learned causal graph tests: chains, intervention and counterfactual.

Research gate: docs/RESEARCH_HUMAN_BRAIN_GAPS_20261224.md §3.
"""
from ravana.chat.causal_graph import CausalGraph


def _graph():
    g = CausalGraph()
    g.observe("smoke", "fire")
    g.observe("fire", "alarm")
    return g


def test_predict_and_causal_chain():
    g = _graph()
    assert g.predict("smoke")[0]["effect"] == "fire"
    chain = g.chain("smoke", "alarm")
    assert [r["effect"] for r in chain] == ["fire", "alarm"]
    ans = g.answer("why does the alarm happen?")
    assert ans is not None and ans["mode"] == "cause"


def test_intervention_cuts_incoming_and_predicts_present_outcome():
    g = _graph()
    r = g.intervene("fire", "alarm")
    assert r is not None and r["strength"] > 0.5
    # Cutting incoming edges to `fire` does not manufacture an edge from smoke.
    assert g.intervene("smoke", "alarm") is not None


def test_counterfactual_compares_simulation_and_observed():
    g = _graph()
    cf = g.counterfactual("smoke", "alarm", observed=0.0)
    assert cf is not None
    assert cf["simulated_if_cause"] > cf["observed"]
    assert cf["difference"] > 0


def test_learns_from_text_without_verb_list():
    g = CausalGraph()
    g.learn_from_text("Rain causes flooding.")
    assert g.direct("rain", "flood") > 0.5


def test_absence_weakens_edge():
    g = CausalGraph()
    g.observe("smoke", "fire", lambda_outcome=1.0)
    s1 = g.direct("smoke", "fire")
    g.observe_absence("smoke", "fire")
    assert g.direct("smoke", "fire") < s1
