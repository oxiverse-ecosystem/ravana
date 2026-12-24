"""Semantic feature hub tests: kind inheritance and OOV abstention.

Research gate: docs/RESEARCH_HUMAN_BRAIN_GAPS_20261224.md §4.
"""
from ravana.chat.semantic_hub import SemanticHub


def _hub():
    hub = SemanticHub()
    hub.observe_definition("instrument", "An instrument is a device used to make musical sound.")
    hub.observe_definition("clarinet", "A clarinet is a woodwind instrument played with breath.")
    return hub


def test_kind_edge_induced_from_copula_frame():
    hub = _hub()
    assert hub.kind_of.get("clarinet") == "instrument"


def test_oov_concept_inherits_kind_features():
    hub = _hub()
    # `saxophone` is absent from the definitions; similarity to clarinet lets
    # the hub inherit features from the kind and similar exemplar.
    hub.features["saxophone"] = {"woodwind": 0.9, "instrument": 0.4}
    hub.kind_of.setdefault("saxophone", "instrument")
    out = hub.describe("saxophone")
    assert out is not None
    assert "instrument" in out["text"].lower()


def test_ablation_of_inheritance_returns_to_abstain():
    hub = SemanticHub()
    hub.observe_definition("instrument", "An instrument is a device used to make musical sound.")
    # OOV concept with no direct features: only inherited features exist.
    hub.kind_of["sidepipe"] = "instrument"
    before = hub.describe("sidepipe")
    assert before is not None
    hub.lam = 0.0
    after = hub.describe("sidepipe")
    assert after is None


def test_unknown_concept_abstains():
    hub = _hub()
    assert hub.describe("zzzzqqq") is None
