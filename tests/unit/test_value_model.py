"""Constructed value model tests (no GloVe required).

Research gate: docs/RESEARCH_HUMAN_BRAIN_GAPS_20261224.md §2.
"""
from ravana.chat.value_model import ConstructedValueModel


def test_value_model_predicts_without_glove():
    vm = ConstructedValueModel()
    vm.observe_evidence("privacy", "protect", 1.0)
    vm.observe_feedback("privacy", 1.0)
    vm.observe_feedback("surveillance", -1.0)
    p = vm.predict("privacy")
    assert p["value"] > 0.5
    assert p["direction"] == 1


def test_evidence_control_flips_computed_sign():
    vm = ConstructedValueModel()
    vm.observe_feedback("topicx", 1.0)
    before = vm.predict("topicx")["direction"]
    vm.observe_evidence("topicx", "harm", -1.0)
    vm.observe_feedback("topicx", -1.0)
    after = vm.predict("topicx")["direction"]
    assert before == 1 and after == -1


def test_feedback_updates_weights_and_bias():
    vm = ConstructedValueModel()
    vm.observe_feedback("newconcept", 1.0)
    w1 = dict(vm.weights)
    vm.observe_feedback("newconcept", 1.0)
    assert vm.weights != w1
    assert vm.bias > 0


def test_similar_concepts_share_learned_feature_weight():
    vm = ConstructedValueModel()
    vm._resource_features["cats"] = {"pet": 1.0, "animal": 1.0}
    vm._resource_features["dogs"] = {"pet": 1.0, "animal": 1.0}
    vm.observe_feedback("cats", 1.0)
    # The shared attribute weight transfers to the held-out related concept.
    p = vm.predict("dogs")
    assert p["value"] > 0.5
