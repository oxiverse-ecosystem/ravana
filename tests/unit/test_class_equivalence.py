from pathlib import Path
import sys

PROJ = Path(__file__).resolve().parents[2]
for p in (PROJ, PROJ / "ravana" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ravana.language.class_equivalence import heads_equivalent  # noqa: E402
from ravana.language.learning_pipeline import LearningPipeline  # noqa: E402
from ravana.language.memory_tiers import Fact, TwoTierMemory  # noqa: E402


def _is_a(memory, subject, target):
    fact = Fact(subject, "is_a", target, 0.9, {}, ["test"], 1, 1)
    memory.semantic[(subject, "is_a", target)] = fact


def test_regular_plural_forms_collapse_without_a_store_path():
    equivalent, reason = heads_equivalent("metals", "metal", TwoTierMemory())
    assert equivalent
    assert reason == "normalized_head"
    assert heads_equivalent("elements", "element", TwoTierMemory())[0]


def test_heads_reach_a_common_hypernym():
    memory = TwoTierMemory()
    _is_a(memory, "metal", "material")
    _is_a(memory, "chemical element", "material")

    equivalent, reason = heads_equivalent("metal", "chemical element", memory)

    assert equivalent
    assert reason == "shared_hypernym:material"


def test_is_a_path_respects_the_k_hop_cutoff():
    memory = TwoTierMemory()
    _is_a(memory, "metal", "material")
    _is_a(memory, "material", "substance")

    assert not heads_equivalent("metal", "substance", memory, k=1)[0]
    assert heads_equivalent("metal", "substance", memory, k=2)[0]


def test_unconnected_heads_are_not_equivalent():
    equivalent, reason = heads_equivalent("metal", "chemical element", TwoTierMemory())
    assert not equivalent
    assert reason == "no_store_path"


def test_metal_and_element_require_a_stored_is_a_edge():
    memory = TwoTierMemory()
    assert not heads_equivalent("a metal", "a chemical element", memory)[0]

    _is_a(memory, "metal", "a chemical element")

    equivalent, reason = heads_equivalent("a metal", "a chemical element", memory)
    assert equivalent
    assert reason.startswith("is_a_path:")


def test_two_targets_share_a_class_only_through_a_stored_member():
    memory = TwoTierMemory()
    _is_a(memory, "gold", "a metal")
    assert not heads_equivalent("metal", "chemical element", memory)[0]
    _is_a(memory, "gold", "a chemical element")

    equivalent, reason = heads_equivalent("metal", "chemical element", memory)
    assert equivalent
    assert reason == "is_a_shared_node:gold"


def test_pipeline_uses_and_logs_store_derived_class_membership():
    pipeline = LearningPipeline()
    _is_a(pipeline.memory, "gold", "a metal")

    features = pipeline.features_for("gold", "is_a", "a chemical element",
                                     provenance="wikipedia:simple")

    assert features["cross_source"] == 1.0
    assert pipeline.equivalence_log == [{
        "subject": "gold", "relation": "is_a",
        "existing_target": "a metal", "current_target": "a chemical element",
        "existing_head": "metal", "current_head": "element",
        "existing_tier": "semantic", "existing_source": "test",
        "current_source": "wikipedia:simple", "rule": "is_a_shared_node:gold",
    }]
    assert len(pipeline.memory.semantic) == 1