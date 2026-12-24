"""Consolidation pass tests: merges, provenance and conflict resolution.

Research gate: docs/RESEARCH_HUMAN_BRAIN_GAPS_20261224.md §5.
"""
from ravana.chat.consolidation import consolidate, merge_slots
from ravana.chat.relational_store import RelationalStore


def test_merge_dedupes_sums_support_and_keeps_values():
    st = RelationalStore()
    st.observe_triple("melanie", "pet", "cat", session=1, source_turn=1, confidence=0.5)
    st.observe_triple("melanie", "pet", "cat", session=2, source_turn=3, confidence=0.7)
    st.observe_triple("melanie", "pet", "dog", session=2, source_turn=4, confidence=0.6)
    # Inject a duplicate row to exercise the merge path itself.
    st.records.append(dict(st.records[0]))
    rep = merge_slots(st)
    assert rep["merged_duplicates"] == 1
    assert {r["value"].lower() for r in st.records} == {"cat", "dog"}
    cat = [r for r in st.records if r["value"].lower() == "cat"][0]
    assert cat["support"] >= 2 and cat["confidence"] >= 0.7


def test_subsumed_value_suppressed_but_provenance_kept():
    st = RelationalStore()
    st.observe_triple("melanie", "read", "Charlotte's Web", source_turn=2)
    st.observe_triple("melanie", "read", "Web", source_turn=5)
    rep = merge_slots(st)
    assert rep["subsumed"] == 1
    vals = [r["value"] for r in st.records]
    assert vals == ["Charlotte's Web"]
    assert any(x["value"] == "Web" for x in st.records[0].get("superseded", []))


def test_same_date_conflict_keeps_higher_confidence_with_provenance():
    st = RelationalStore()
    st.observe_triple("melanie", "live", "sweden", date="June 2023", session=1,
                      source_turn=1, confidence=0.5)
    st.observe_triple("melanie", "live", "norway", date="June 2023", session=2,
                      source_turn=9, confidence=0.8)
    rep = merge_slots(st)
    assert rep["conflicts_resolved"] == 1
    assert st.records[0]["value"] == "norway"
    assert any(x["value"] == "sweden" for x in st.records[0].get("superseded", []))


def test_consolidate_runs_all_stores():
    st = RelationalStore()
    st.observe_triple("melanie", "pet", "cat")
    from ravana.chat.value_model import ConstructedValueModel
    from ravana.chat.causal_graph import CausalGraph
    from ravana.chat.semantic_hub import SemanticHub
    rep = consolidate(st, ConstructedValueModel(), CausalGraph(), SemanticHub(),
                      turns=["Melanie has a cat."])
    assert set(rep) == {"slots", "value_model", "causal", "semantic_hub"}
