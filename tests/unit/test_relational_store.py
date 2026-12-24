"""Relational slot store, multi-hop and adaptive set tests.

Research gate: docs/RESEARCH_HUMAN_BRAIN_GAPS_20261224.md §1.
"""
from ravana.chat.relational_store import RelationalStore


def _store():
    st = RelationalStore()
    st.observe_text("melanie", "I play clarinet and I also play violin.")
    st.observe_text("melanie", "My pet is a dog.")
    st.observe_text("melanie", "My pet is a cat.")
    return st


def test_multi_valued_slot_returns_all_values():
    st = _store()
    recs = [r for r in st.records if r["owner"] == "melanie" and r["relation"] in ("play", "pet")]
    vals = {r["relation"]: {x["value"].lower() for x in recs if x["relation"] == r["relation"]}
            for r in recs}
    assert {"clarinet", "violin"} <= vals.get("play", set())
    assert {"dog", "cat"} <= vals.get("pet", set())


def test_query_by_relation_frame_returns_multi_value_set():
    st = _store()
    out = st.query("What instruments does Melanie play?", owner="melanie", set_query=True)
    assert out is not None
    low = out["answer"].lower()
    assert "clarinet" in low and "violin" in low


def test_relation_frame_beats_topically_similar_distractor():
    st = RelationalStore()
    st.observe_triple("melanie", "play", "clarinet")
    st.observe_triple("melanie", "bought", "clarinet case")
    out = st.query("What does Melanie play?", owner="melanie")
    assert out is not None
    assert out["answer"].lower() == "clarinet"
    assert out["record"]["relation"] == "play"


def test_transitive_multi_hop_retrieval():
    st = RelationalStore()
    st.observe_triple("alice", "knows", "bob")
    st.observe_triple("bob", "plays", "harp")
    out = st.query("What instrument does Alice play?", owner="alice")
    assert out is not None
    assert out["value"].lower() == "harp"
    assert out["multi_hop"] is True
    assert [p["relation"] for p in out["path"]] == ["know", "play"]


def test_abstains_without_relation_support():
    st = RelationalStore()
    st.observe_triple("alice", "owns", "harp")
    assert st.query("What colour is the weather?", owner="alice") is None


def test_set_enumeration_has_no_fixed_three_cap():
    st = RelationalStore()
    for v in ("flute", "oboe", "harp", "clarinet", "violin"):
        st.observe_triple("melanie", "play", v)
    out = st.query("What instruments does Melanie play?", owner="melanie", set_query=True)
    assert out is not None
    got = [v["value"].lower() for v in out["values"]]
    assert set(got) == {"flute", "oboe", "harp", "clarinet", "violin"}
    single = RelationalStore()
    single.observe_triple("melanie", "play", "clarinet")
    out1 = single.query("What instruments does Melanie play?", owner="melanie", set_query=True)
    assert len(out1["values"]) == 1


def test_learned_threshold_updates_from_feedback():
    st = RelationalStore()
    start = st.tau_accept
    st.update_accept(0.8, True)
    assert st.tau_accept != start
    st.update_accept(0.3, False)
    assert 0.3 < st.tau_accept < 0.8
