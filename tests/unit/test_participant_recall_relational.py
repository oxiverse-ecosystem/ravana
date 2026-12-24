"""Integration tests: relational store is wired into ParticipantRecall.

Research gate: docs/RESEARCH_HUMAN_BRAIN_GAPS_20261224.md §1.
"""
from ravana.chat.participant_recall import ParticipantRecall


def test_add_turn_populates_multivalue_relational_slots():
    pr = ParticipantRecall()
    pr.add_turn("melanie", "I play clarinet and I also play violin.")
    vals = {r["value"].lower() for r in pr.rel_store.records
            if r["owner"] == "melanie" and r["relation"] == "play"}
    assert {"clarinet", "violin"} <= vals


def test_relational_fallback_answers_when_lexical_path_abstains():
    pr = ParticipantRecall()
    pr.add_turn("melanie", "I play clarinet.")
    # Synthetic multi-hop edge that lexical recall has no turn for.
    pr.rel_store.observe_triple("melanie", "knows", "bob")
    pr.rel_store.observe_triple("bob", "plays", "harp")
    out = pr.answer("What instrument does Melanie play?")
    assert out is not None and "harp" in out.lower()


def test_causal_graph_learns_from_ingested_turns():
    pr = ParticipantRecall()
    pr.add_turn("melanie", "Rain causes flooding.")
    assert pr.causal_graph.direct("rain", "flood") > 0.5
