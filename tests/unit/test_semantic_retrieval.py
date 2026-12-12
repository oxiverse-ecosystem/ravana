"""Retrieval must be able to decline. That is what keeps it from making answers worse.

Every test here corresponds to a measured regression on the 4-page probe:
  * confidence-only ranking produced "Gold is a chemical element. It is solid."
  * an uninformative relation produced "It be under standard conditions."
  * a one-clause answer scored worse than the shipped definition
"""
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]
for p in (PROJ, PROJ / "ravana" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ravana.language.memory_tiers import Fact, TwoTierMemory  # noqa: E402
from ravana.language.semantic_retrieval import (  # noqa: E402
    answer, compose, facts_for, relation_phrase, substantive)


def _mem(*facts):
    m = TwoTierMemory()
    for subj, rel, tgt, conf in facts:
        m.semantic[(subj, rel, tgt)] = Fact(subj, rel, tgt, conf, {}, ["http://x"], 2, 1)
    return m


def test_refuses_below_the_confidence_floor():
    m = _mem(("gold", "is_a", "a metal", 0.2),
             ("gold", "use_for", "coins", 0.2))
    assert facts_for(m, "gold", min_confidence=0.55) == []
    assert answer(m, "gold") is None


def test_uninformative_relations_are_not_used():
    # "It be under standard conditions" came from this
    m = _mem(("gold", "be_under", "standard conditions", 0.99),
             ("gold", "is_a", "a metal", 0.9))
    rels = [f["relation"] for f in facts_for(m, "gold")]
    assert "be_under" not in rels


def test_declines_when_only_one_substantive_fact_exists():
    m = _mem(("gold", "is_a", "a chemical element", 0.9),
             ("gold", "has_property", "solid", 0.9))
    assert substantive(facts_for(m, "gold")) == [] or len(
        substantive(facts_for(m, "gold"))) < 2
    assert compose("gold", facts_for(m, "gold")) is None


def test_composes_when_two_substantive_facts_exist():
    m = _mem(("gold", "is_a", "a metal", 0.9),
             ("gold", "use_for", "coins", 0.9))
    text = answer(m, "gold")["answer"]
    assert "metal" in text and "coins" in text


def test_provenance_is_reported():
    m = _mem(("gold", "is_a", "a metal", 0.9),
             ("gold", "use_for", "coins", 0.9))
    assert "comes from" in answer(m, "gold")["answer"]


def test_no_double_article():
    m = _mem(("zorbite", "is_a", "a mineral", 0.9),
             ("zorbite", "use_for", "tools", 0.9))
    text = answer(m, "zorbite", with_provenance=False)["answer"]
    assert "a a " not in text


def test_relation_phrases_read_as_english():
    assert relation_phrase("use_for") == "is used for"
    assert relation_phrase("is_a") == "is a"
    assert relation_phrase("be_under") == "is under"


def test_unknown_subject_yields_nothing():
    m = _mem(("gold", "is_a", "a metal", 0.9),
             ("gold", "use_for", "coins", 0.9))
    assert answer(m, "zorblat") is None
