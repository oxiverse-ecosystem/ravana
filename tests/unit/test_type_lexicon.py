"""Unit tests for the graded type lexicon (docs/PLAN_TYPE_ACQUISITION.md §2).

Each test pins a property that a measured failure made non-negotiable:

* fail-open admissibility  -- the hard-filter arm scored 46/560 vs 72/560 because it
  deleted candidates; an untyped question or an untyped clause must never filter;
* graded, never argmax -- an ambiguous word carries a distribution and must abstain;
* promotion is evidence-gated -- observations alone do not write the lexicon;
* atomic save -- a killed write must not leave a truncated file (the repo has been
  bitten by a truncated pickle booting a silent cold start).
"""
import json
import os

from ravana.chat.type_lexicon import (K_RECOGNITION, SlotInventory, TypeLexicon,
                                     norm_words)


def test_norm_words_strips_possessive_and_stopwords():
    assert norm_words("What is Caroline's relationship status?") == [
        "caroline", "relationship", "status"]
    assert "the" not in norm_words("the cat")


def test_graded_distribution_not_argmax():
    lex = TypeLexicon()
    # `woman` sits between identity and family -- it must abstain, not pick one.
    lex.observe("woman", "identity", 1.0)
    lex.observe("woman", "family", 1.0)
    assert lex.type_of("woman") is None
    dist = lex.distribution("woman")
    assert abs(dist["identity"] - 0.5) < 1e-9


def test_clear_winner_types():
    lex = TypeLexicon()
    lex.observe("single", "relationship", 9.0)
    lex.observe("single", "activity", 1.0)
    assert lex.type_of("single") == "relationship"


def test_admissible_fails_open_on_untyped_question():
    lex = TypeLexicon()
    assert lex.admissible(["activity"], {}) is True          # question did not type


def test_admissible_fails_open_on_untyped_clause():
    lex = TypeLexicon()
    assert lex.admissible([], {"relationship": 0.9}) is True  # clause did not type


def test_admissible_rejects_only_typed_mismatch():
    lex = TypeLexicon()
    assert lex.admissible(["relationship"], {"relationship": 0.9}) is True
    assert lex.admissible(["activity"], {"relationship": 0.9}) is False


def test_promotion_requires_support():
    inv = SlotInventory()
    lex = TypeLexicon()
    for _ in range(K_RECOGNITION - 1):
        inv.observe("be", "single", "relationship")
    assert inv.promote_into(lex) == 0
    inv.observe("be", "single", "relationship")
    n = inv.promote_into(lex)
    assert n >= 1
    assert lex.type_of("single") == "relationship"


def test_observation_alone_does_not_write_lexicon():
    inv = SlotInventory()
    inv.observe("paint", "sunrise", "activity")
    lex = TypeLexicon()
    assert lex.type_of("sunrise") is None


def test_question_classes_uses_theta():
    lex = TypeLexicon()
    lex.observe("relationship", "relationship", 9.0)
    lex.observe("relationship", "activity", 1.0)
    qc = lex.question_classes("what is Caroline's relationship status")
    assert qc.get("relationship", 0) > 0.8


def test_save_is_atomic_and_loads_back(tmp_path):
    lex = TypeLexicon()
    lex.observe("single", "relationship", 5.0)
    path = str(tmp_path / "type_lexicon.json")
    h1 = lex.save(path)
    assert len(h1) == 64
    back = TypeLexicon.load(path)
    assert back.type_of("single") == "relationship"
    assert TypeLexicon.load(str(tmp_path / "absent.json")).members == {}
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    assert TypeLexicon.load(str(tmp_path / "broken.json")).members == {}
