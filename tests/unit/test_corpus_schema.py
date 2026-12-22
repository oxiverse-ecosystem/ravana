"""The corpus schema must learn association from text alone — no authored frame or value list.

These tests pin the three things that were wrong on the first build and cost a rebuild each:
  * a plural frame (`activities`) must fold to its singular, or the frame table is silently empty
  * a value introduced by an enumeration marker (`such as hiking`) must be seen, or activity lists
    never reach the table
  * PMI must be positive for association and zero for a frame the corpus never discusses — a
    default positive score would invent knowledge
"""
from __future__ import annotations

import os

from ravana.chat.corpus_schema import CorpusSchema, _fold


def _corpus() -> CorpusSchema:
    texts = [
        "Music is an art form. Instruments such as the violin and the clarinet are common.",
        "Common instruments include the trumpet. The clarinet is a woodwind instrument.",
        "Pets are animals. The dog and the cat are common pets kept at home.",
        "Activities such as hiking and painting are popular leisure activities.",
    ]
    return CorpusSchema().build(texts)


def test_plural_folds_to_singular():
    assert _fold("activities") == "activity"
    assert _fold("instruments") == "instrument"
    assert _fold("pets") == "pet"
    assert _fold("class") == "class"          # -ss is not a plural
    assert _fold("dog") == "dog"


def test_enumeration_values_are_seen():
    s = _corpus()
    # hiking appears in the corpus only after "such as"
    assert s.score("activity", "hiking") > 0.0
    assert s.score("activity", "painting") > 0.0


def test_association_is_positive_and_specific():
    s = _corpus()
    assert s.score("instrument", "clarinet") > 0.0
    assert s.score("pet", "dog") > 0.0
    # a word the corpus never puts near the frame scores zero rather than a default
    assert s.score("instrument", "hiking") == 0.0
    assert s.score("pet", "clarinet") <= s.score("instrument", "clarinet")


def test_unknown_frame_scores_zero():
    s = _corpus()
    assert s.score("quantumbiology", "dog") == 0.0
    assert s.score("", "dog") == 0.0


def test_rank_orders_by_association():
    s = _corpus()
    ranked = s.rank("instrument", ["hiking", "clarinet", "dog"], k=3)
    assert ranked[0] == "clarinet"


def test_save_load_roundtrip(tmp_path):
    s = _corpus()
    p = os.path.join(tmp_path, "schema.json")
    s.save(p)
    back = CorpusSchema.load(p)
    assert back.sentences_seen == s.sentences_seen
    assert back.score("instrument", "clarinet") == s.score("instrument", "clarinet")
    assert back.score("activity", "hiking") == s.score("activity", "hiking")


def test_missing_file_is_an_empty_schema_not_an_error(tmp_path):
    s = CorpusSchema.load(os.path.join(tmp_path, "nope.json"))
    assert s.score("instrument", "clarinet") == 0.0
    assert s.sentences_seen == 0
