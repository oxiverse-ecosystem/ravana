"""Identity claims need BOTH sides supported, and a hypernym must be a noun phrase.

Two measured defects, both rendering as the most confident wrong statement the
composer can make ("X is a Y"):

  1. Slot 0 (identity) checked that the EVIDENCE mentions the target but never
     that it mentions the SUBJECT, so another entity's definition became an
     identity claim about our subject: zorblat is_a "small metal tool", evidence
     "a small metal tool used for cutting rope" (a knife's definition).
  2. Clause-shaped targets were stored as hypernyms ("zorblat causes rust when
     it touches iron"), which is a sentence, not a noun phrase.

Measured on the store: 1,144 of 6,353 is_a rows (18%) have an implausible
hypernym under the noun-phrase rule.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))

from ravana.language.learned_props import plausible_hypernym


def test_clause_is_not_a_hypernym():
    assert not plausible_hypernym("zorblat causes rust when it touches iron")
    assert not plausible_hypernym("a bird that lives in caves")
    assert not plausible_hypernym("small metal tool used for cutting rope")


def test_noun_phrase_is_a_hypernym():
    assert plausible_hypernym("small green bird")
    assert plausible_hypernym("domesticated descendant")
    assert plausible_hypernym("inorganic compound")


def test_over_long_span_is_rejected():
    assert not plausible_hypernym("a very long phrase with far too many words in it")


def test_empty_target_is_rejected():
    assert not plausible_hypernym("")
    assert not plausible_hypernym("   ")
