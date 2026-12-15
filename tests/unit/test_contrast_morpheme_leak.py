"""Opposition morphemes must not realize a neutral relation.

Measured: "what colour is a zorblat?" was realized as "zorblat is opposite to a
green bird" because the `semantic` adjective pool contains contrast morphemes
(opposite / different / against / ...). They are true for a contrastive relation
and false for every other one, so the pool is now relation-aware.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))

from ravana.language.verb_lexicon import VerbLexicon


def test_semantic_pool_excludes_opposition():
    pool = VerbLexicon._relation_pool("adjectives", "semantic")
    assert "opposite" not in pool
    assert "different" not in pool
    assert "similar" in pool          # neutral adjectives survive


def test_contrastive_relation_keeps_opposition():
    pool = VerbLexicon._relation_pool("adjectives", "contrastive")
    assert "opposite" in pool


def test_composed_phrase_for_semantic_is_never_oppositional():
    VerbLexicon._init_hebbian_priors()
    for _ in range(25):
        phrase = VerbLexicon.select_verb(
            "semantic", "zorblat", "green bird", dopamine_tone=0.9)
        assert "opposite" not in phrase.lower(), phrase
        assert "different" not in phrase.lower(), phrase


def test_composed_phrase_for_contrastive_may_be_oppositional():
    VerbLexicon._init_hebbian_priors()
    seen = set()
    for _ in range(40):
        seen.add(VerbLexicon.select_verb(
            "contrastive", "hot", "cold", dopamine_tone=0.9).lower())
    assert seen, "no phrase produced"
