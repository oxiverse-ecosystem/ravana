"""A clause definition asserts is_a on ITS OWN subject, not on the predicate.

Measured: `add('quux', 'A metasyntactic variable is a specific word or set of
words ...')` stored `('quux', 'is_a', 'specific word or set')` — the relation
was inverted. What the sentence says is that a quux IS a metasyntactic
variable; "a specific word or set" is what a metasyntactic variable is.
"""
import os
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))

from ravana.language.learned_props import LearnedProps, clause_predicate


def test_clause_definition_asserts_is_a_on_its_subject():
    lp = LearnedProps(root=tempfile.mkdtemp())
    lp.add("quux", "A metasyntactic variable is a specific word or set of words")
    assert lp.targets_for("quux", "is_a") == ["metasyntactic variable"]
    assert "specific word or set" not in lp.targets_for("quux", "is_a")


def test_plain_noun_phrase_is_untouched():
    assert clause_predicate("a domesticated descendant of the wolf") == ""
    lp = LearnedProps(root=tempfile.mkdtemp())
    lp.add("dog", "a domesticated descendant of the wolf")
    # is_a keeps the HEAD hypernym ("descendant"), because a complement is not
    # a concept and a phrase target never links to another node. The full
    # definition is preserved separately in `_definitions`.
    assert lp.targets_for("dog", "is_a") == ["domesticated descendant"]


def test_self_referential_clause_is_not_a_hypernym():
    # "Quux is a placeholder" is about quux, not a hypernym of it.
    assert clause_predicate("quux is a placeholder", "quux") == ""
    # A pronoun subject is not a hypernym either.
    assert clause_predicate("it is a placeholder", "quux") == ""
