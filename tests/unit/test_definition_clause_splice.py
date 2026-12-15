"""A definition that is itself a CLAUSE must not be spliced after a copula.

Measured: the web definition for "quux" is "A metasyntactic variable is a
specific word or set of words ...". Prefixing the copula produced

    "quux is A metasyntactic variable is a specific word ..."

The clause's own subject is the hypernym that `is_a` asserts, so it is the noun
phrase the sentence needs. Both realizers (the canonical helper and the
free-energy SurfaceRealizer) implement the same rule.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))

from ravana.chat.chain_walker import ChainWalkerMixin


def _render(subject, definition):
    return ChainWalkerMixin._definition_as_sentence(subject, definition)


def test_clause_definition_uses_its_own_subject():
    out = _render("quux",
                  "A metasyntactic variable is a specific word or set of words")
    assert out == "Quux is a metasyntactic variable.", out
    assert out.lower().count(" is ") == 1, out


def test_plain_noun_phrase_still_takes_the_copula():
    out = _render("dog", "a domesticated descendant of the wolf")
    assert out == "Dog is a domesticated descendant of the wolf.", out


def test_definition_that_already_names_the_subject_is_verbatim():
    out = _render("photosynthesis", "photosynthesis leads to plants")
    assert out == "Photosynthesis leads to plants.", out


def test_non_nominal_definition_is_refused():
    # Not a noun phrase and not a clause about another subject: the caller must
    # not wrap it in a fabricated copula frame.
    assert _render("quux", "rapidly without warning") is None
