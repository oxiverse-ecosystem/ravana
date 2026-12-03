"""Regression test: negated-pair extraction must be structural, not regex.

The old ``negated_pairs`` regex (``NEGATED_CLAIM_RE``) only matched labels
matching ``[A-Za-z][A-Za-z -]*``, so channel type labels containing ``&`` or
``,`` (e.g. ``plumbing fittings & support``, ``letters, words and symbols in
heraldry``) were silently dropped from the denied set. The arbitration
mechanism then never saw the negation, and the reader picked a label the
negative control had explicitly denied (TRA-K full-bank F5 leak, item
``tra_k_0060``).

The fix adds ``negated_pairs_from_facts``: the negated pair is the channel
fact's own (subject, object) — the same source the surface renderer uses — so
punctuation in labels cannot drop a negation.
"""
import sys
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.path.join(HERE, "..", "..", "scratch")
if SCRATCH not in sys.path:
    sys.path.insert(0, SCRATCH)

import m123_combined_runner as mcr  # noqa: E402


def test_negated_pairs_from_facts_captures_ampersand_label():
    facts = [
        {"subject": "gasket", "predicate": "is_a",
         "object": "plumbing fittings & support", "source_id": "x"},
        {"subject": "gasket", "predicate": "is_a",
         "object": "ship element", "source_id": "y"},
        {"subject": "bearing", "predicate": "is_a",
         "object": "connector", "source_id": "z"},
    ]
    pairs = mcr.negated_pairs_from_facts(facts)
    assert ("gasket", "plumbing fittings & support") in pairs
    assert ("gasket", "ship element") in pairs
    assert ("bearing", "connector") in pairs


def test_negated_pairs_from_facts_captures_comma_label():
    facts = [
        {"subject": "polygon", "predicate": "is_a",
         "object": "letters, words and symbols in heraldry", "source_id": "x"},
    ]
    pairs = mcr.negated_pairs_from_facts(facts)
    assert ("polygon", "letters, words and symbols in heraldry") in pairs


def test_negated_pairs_from_facts_skips_empty_and_non_dict():
    pairs = mcr.negated_pairs_from_facts(
        [None, {}, {"subject": "", "object": "x"}, {"subject": "a", "object": ""}])
    assert pairs == set()


def test_negated_pairs_regex_still_matches_plain_labels():
    # The regex path is kept as a fallback; plain labels must still work.
    surfaces = ["gasket is not a ship element.", "bearing is not a connector."]
    pairs = mcr.negated_pairs(surfaces)
    assert ("gasket", "ship element") in pairs
    assert ("bearing", "connector") in pairs


def test_negated_pairs_regex_misses_ampersand_but_structural_union_catches():
    # The exact F5 leak: regex alone misses the & label; the structural union
    # (as wired in the runner) catches it.
    surfaces = ["gasket is not a plumbing fittings & support."]
    facts = [{"subject": "gasket", "predicate": "is_a",
              "object": "plumbing fittings & support", "source_id": "x"}]
    regex_only = mcr.negated_pairs(surfaces)
    union = regex_only | mcr.negated_pairs_from_facts(facts)
    assert ("gasket", "plumbing fittings & support") not in regex_only
    assert ("gasket", "plumbing fittings & support") in union
