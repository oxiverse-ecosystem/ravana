"""Clause generation: one proposition per clause, maximal NPs only.

Each test pins a defect that was measured in the older extractor, so a regression
reintroduces a specific known failure rather than a generic one.
"""
import sys
from pathlib import Path

import pytest

PROJ = Path(__file__).resolve().parents[2]
for p in (PROJ, PROJ / "ravana" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:                                    # CI has no spaCy model; same convention as
    import spacy                        # test_coref_abstain.py
    spacy.load("en_core_web_sm")
    _HAVE_MODEL = True
except Exception:                       # pragma: no cover
    _HAVE_MODEL = False

pytestmark = pytest.mark.skipif(
    not _HAVE_MODEL,
    reason="spaCy model not available; clause extraction is disabled here")

from ravana.language.clause_propositions import propositions  # noqa: E402


def _props(text):
    return propositions(text)


def test_measurements_are_never_emitted():
    # the 'sq mi' failure, structurally impossible now
    got = _props("Afghanistan covers 652,000 sq mi and borders Iran to the west.")
    assert not any("sq mi" in o.lower() for _, _, o in got)
    assert not any("km" == o.lower().split()[-1] for _, _, o in got if o != "-")


def test_corporate_suffix_does_not_become_a_target():
    got = _props("Cisco Systems, Inc. designs networking hardware.")
    assert not any(o.lower().strip(".") == "inc" for _, _, o in got)


def test_copula_yields_hypernym():
    got = _props("Gold is a metal.")
    assert ("Gold", "is_a", "a metal") in got


def test_relative_clause_is_not_part_of_the_noun_phrase():
    # measured defect: "a soft tissue found in most animals" as one object
    got = _props("Muscle is a soft tissue found in most animals.")
    objs = [o for _, r, o in got if r == "is_a"]
    assert objs and objs[0] == "a soft tissue"


def test_preposition_is_not_doubled_in_the_relation_name():
    # measured defect: 'find_in_in'
    got = _props("Water is found in lakes.")
    rels = [r for _, r, _ in got]
    assert all(not r.endswith("_in_in") for r in rels)


def test_pronoun_subject_is_refused_not_guessed():
    # no coreference here, so a pronoun subject must produce nothing
    assert _props("It orbits Earth.") == []


def test_yield_is_at_least_one_per_definition():
    sents = ["Gold is a metal.", "Water is found in lakes.",
             "Plants photosynthesise into food.", "Volcanoes are ruptures."]
    total = sum(len(_props(s)) for s in sents)
    assert total >= len(sents)


def test_clipped_object_is_refused():
    got = _props("The stunt limits the use of models other.")
    assert not any(o.lower().endswith("other") for _, _, o in got)
