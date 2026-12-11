"""Coreference must abstain rather than guess.

Measured basis: nearest-antecedent heuristic coreference reaches ~0.58-0.61 CoNLL
F1 (Garcia & Gamallo 2014) — about one link in three is wrong — while abstaining
rules exceed 90% precision. A wrong attribution is stored permanently; a missing
fact costs recall, not truth. These tests pin the abstention.
"""
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]
for p in (PROJ, PROJ / "ravana" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pytest  # noqa: E402

from ravana.language.page_ingest import _nlp, extract_triples  # noqa: E402

# These tests need the dependency parser. CI does not install the spaCy model, and
# without this guard they FAIL with an empty list — a missing dependency presented
# as a broken feature. Skip loudly instead.
if _nlp() is None:
    pytest.skip("spaCy model not available; page extraction is disabled here",
                allow_module_level=True)


def subjects(text):
    return [t["subject"] for t in extract_triples(text)]


def test_resolves_unambiguous_pronoun():
    got = extract_triples("Ravana was a scholar of great learning. He mastered the Vedas.")
    assert any(t["subject"] == "ravana" and t["relation"] == "master" for t in got), got


def test_abstains_when_two_candidates():
    # Two nominal subjects in the previous sentence: "He" could be either.
    got = extract_triples("Ravana and Rama fought for years. He mastered the Vedas.")
    assert not any(t["subject"] in ("ravana", "rama") and t["relation"] == "master"
                   for t in got), got


def test_abstains_withno_antecedent():
    # Nothing to attach to: the fact must not be stored as "he".
    got = extract_triples("He mastered the Vedas.")
    assert all(t["subject"] != "he" for t in got), got


def test_plural_pronoun_needs_plural_antecedent():
    got = extract_triples("Obsidian is a rock. They fracture easily.")
    assert all(t["subject"] != "they" for t in got), got


def test_resolution_does_not_invent_entities():
    got = extract_triples("The city of Lanka stood on a hill. It covered the summit.")
    subs = {t["subject"] for t in got}
    assert "it" not in subs
    assert "city of lanka" in subs
