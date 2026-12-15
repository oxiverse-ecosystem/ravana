"""Extraction must survive contact with real sentences, not just copulas.

Phase 6a. Measured before this work: 22/60. Every closed-class relation except
possession was at 0%, and 18 sentences returned NOTHING at all -- including
"Osmium is a transition metal", which is the commonest sentence shape in any
encyclopedia. The failures were mechanical, not semantic:

  * there was no copula rule at all ("X is a Y" was not a recognised shape)
  * any sentence opening with "A"/"An"/"The" was refused as an invalid subject
  * the auxiliary leaked into the subject ("basalt is", "is found")
  * passive spellings were stored as new relations (grows_on, formed_from)
  * the verb had to sit in slot 1 ("The heart pumps blood" -> nothing)
  * a preposition could be chosen as the predicate ("is found | near | poles")

This file pins the score so a future change cannot quietly re-break them.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))

from extraction_score import GOLD, score  # noqa: E402

#: Floor, not a target. The set is met in full; the margin exists so a
#: refactor has room, not so a relation can rot.
FLOOR = 57


def test_extraction_gold_floor():
    rows = score()
    passed = [r for r in rows if r["pass"]]
    failed = [(r["sentence"], r["expected"], r["got"]) for r in rows if not r["pass"]]
    assert len(passed) >= FLOOR, (
        f"{len(passed)}/{len(rows)} (floor {FLOOR}); failures: {failed}"
    )


def test_no_gold_sentence_returns_nothing():
    """A shape the extractor cannot parse is a silent hole in learning."""
    rows = score()
    empty = [r["sentence"] for r in rows if not r["got"]]
    assert not empty, f"these sentences produced no proposition at all: {empty}"


def test_identity_never_returns_a_phrase_with_the_auxiliary():
    """'Basalt is formed from lava' must not store the subject 'basalt is'."""
    from ravana.language.learned_props import extract_sentence
    for sent in ("Basalt is formed from lava.",
                 "Tundra is found near the poles."):
        for subj, _rel, _tgt in extract_sentence(sent):
            assert not subj.lower().endswith((" is", " are", " was", " were")), \
                f"{sent!r} -> subject {subj!r}"


def test_a_preposition_is_never_the_predicate():
    from ravana.language.learned_props import extract_sentence
    got = extract_sentence("Tundra is found near the poles.")
    assert got, "nothing extracted"
    assert got[0][1] == "located_in", got
    assert "poles" in got[0][2], got
