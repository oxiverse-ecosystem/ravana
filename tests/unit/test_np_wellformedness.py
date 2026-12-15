"""A target span must be a usable noun phrase, and must not be the subject.

Two measured failures, both of which every earlier guard passed:

  * "lightning static electricity electric heating electric" -- the words are
    right and the span is clipped. Fixed by NP well-formedness (bounded length,
    no finite-verb cue, no participle tail, no repeated token).
  * "Electricity ... It relates to electricity." -- appeared the moment the
    clipped span was filtered out from in front of it. Self-reference is not a
    proposition.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))

from ravana.language.proposition_composer import (  # noqa: E402
    _vacuous_target, _wellformed_np)


def test_clipped_span_is_rejected():
    assert not _wellformed_np(
        "lightning static electricity electric heating electric")


def test_participle_tail_is_rejected():
    assert not _wellformed_np("a heated")


def test_clean_noun_phrase_is_accepted():
    for t in ("a small green bird", "clouds and fog", "inorganic compound"):
        assert _wellformed_np(t), t


def test_finite_verb_cue_is_rejected():
    assert not _wellformed_np("it causes rust")


def test_vacuous_targets():
    assert _vacuous_target("similar phrases")
    assert _vacuous_target("a critical role")
    assert not _vacuous_target("a small green bird")
