"""Read-time evidence gates in the proposition composer.

Two checks decide whether a stored row may be realised:
  * the evidence must cue the RELATION (only where measured: used_for, border_to);
  * the evidence must NAME the SUBJECT in its opening, when the evidence is
    judgeable at all.

The judgeability restriction is the important half: 26% of rows have evidence
whose own subject was elided upstream ("It is 60 miles south-west of London"),
and judging those would delete true facts.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))

import pytest

from ravana.language.proposition_composer import (
    _evidence_cues_relation,
    _evidence_judgeable,
    _subject_supported,
    _target_supported,
)


@pytest.mark.parametrize("evidence,judgeable", [
    ("Gravity is the force by which a planet draws objects.", True),
    ("It is 60 miles south-west of London and 14 miles from Southampton.", False),
    ("They are used for symbolic purposes.", False),
    ("infobox: largest_city = capital", False),
    ("", False),
])
def test_judgeability(evidence, judgeable):
    assert _evidence_judgeable(evidence) is judgeable


def test_subject_must_appear_in_the_opening():
    assert _subject_supported("gravity", "Gravity is the force by which a planet draws objects.")
    assert _subject_supported("earthquakes", "An earthquake is the shaking of the Earth's surface.")
    # Captured from a different article: the sentence is about pumice.
    assert not _subject_supported(
        "igneous rock",
        "Pumice is a volcanic rock that consists of highly vesicular rough textured rock.")
    # Unjudgeable evidence must never delete a row.
    assert _subject_supported("lyon", "It is located at the confluence of the Rhône and Saône.")


def test_relation_cue_only_gates_measured_relations():
    # used_for is gated (measured 83% unsupported).
    assert _evidence_cues_relation("used_for", "A hammer is used for driving nails.")
    assert not _evidence_cues_relation("used_for", "Gravity draws objects toward a centre.")
    # made_of is NOT gated: paraphrase legitimately omits the cue word.
    assert _evidence_cues_relation("made_of", "Parachute is a device of durable nylon fabric.")


def test_target_must_occur_in_its_own_evidence():
    # Supported: the identity came from a sentence that says it.
    assert _target_supported("major political party",
                             "The Kuomintang is a major political party in the Republic of China.")
    # Unsupported: the evidence never mentions the claimed class.
    assert not _target_supported("right",
                                 "The Kuomintang is a major political party in the Republic of China.")
    assert not _target_supported("statement",
                                 "Policy is a deliberate system of guidelines to guide decisions.")


def test_target_gate_fails_open_when_evidence_cannot_be_judged():
    # No evidence -> cannot judge -> keep the row.
    assert _target_supported("anything", "")
    # Evidence at the 120-char storage cap: the target may sit past the cut.
    assert _target_supported("z", "x" * 130)
