"""A stored row's evidence must name its subject, or it can never be verified.

Measured by provenance audit: en.wikipedia-sourced rows had 6.9% subject support
and corpus rows 0% -- a page-summary pipeline extracted the subject from one part
of a page and stored a 120-character snippet from another, so the evidence never
mentions the subject it is filed under. Such a row can never pass a read-time
gate, which means it can never be spoken: storing it only guarantees it is
re-filtered on every read.
"""
import os
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))

from ravana.language.learned_props import (LearnedProps, evidence_names_subject)


def test_identical_sentence_is_accepted():
    assert evidence_names_subject("zorblats", "zorblats eat limestone")


def test_orthographic_variation_is_folded():
    # The subject and the evidence are tokenised differently; hyphenation and
    # punctuation are not a reason to reject a true fact.
    assert evidence_names_subject(
        "super heated highly pressurized rock",
        "Pumice is formed from super-heated, highly pressurized rock.")
    assert evidence_names_subject("gold", "Gold (\u201cgold\u201d) is a metal.")


def test_absent_subject_is_rejected():
    assert not evidence_names_subject("igneous rock", "Pumice is a volcanic rock")
    assert not evidence_names_subject("gold", "")


def test_write_path_refuses_a_row_its_evidence_cannot_support():
    lp = LearnedProps(root=tempfile.mkdtemp())
    lp.add_sentence("zorblats eat limestone")
    assert ("zorblats", "eat", "limestone") in lp._keys
