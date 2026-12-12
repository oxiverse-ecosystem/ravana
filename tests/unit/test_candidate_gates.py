"""The gates encode measured failures, one test per failure class.

Every case below is a real extraction from this project's corpus, and the reason
string is asserted rather than just the boolean, so a refactor cannot silently
turn a specific rejection into a generic one.
"""
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]
for p in (PROJ, PROJ / "ravana" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ravana.language.candidate_gates import (  # noqa: E402
    apply_gates, coherence_gate, gist_gate, head_noun)

KNOWN = {"metals", "tissues", "hungary", "light", "heat", "patients", "cells",
         "compound", "process", "system", "energy", "animal", "plant", "food"}


def test_rejects_unit_as_object():
    # measured: "afghanistan is_a sq mi"
    assert gist_gate("afghanistan", "is_a", "sq mi", KNOWN) == "not_a_class"
    assert gist_gate("moon", "kind_of", "mi", KNOWN) == "not_a_class"


def test_rejects_corporate_suffix():
    # measured: "cisco is_a Inc."
    assert gist_gate("cisco", "is_a", "Inc.", KNOWN) == "not_a_class"


def test_rejects_ungrounded_head():
    # measured: "moon is_a mi" - nothing in the vocabulary grounds 'mi'
    assert gist_gate("moon", "is_a", "zorblat", KNOWN) == "ungrounded_head"


def test_rejects_clipped_tail():
    assert gist_gate("stunt", "limit_to", "use of models other", KNOWN) == "clipped_tail"


def test_rejects_overspecified_span():
    long = ("natural composite of cellulosic fibers hemicelluloses lignin and pectin "
            "with water")
    known = KNOWN | {"water", "pectin", "lignin", "hemicelluloses", "fibers",
                     "cellulosic", "composite", "natural"}
    assert gist_gate("wood", "use", long, known) == "overspecified"


def test_rejects_subject_echo():
    assert gist_gate("prey", "is_a", "prey", KNOWN | {"prey"}) == "subject_echo"


def test_accepts_a_grounded_gist():
    # "muscle is a kind of tissue" is the kind of pair that SHOULD survive
    assert gist_gate("muscle", "kind_of", "tissues", KNOWN) is None


def test_coherence_requires_a_productive_frame():
    assert coherence_gate("refer_in", "case", frame_support=1) == "unproductive_frame"
    assert coherence_gate("border", "Norway", frame_support=12) is None


def test_apply_gates_reports_the_first_reason():
    assert apply_gates("moon", "is_a", "mi", KNOWN, 50) == "not_a_class"
    assert apply_gates("muscle", "kind_of", "tissues", KNOWN, 50) is None


def test_head_noun_skips_trailing_stopwords():
    assert head_noun("light and") == "light"
    assert head_noun("oil and gas") == "gas"
