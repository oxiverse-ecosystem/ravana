"""Refusal is part of the answer, and the DSL is the ceiling.

From the probe: 8/10 tasks solved, 0 programs outside the 18-program space, 2
refused — one because the task was outside the DSL, one because the training
examples did not determine the program. These tests pin the refusal paths, because
they are what keep the system from confidently writing the wrong function.
"""
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]
for p in (PROJ, PROJ / "ravana" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ravana.language.pbe import (  # noqa: E402
    compile_program, describe, space, synthesize, to_source)


def test_solves_a_simple_spec():
    pid = synthesize([([1, 2, 3], 6)], ([4, 5], 9))
    assert pid is not None
    assert compile_program(pid)([1, 2, 3]) == 6


def test_solves_composition():
    pid = synthesize([([1, 2, 3, 4], 20)], ([2, 4], 20))
    assert pid is not None
    assert compile_program(pid)([2, 4, 6]) == 56  # squares of evens


def test_refuses_outside_the_dsl():
    # product is not a primitive; nothing in 12 programs computes 24 from [2,3,4]
    assert synthesize([([2, 3, 4], 24)], ([2, 5], 10)) is None


def test_refuses_when_examples_are_underdetermined():
    # No held-out example: several programs fit, so guessing one would be a lie.
    assert synthesize([([1, 2, 3], 3)]) is None


def test_held_out_separates_candidates():
    train = [([1, 2, 3], 3)]
    pid = synthesize(train, ([5], 1))
    assert pid is not None


def test_space_is_bounded_and_never_exceeded():
    # 3 filter options (none/evens/pos) x 2 maps x 3 aggregates = 18. The docstring
    # said 12 when this test was written; the enumeration was right and the claim
    # was wrong, so the CLAIM is what changed.
    assert len(space()) == 18
    pid = synthesize([([1, 2, 3], 6)], ([4, 5], 9))
    assert pid in space()


def test_to_source_matches_behaviour():
    pid = synthesize([([1, 2, 3, 4], 20)], ([2, 4], 20))
    src = to_source(pid)
    ns = {}
    exec(src, ns)
    assert ns["f"]([2, 4, 6]) == compile_program(pid)([2, 4, 6])
    assert "def f(xs)" in src


def test_describe_is_readable():
    pid = synthesize([([1, 2, 3, 4], 20)], ([2, 4], 20))
    assert "even" in describe(pid).lower()
