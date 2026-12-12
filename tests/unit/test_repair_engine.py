"""Repairs must be driven by the test, not by faith in the edit.

Two regressions these tests encode, both found by measurement:
  * a "bug" whose test passed before any edit (vacuous repair) inflated the
    probe from 7/16 to 11/16 until a vacuity guard was added;
  * `len(xs) - 1` was shifted in the wrong direction, so the commonest
    off-by-one could never be repaired.
"""
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]
for p in (PROJ, PROJ / "ravana" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ravana.language.repair_engine import OPS, candidates, repair, run_tests  # noqa: E402


def test_repairs_operand_order():
    r = repair("def diff(a, b):\n    return b - a", "assert diff(9, 2) == 7")
    assert r["fixed"], r
    assert r["edits"][0][0] in OPS


def test_repairs_off_by_one_in_the_correct_direction():
    code = "def total(xs):\n    t = 0\n    for i in range(len(xs) - 1):\n        t = t + xs[i]\n    return t"
    r = repair(code, "assert total([1, 2, 3]) == 6")
    assert r["fixed"], r
    assert "- 1" not in r["new_code"].split("range(")[1].split(")")[0]


def test_repairs_wrong_initial_value():
    code = "def product(xs):\n    p = 0\n    for x in xs:\n        p = p * x\n    return p"
    r = repair(code, "assert product([2, 3, 4]) == 24")
    assert r["fixed"] and r["edits"][0][0] == "init_change"


def test_already_passing_is_not_a_repair():
    # tried == 0 means nothing was changed; callers must not count it as a fix.
    r = repair("def f(a, b):\n    return a + b", "assert f(1, 2) == 3")
    assert r["fixed"] and r["tried"] == 0 and r["edits"] == []


def test_direction_flip_is_now_repairable():
    """This case WAS the documented ceiling of the five-operator vocabulary.

    `a < b` returning `a` computes a minimum; the test wants a maximum. `cmp_flip` only
    changes strictness (<= -> <), so no operator could express a DIRECTION change and this
    test asserted unrepairability. `relate_flip` (Lt<->Gt) was then induced from a held-out
    failure and repairs it. The old assertion was correct for its vocabulary and is now
    obsolete - kept as the record of that shift.
    """
    code = "def bigger(a, b):\n    if a < b:\n        return a\n    return b"
    r = repair(code, "assert bigger(3, 9) == 9")
    assert r["fixed"]
    assert "a > b" in r["new_code"]


def test_unrepairable_leaves_code_alone():
    # a missing return is a statement INSERTION; no operator in the vocabulary adds one
    code = "def double(x):\n    y = x * 2"
    r = repair(code, "assert double(4) == 8")
    assert not r["fixed"]
    assert "new_code" not in r


def test_candidate_space_is_bounded_and_named():
    cands = candidates("def f(a, b):\n    if a < b:\n        return a - b")
    assert cands, "expected candidates"
    assert all(op in OPS for op, _ in cands)


def test_oracle_rejects_failing_program():
    ok, _err = run_tests("def f():\n    return 1", "assert f() == 2")
    assert ok is False
