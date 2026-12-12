"""Operator induction: shapes must be induced from traces, not assumed.

Each test pins a defect found while measuring (P49):
  * '<unset>' is a string sentinel, so an `is None` test double-counted initialisation
  * 1 -> 3 in a sum loop is "+2", not "x3"; only powers of two are called multiply
"""
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]
for p in (PROJ, PROJ / "ravana" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ravana.language.operator_induction import classify, coverage, induce  # noqa: E402


def test_unset_sentinel_is_initialisation_not_reassignment():
    out = classify({}, {"total": "'<unset>'"})
    assert out and out[0][1] == "init"


def test_increment_is_recognised():
    assert ("c", "inc", "inc_1") in classify({"c": "3"}, {"c": "4"})


def test_doubling_is_multiply():
    assert ("x", "mul_const", "mul_2") in classify({"x": "3"}, {"x": "6"})


def test_tripling_is_not_called_multiply():
    # 1 -> 3 in a sum loop is adding x=2; ratio alone cannot decide, so only 2x counts
    kinds = [k for _, k, _ in classify({"total": "1"}, {"total": "3"})]
    assert "mul_const" not in kinds
    assert "add_const" in kinds


def test_recurring_shape_needs_two_snippets():
    traces = {
        "a": [{"pre": {"v": "1"}, "post": {"v": "2"}}],
        "b": [{"pre": {"v": "5"}, "post": {"v": "6"}}],
        "c": [{"pre": {"v": "1"}, "post": {"v": "9"}}],
    }
    ops = induce(traces, min_snippets=2)
    assert "inc:inc_1" in ops
    assert len(ops["inc:inc_1"]["support_snippets"]) == 2
    assert "add_const:add_8" not in ops          # only one snippet supports it


def test_coverage_reports_what_it_cannot_explain():
    traces = {"a": [{"pre": {"v": "1"}, "post": {"v": "9"}}]}
    cov = coverage(traces, {})
    assert cov["rate"] == 0.0
    assert cov["unexplained"]
