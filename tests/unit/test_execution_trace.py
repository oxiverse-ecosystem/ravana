"""Execution traces must describe what code DID, including the last write.

The regression these tests exist for: a `line` event fires before the line runs,
so a tracer that only records line events misses the final assignment entirely.
`q = n / d` as the last line recorded q as unset (measured 8/10 on the probe
instead of 10/10).
"""
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]
for p in (PROJ, PROJ / "ravana" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ravana.language.execution_trace import ExecutionTracer, record, verbalise  # noqa: E402


def test_final_assignment_is_observed():
    src = "n = 10\nd = 2\nq = n / d\n"
    tr = record(src, "q")
    assert tr["values"][-1] == "5.0", tr
    assert tr["error"] is None


def test_last_write_wins_over_recursion_of_previous_value():
    src = "a = 1\nb = 2\nt = a\na = b\nb = t\n"
    assert record(src, "b")["values"][-1] == "1"


def test_loop_intermediates_are_kept():
    src = "total = 0\nfor x in [1, 2, 3, 4]:\n    total = total + x\n"
    tr = record(src, "total")
    assert tr["values"] == ["0", "1", "3", "6", "10"], tr["values"]


def test_error_yields_usable_trace_not_crash():
    tr = record("a = 1\nb = 0\nc = a / b\n", "c")
    assert tr["error"] and "ZeroDivision" in tr["error"]
    said = verbalise("a = 1\nb = 0\nc = a / b\n", "c", tr)
    assert "break" in said or "breaks" in said


def test_verbalise_names_state_not_source():
    # The sum is 10 and 10 appears nowhere in the source — that is the whole
    # point of the mechanism. The first version of this test used a snippet whose
    # answer ("9") WAS a literal in the source, so it could never have tested
    # the claim it was named after.
    src = "total = 0\nfor x in [1, 2, 3, 4]:\n    total = total + x\n"
    said = ExecutionTracer().explain(src, "total")
    assert "10" in said and "total" in said
    assert "10" not in src


def test_targets_hint():
    names = ExecutionTracer.targets("total = 0\nfor x in [1]:\n    total = total + x\n")
    assert "total" in names and "x" in names
