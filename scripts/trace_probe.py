"""P18b probe: can a trace, recorded by execution, carry what the text cannot?

The claim under test (reports/PROGRAMMING_LEARNING_RESEARCH.md §5): the meaning
of a program is a sequence of state transitions, so a system that records them
can say what code DOES, while a system that only reads the text can only say
what it looks like.

Method: run small snippets under sys.settrace, record for a target variable the
ordered sequence of (line, value) bindings, then verbalise the trace. Score by
whether the verbalisation names the correct FINAL value — a fact that is not in
the source text at all.

Bars fixed before running:
  T1  final value named correctly for the target variable  >= 8/10
  T2  the trace records at least one intermediate change for snippets that loop
      (so the answer explains the process, not just the end state)  >= 4/5 of
      loop snippets
  T3  a snippet that raises still yields a usable trace (no crash, error named)
      >= 2/2
"""
import contextlib
import io
import json
import sys
import traceback
from typing import Any, Dict, List, Optional, Tuple

SNIPPETS: List[Tuple[str, str, str]] = [
    # (title, source, target variable)
    ("sum_loop",
     "total = 0\nfor x in [1, 2, 3, 4]:\n    total = total + x\n", "total"),
    ("square_each",
     "out = []\nfor n in [1, 2, 3]:\n    out.append(n * n)\n", "out"),
    ("count_evens",
     "count = 0\nfor n in [1, 2, 4, 7, 8]:\n    if n % 2 == 0:\n        count = count + 1\n", "count"),
    ("max_scan",
     "best = 0\nfor v in [3, 9, 2]:\n    if v > best:\n        best = v\n", "best"),
    ("while_double",
     "x = 1\nwhile x < 20:\n    x = x * 2\n", "x"),
    ("swap",
     "a = 1\nb = 2\nt = a\na = b\nb = t\n", "b"),
    ("string_build",
     "s = ''\nfor ch in 'abc':\n    s = s + ch.upper()\n", "s"),
    ("divide",
     "n = 10\nd = 2\nq = n / d\n", "q"),
    ("nested",
     "total = 0\nfor i in range(3):\n    for j in range(2):\n        total = total + 1\n", "total"),
    ("empty_loop",
     "total = 0\nfor x in []:\n    total = total + 1\n", "total"),
]

ERROR_SNIPPETS: List[Tuple[str, str]] = [
    ("zero_div", "a = 1\nb = 0\nc = a / b\n"),
    ("index_err", "xs = [1, 2]\ny = xs[5]\n"),
]


def record(src: str, target: str, max_steps: int = 2000) -> Dict[str, Any]:
    """Run src under a tracer, capturing target's (line, value) sequence."""
    steps: List[Tuple[int, str]] = []
    last: Optional[str] = None
    out = io.StringIO()

    def tracer(frame, event, arg):
        nonlocal last
        if event == "line" and frame.f_code.co_filename == "<probe>":
            if len(steps) < max_steps:
                v = frame.f_locals.get(target, "<unset>")
                sval = repr(v)
                if sval != last:
                    steps.append((frame.f_lineno, sval))
                    last = sval
        return tracer

    err = None
    old = sys.gettrace()
    # A `line` event fires BEFORE the line executes, so the final assignment of a
    # program is never seen by the tracer: `q = n / d` as the last line leaves q
    # recorded '<unset>' and `b = t` leaves b at its previous value. Measured:
    # swap and divide both failed for exactly this reason (8/10 instead of 10/10).
    # The scope is therefore read once more after execution.
    scope = {"__name__": "__probe__"}
    try:
        code = compile(src, "<probe>", "exec")
        sys.settrace(tracer)
        with contextlib.redirect_stdout(out):
            exec(code, scope)
    except Exception as exc:  # a failing snippet is a case, not a failure
        err = "%s: %s" % (type(exc).__name__, exc)
    finally:
        sys.settrace(old)
        if target in scope:
            tail = repr(scope[target])
            if not steps or steps[-1][1] != tail:
                steps.append((steps[-1][0] if steps else 0, tail))
    return {"steps": steps, "output": out.getvalue(), "error": err}


def final_value(res: Dict[str, Any]) -> Optional[str]:
    return res["steps"][-1][1] if res["steps"] else None


def verbalise(title: str, res: Dict[str, Any], target: str) -> str:
    """Turn a trace into what the code does — from states, not from text."""
    steps = res["steps"]
    if not steps:
        return "this code does not change %s at all." % target
    first_line, first_val = steps[0]
    last_val = steps[-1][1]
    changed = len([s for i, s in enumerate(steps)
                   if i and s[1] != steps[i - 1][1]])
    if res["error"]:
        return ("it sets %s to %s on line %d, then stops with %s."
                % (target, first_val, first_line, res["error"]))
    if changed == 0:
        return "%s stays at %s the whole way through; the code never changes it." % (
            target, last_val)
    return ("%s starts at %s on line %d and changes %d time%s as the code runs, "
            "ending at %s." % (target, first_val, first_line, changed,
                               "" if changed == 1 else "s", last_val))


def main() -> None:
    rows = []
    t1 = t2_hits = t2_n = 0
    for title, src, target in SNIPPETS:
        res = record(src, target)
        # Ground truth: run again plainly and read the value out of a fresh dict.
        scope: Dict[str, Any] = {}
        try:
            exec(compile(src, "<truth>", "exec"), scope)
            truth = repr(scope.get(target, "<unset>"))
        except Exception as exc:
            truth = "ERROR:%s" % type(exc).__name__
        got = final_value(res)
        ok = got == truth
        t1 += ok
        is_loop = ("for " in src or "while " in src)
        if is_loop and len({v for _, v in res["steps"]}) > 1:
            t2_hits += 1
        if is_loop:
            t2_n += 1
        rows.append([title, ok, truth, got, verbalise(title, res, target)])

    t3 = 0
    for title, src in ERROR_SNIPPETS:
        res = record(src, "c" if "c" in src else "y")
        v = verbalise(title, res, "c" if "c" in src else "y")
        t3 += bool(res["error"]) and len(v) > 20
        rows.append([title, bool(res["error"]), "raises", res["error"], v])

    out = {"T1_final_value": "%d/%d" % (t1, len(SNIPPETS)),
           "T1_rate": round(t1 / len(SNIPPETS), 3),
           "T2_loop_intermediates": "%d/%d" % (t2_hits, t2_n),
           "T3_error_trace": "%d/%d" % (t3, len(ERROR_SNIPPETS))}
    print("RESULT", json.dumps(out, indent=1))
    for r in rows:
        print(" %-14s %s truth=%s got=%s\n   %s" % (
            r[0], "PASS" if r[1] else "fail", r[2], r[3], r[4]))


if __name__ == "__main__":
    main()
