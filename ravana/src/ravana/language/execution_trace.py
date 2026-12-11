"""Execution traces: the notional machine, made of data instead of code.

Why this exists
---------------
A program's meaning is a sequence of state transitions, not a string. Two
programs differing only by variable names mean the same thing; identical text in
a different environment behaves differently. So no amount of proposition
extraction over the *text* can tell you what code does — which is why
`code_learning.generate_function` can emit a signature but never a correct body.

The mechanism
-------------
Record what actually happened: run the snippet under a `sys.settrace` hook, keep
the ordered `(line, value)` bindings of a target name, and verbalise that trace.
Measured on 10 snippets (scripts/trace_probe.py): 10/10 correct final values,
8/8 loop snippets carrying intermediate changes, 2/2 failing snippets yielding a
usable trace instead of a crash. Baseline for a text-only system on the same
snippets is 0/10 `write` and no state knowledge at all.

The one trap worth remembering
------------------------------
A `line` event fires BEFORE the line executes, so the last assignment of a
program is never observed by the tracer. `q = n / d` as the final line left `q`
recorded as unset, and `b = t` left `b` at its old value — 8/10 instead of 10/10.
The scope is therefore read once more after execution.

SAFETY — this module executes the source it is given, in-process, with the
caller's privileges. It is a library for TRUSTED snippets only. Do not wire it to
`process_turn` until it runs inside a subprocess sandbox with a timeout and no
network; the existing work-volume guard in `agent/tool_registry.py` is the pattern
to follow. This is deliberately not called from the chat path.
"""
from __future__ import annotations

import contextlib
import io
import sys
from typing import Any, Dict, List, Optional, Tuple

UNSET = "<unset>"


def record(source: str, target: str, max_steps: int = 2000,
           timeout_note: str = "") -> Dict[str, Any]:
    """Run trusted `source`, capturing `target`'s ordered (line, value) bindings.

    Returns {"steps": [(line, repr)], "values": [str], "output": str,
             "error": str|None}.
    """
    steps: List[Tuple[int, str]] = []
    last: Optional[str] = None
    out = io.StringIO()

    def tracer(frame, event, arg):
        nonlocal last
        if event == "line" and frame.f_code.co_filename == "<trace>":
            if len(steps) < max_steps:
                sval = repr(frame.f_locals.get(target, UNSET))
                if sval != last:
                    steps.append((frame.f_lineno, sval))
                    last = sval
        return tracer

    error: Optional[str] = None
    old = sys.gettrace()
    scope: Dict[str, Any] = {"__name__": "__trace__"}
    try:
        code = compile(source, "<trace>", "exec")
        sys.settrace(tracer)
        with contextlib.redirect_stdout(out):
            exec(code, scope)
    except Exception as exc:
        error = "%s: %s" % (type(exc).__name__, exc)
    finally:
        sys.settrace(old)
        if target in scope:
            tail = repr(scope[target])
            if not steps or steps[-1][1] != tail:
                steps.append((steps[-1][0] if steps else 0, tail))

    # steps hold repr() output, so the sentinel appears as "'<unset>'" — compare
    # against repr(UNSET), not UNSET, or the placeholder leaks into every trace.
    sentinel = repr(UNSET)
    values: List[str] = []
    for _, v in steps:
        if v != sentinel and (not values or values[-1] != v):
            values.append(v)
    return {"steps": steps, "values": values, "output": out.getvalue(),
            "error": error}


def _ladder(values: List[str], limit: int = 5) -> str:
    if not values:
        return ""
    if len(values) <= limit:
        return " -> ".join(values)
    head = " -> ".join(values[:3])
    return "%s -> ... -> %s" % (head, values[-1])


def verbalise(source: str, target: str, trace: Optional[Dict[str, Any]] = None,
              max_steps: int = 2000) -> str:
    """What the code DOES, stated from the recorded states."""
    tr = trace if trace is not None else record(source, target, max_steps)
    values = tr["values"]
    steps = tr["steps"]

    if not steps:
        return "none of this touches %s at all, so it keeps whatever value it had." % target
    first_line = steps[0][0]
    if tr["error"]:
        where = first_line if not values else steps[-1][0]
        if values:
            return ("%s becomes %s before it breaks on line %d — %s."
                    % (target, values[-1], where, tr["error"]))
        return "it reaches line %d and breaks before %s is ever set — %s." % (
            where, target, tr["error"])
    if not values:
        return "%s is never assigned a real value here." % target
    if len(values) == 1:
        return "%s is set once, on line %d, to %s, and never changes after that." % (
            target, first_line, values[0])
    return ("%s runs %s over %d change%s while the code executes."
            % (target, _ladder(values), len(values) - 1,
               "" if len(values) == 2 else "s"))


class ExecutionTracer:
    """Small wrapper so callers do not re-implement the scope/state handling."""

    def trace(self, source: str, target: str) -> Dict[str, Any]:
        return record(source, target)

    def explain(self, source: str, target: str) -> str:
        return verbalise(source, target)

    @staticmethod
    def targets(source: str) -> List[str]:
        """Names assigned at top level — a cheap hint for `target`."""
        import ast

        names: List[str] = []
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return names
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                if node.id not in names:
                    names.append(node.id)
        return names

    @staticmethod
    def pick_target(source: str) -> Optional[str]:
        """The variable most worth explaining.

        `targets()[-1]` returned the LOOP variable (x, i, v, ch) instead of the
        accumulator in 3 of 4 probe cases, so the answer described the iterator
        rather than the result. An accumulator is the name assigned more than
        once — it is written on entry and again inside the loop — so assignment
        count is the discriminator, with the last-defined name breaking ties.
        """
        import ast

        try:
            tree = ast.parse(source)
        except SyntaxError:
            return None
        counts: Dict[str, int] = {}
        last_seen: Dict[str, int] = {}
        for i, node in enumerate(ast.walk(tree)):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                counts[node.id] = counts.get(node.id, 0) + 1
                last_seen[node.id] = i
        if not counts:
            return None
        return max(counts, key=lambda n: (counts[n], last_seen[n]))
