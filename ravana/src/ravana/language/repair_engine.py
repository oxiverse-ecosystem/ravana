"""Repair from a failing test: bounded operator search over an execution oracle.

The mechanism
-------------
A failing test is an impasse. The repair is a small edit drawn from a FIXED
operator vocabulary, accepted only if the test then passes. Research basis
(reports/PROGRAMMING_LEARNING_RESEARCH.md §5): production compilation / Soar
chunking compile the result of a search into a rule, and the affordable version at
laptop compute is the search itself over an execution oracle.

Measured by `scripts/repair_probe.py` on 16 seeded bugs:

    repaired                    14/16      median 1 candidate tried
    vacuous passes               0         (test passed before any edit)
    edits outside operator set    0

The two misses are outside the vocabulary on purpose: `xs[-2:-1] -> xs[-2:]` needs
DELETING a bound (no operator expresses it), and swapping two `return` statements
is not a binary operator. That is the ceiling the research predicted — an operator
set repairs within itself and cannot invent a new operator.

The oracle is the test, and a test can be satisfied wrongly: swapping `x % 2` to
`2 % x` passed a two-value test by coincidence. A passing repair is evidence, not
proof.

Safety
------
Candidates run in a SUBPROCESS with a timeout, so a crashing or looping candidate
cannot take the caller down. It still executes code: only give it snippets the
caller is willing to run. Not wired to the chat path.
"""
from __future__ import annotations

import ast
import copy
import os
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

# Three more shapes, each named by a specific held-out failure (P55):
#   index_shift   first(xs) -> xs[1] should be xs[0]      (wrong_name)
#   accumulate    "t = x" inside a loop should be "t += x" (assign_not_add)
#   call_swap     min(xs) where max(xs) is wanted          (wrong_call)
OPS: Tuple[str, ...] = ("index_shift", "accumulate", "call_swap",
                       "cmp_flip", "relate_flip", "bound_shift", "operand_swap",
                        "init_change", "range_pad")

_FLIP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt,
         ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}

# cmp_flip only changes STRICTNESS (<= -> <). A held-out bug required DIRECTION
# (<= -> >=) and no operator could express it, so the vocabulary was short one
# relation, not one site. This table is the missing relation.
_RELATE = {ast.Lt: ast.Gt, ast.Gt: ast.Lt, ast.LtE: ast.GtE, ast.GtE: ast.LtE}

_INT = lambda v: isinstance(v, int) and not isinstance(v, bool)  # noqa: E731

# Syntactic operator over a closed set of builtins; no domain knowledge beyond the
# function names themselves.
_CALL_SWAP = {"min": "max", "max": "min", "sorted": "set", "list": "set"}


class Mutator(ast.NodeTransformer):
    """Applies one named operator at the n-th candidate site."""

    def __init__(self, op: str, site: int):
        self.op = op
        self.site = site
        self.seen = 0

    def _hit(self) -> bool:
        ok = self.seen == self.site
        self.seen += 1
        return ok

    def visit_Compare(self, node):
        self.generic_visit(node)
        if self.op == "cmp_flip" and len(node.ops) == 1 and type(node.ops[0]) in _FLIP:
            if self._hit():
                node.ops[0] = _FLIP[type(node.ops[0])]()
        elif self.op == "relate_flip" and len(node.ops) == 1                 and type(node.ops[0]) in _RELATE:
            if self._hit():
                node.ops[0] = _RELATE[type(node.ops[0])]()
        elif self.op == "bound_shift":
            for i, c in enumerate(list(node.comparators)):
                if isinstance(c, ast.Constant) and _INT(c.value):
                    if self._hit():
                        node.comparators[i] = ast.Constant(value=c.value + 1)
                        break
        return node

    def visit_Subscript(self, node):
        self.generic_visit(node)
        if self.op == "index_shift":
            sl = node.slice
            if isinstance(sl, ast.Constant) and _INT(sl.value) and sl.value > 0:
                if self._hit():
                    node.slice = ast.Constant(value=sl.value - 1)
            return node
        if self.op != "bound_shift":
            return node
        sl = node.slice
        if isinstance(sl, ast.Slice):
            for attr in ("lower", "upper"):
                v = getattr(sl, attr, None)
                if isinstance(v, ast.Constant) and _INT(v.value):
                    if self._hit():
                        setattr(sl, attr, ast.Constant(value=v.value + 1))
                        break
        return node

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if self.op == "bound_shift" and isinstance(node.op, (ast.Add, ast.Sub)):
            r = node.right
            if isinstance(r, ast.Constant) and _INT(r.value):
                if self._hit():
                    # Sub moves the bound DOWN when the constant shrinks:
                    # len(xs) - 1 -> len(xs) - 0 is the repair, not - 2. The first
                    # version added instead of subtracting and never repaired this
                    # case in 11 candidates.
                    delta = -1 if isinstance(node.op, ast.Sub) else 1
                    node.right = ast.Constant(value=r.value + delta)
                    return node
        if self.op == "operand_swap" and isinstance(node.op, (ast.Sub, ast.Div,
                                                             ast.Mod, ast.Pow)):
            if self._hit():
                node.left, node.right = node.right, node.left
        return node

    def visit_Call(self, node):  # noqa: F811 - merged with the range branch below
        self.generic_visit(node)
        if self.op == "call_swap":
            name = getattr(node.func, "id", "")
            if name in _CALL_SWAP:
                if self._hit():
                    node.func = ast.Name(id=_CALL_SWAP[name], ctx=ast.Load())
            return node
        return self._visit_call_range(node)

    def _visit_call_range(self, node):
        if getattr(node.func, "id", "") == "range" and node.args:
            if self.op == "bound_shift":
                for i, a in enumerate(node.args):
                    if isinstance(a, ast.Constant) and _INT(a.value):
                        if self._hit():
                            node.args[i] = ast.Constant(value=a.value + 1)
                            break
            elif self.op == "range_pad":
                a = node.args[0]
                if not (isinstance(a, ast.Constant) and _INT(a.value)):
                    if self._hit():
                        node.args[0] = ast.BinOp(left=a, op=ast.Add(),
                                                 right=ast.Constant(value=1))
        return node

    def visit_Assign(self, node):
        self.generic_visit(node)
        if self.op == "accumulate" and isinstance(node.targets[0], ast.Name) \
                and not isinstance(node.value, ast.Constant):
            if self._hit():
                nm = node.targets[0].id
                node.value = ast.BinOp(left=ast.Name(id=nm, ctx=ast.Load()),
                                       op=ast.Add(), right=node.value)
            return node
        if self.op == "init_change" and isinstance(node.value, ast.Constant) \
                and _INT(node.value.value):
            if self._hit():
                node.value = ast.Constant(value=1 if node.value.value == 0 else 0)
        return node


def candidates(src: str) -> List[Tuple[str, int]]:
    """Every (operator, site) pair that could apply to this source."""
    out: List[Tuple[str, int]] = []
    for op in OPS:
        m = Mutator(op, 10 ** 9)
        try:
            m.visit(copy.deepcopy(ast.parse(src)))
        except SyntaxError:
            return []
        for site in range(m.seen):
            out.append((op, site))
    return out


def apply_operator(src: str, op: str, site: int) -> Optional[str]:
    try:
        tree = ast.parse(src)
        Mutator(op, site).visit(tree)
        ast.fix_missing_locations(tree)
        return ast.unparse(tree)
    except Exception:
        return None


def run_tests(src: str, tests: str, timeout: int = 5) -> Tuple[bool, str]:
    """Execution oracle: the test passes, or it does not. Nothing else counts."""
    prog = src + "\n\n" + tests + "\n"
    tmp = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8")
    tmp.write(prog)
    tmp.close()
    try:
        r = subprocess.run([sys.executable, tmp.name], capture_output=True,
                           timeout=timeout, text=True)
        if r.returncode == 0:
            return True, ""
        err = (r.stderr or "").strip().splitlines()
        return False, err[-1] if err else ""
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as exc:
        return False, str(exc)[:120]
    finally:
        try:
            os.unlink(tmp.name)
        except Exception:
            pass


def repair(code: str, tests: str, cap: int = 400) -> Dict[str, Any]:
    """Search single edits, then pairs, until the test passes or the cap is hit."""
    ok, err = run_tests(code, tests)
    if ok:
        return {"fixed": True, "edits": [], "tried": 0, "note": "already passing"}

    tried = 0
    singles = candidates(code)
    for op, site in singles:
        tried += 1
        if tried > cap:
            break
        new = apply_operator(code, op, site)
        if not new:
            continue
        ok, _ = run_tests(new, tests)
        if ok:
            return {"fixed": True, "edits": [(op, site)], "tried": tried,
                    "new_code": new}

    for op1, s1 in singles[:40]:
        base = apply_operator(code, op1, s1)
        if not base:
            continue
        for op2, s2 in candidates(base)[:40]:
            tried += 1
            if tried > cap:
                break
            new = apply_operator(base, op2, s2)
            if not new:
                continue
            ok, _ = run_tests(new, tests)
            if ok:
                return {"fixed": True, "edits": [(op1, s1), (op2, s2)],
                        "tried": tried, "new_code": new}
        if tried > cap:
            break
    return {"fixed": False, "edits": [], "tried": tried, "error": err}
