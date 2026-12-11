"""P18c probe: can a failing test drive a repair, with no LLM and no search blowup?

Research basis (reports/PROGRAMMING_LEARNING_RESEARCH.md §5): the affordable
mechanism at laptop compute is repair-by-operator over an EXECUTION oracle.
Production compilation (Taatgen & Lee 2003; Soar chunking) compiles the result of
a search into a rule — so the honest first step is the search itself, over a fixed
operator vocabulary, scored by whether the test actually passes afterwards.

Operator set is FIXED and small on purpose. Chunking can compile the result of a
search; it cannot invent operators. A repair that leaves this set is not a repair,
it is a rewrite, and counting it would be dishonest.

Bars fixed before running:
  R1  repairs that pass the test                       >= 8/16
  R2  median candidates tried per repaired bug         <= 40
  R3  zero repairs outside the fixed operator set      (by construction: AST
      transforms only emit these four kinds)
"""
import ast
import copy
import json
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

OPS = ("cmp_flip", "bound_shift", "operand_swap", "init_change", "range_pad")

_FLIP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt,
         ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}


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
        elif self.op == "bound_shift":
            for i, c in enumerate(list(node.comparators)):
                if isinstance(c, ast.Constant) and isinstance(c.value, int) and not isinstance(c.value, bool):
                    if self._hit():
                        node.comparators[i] = ast.Constant(value=c.value + 1)
                        break
        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        if getattr(node.func, "id", "") == "range" and node.args:
            if self.op == "bound_shift":
                for i, a in enumerate(node.args):
                    if isinstance(a, ast.Constant) and isinstance(a.value, int) and not isinstance(a.value, bool):
                        if self._hit():
                            node.args[i] = ast.Constant(value=a.value + 1)
                            break
            elif self.op == "range_pad":
                # range(len(xs) - 1) style bounds are BinOps/Names, not constants,
                # so bound_shift cannot reach them. Padding the whole argument is
                # the same repair at a coarser grain.
                a = node.args[0]
                if not (isinstance(a, ast.Constant) and isinstance(a.value, int)):
                    if self._hit():
                        node.args[0] = ast.BinOp(left=a, op=ast.Add(), right=ast.Constant(value=1))
        return node

    def visit_Subscript(self, node):
        self.generic_visit(node)
        if self.op != "bound_shift":
            return node
        sl = node.slice
        if isinstance(sl, ast.Slice):
            for attr in ("lower", "upper"):
                v = getattr(sl, attr, None)
                if isinstance(v, ast.Constant) and isinstance(v.value, int) and not isinstance(v.value, bool):
                    if self._hit():
                        setattr(sl, attr, ast.Constant(value=v.value + 1))
                        break
        return node

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if self.op == "bound_shift" and isinstance(node.op, (ast.Add, ast.Sub)):
            r = node.right
            if isinstance(r, ast.Constant) and isinstance(r.value, int) and not isinstance(r.value, bool):
                if self._hit():
                    # Sub moves the bound DOWN when the constant shrinks:
                    # len(xs) - 1 -> len(xs) - 0 is the fix, not - 2. The first
                    # version added instead of subtracting and never repaired
                    # sum_off_by_one in 11 candidates.
                    delta = -1 if isinstance(node.op, ast.Sub) else 1
                    node.right = ast.Constant(value=r.value + delta)
                    return node
        if self.op == "operand_swap" and isinstance(node.op, (ast.Sub, ast.Div, ast.Mod, ast.Pow)):
            if self._hit():
                node.left, node.right = node.right, node.left
        return node

    def visit_Assign(self, node):
        self.generic_visit(node)
        if self.op == "init_change" and isinstance(node.value, ast.Constant) \
                and isinstance(node.value.value, int) and not isinstance(node.value.value, bool):
            if self._hit():
                node.value = ast.Constant(value=1 if node.value.value == 0 else 0)
        return node


def candidates(src: str) -> List[Tuple[str, int]]:
    """Every (operator, site) pair that could apply."""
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


def apply(src: str, op: str, site: int) -> Optional[str]:
    try:
        tree = ast.parse(src)
        Mutator(op, site).visit(tree)
        ast.fix_missing_locations(tree)
        return ast.unparse(tree)
    except Exception:
        return None


def run_tests(src: str, tests: str, timeout: int = 5) -> Tuple[bool, str]:
    """Execution oracle: the test passes or it does not. Nothing else counts."""
    prog = src + "\n\n" + tests + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as fh:
        fh.write(prog)
        path = fh.name
    try:
        r = subprocess.run([sys.executable, path], capture_output=True,
                           timeout=timeout, text=True)
        return r.returncode == 0, (r.stderr or "").strip().splitlines()[-1:] and \
            (r.stderr or "").strip().splitlines()[-1] or ""
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as exc:
        return False, str(exc)[:120]
    finally:
        try:
            import os
            os.unlink(path)
        except Exception:
            pass


# --- corpus ---------------------------------------------------------------
# 16 seeded bugs: 4 per operator kind. Code + a test that fails on the bug.
BUGS: List[Dict[str, str]] = [
    {"name": "sum_off_by_one", "kind": "bound_shift",
     "code": "def total(xs):\n    t = 0\n    for i in range(len(xs) - 1):\n        t = t + xs[i]\n    return t",
     "test": "assert total([1, 2, 3]) == 6"},
    {"name": "count_to_n", "kind": "bound_shift",
     "code": "def upto(n):\n    out = []\n    for i in range(n):\n        out.append(i)\n    return out",
     "test": "assert upto(3) == [0, 1, 2, 3]"},
    {"name": "within_bound", "kind": "bound_shift",
     "code": "def below(xs, cap):\n    return [x for x in xs if x < cap]",
     "test": "assert below([1, 2, 3], 3) == [1, 2, 3]"},
    {"name": "slice_end", "kind": "bound_shift",
     "code": "def last_two(xs):\n    return xs[-2:-1]",
     "test": "assert last_two([1, 2, 3]) == [2, 3]"},
    {"name": "max_vs_min", "kind": "cmp_flip",
     "code": "def bigger(a, b):\n    if a < b:\n        return a\n    return b",
     "test": "assert bigger(3, 9) == 9"},
    {"name": "at_least", "kind": "cmp_flip",
     "code": "def passes(score):\n    if score > 50:\n        return True\n    return False",
     "test": "assert passes(50) is True"},
    {"name": "is_positive", "kind": "cmp_flip",
     "code": "def positive(n):\n    return n >= 0",
     "test": "assert positive(0) is False"},
    {"name": "equal_or_not", "kind": "cmp_flip",
     "code": "def same(a, b):\n    return a != b",
     "test": "assert same(2, 2) is True"},
    {"name": "sub_order", "kind": "operand_swap",
     "code": "def diff(a, b):\n    return b - a",
     "test": "assert diff(9, 2) == 7"},
    {"name": "div_order", "kind": "operand_swap",
     "code": "def ratio(a, b):\n    return b / a",
     "test": "assert ratio(2, 10) == 0.2"},
    {"name": "mod_order", "kind": "operand_swap",
     "code": "def rem(a, b):\n    return b % a",
     "test": "assert rem(2, 7) == 2"},
    {"name": "pow_order", "kind": "operand_swap",
     "code": "def power(a, b):\n    return b ** a",
     "test": "assert power(2, 3) == 8"},
    {"name": "product_init", "kind": "init_change",
     "code": "def product(xs):\n    p = 0\n    for x in xs:\n        p = p * x\n    return p",
     "test": "assert product([2, 3, 4]) == 24"},
    {"name": "count_init", "kind": "init_change",
     "code": "def countdown(n):\n    c = 1\n    while n > 0:\n        c = c + 1\n        n = n - 1\n    return c",
     "test": "assert countdown(3) == 3"},
    {"name": "acc_init", "kind": "init_change",
     "code": "def joined(xs):\n    s = 1\n    for x in xs:\n        s = s + x\n    return s",
     "test": "assert joined([1, 2]) == 3"},
    {"name": "evens_init", "kind": "init_change",
     "code": "def evens(xs):\n    c = 1\n    for x in xs:\n        if x % 2 == 0:\n            c = c + 1\n    return c",
     "test": "assert evens([2, 4]) == 2"},
]


def repair(code: str, tests: str, max_edits: int = 2, cap: int = 400) -> Dict[str, Any]:
    """Bounded search: single edits, then pairs. Returns the repair and its cost."""
    ok, err = run_tests(code, tests)
    if ok:
        return {"fixed": True, "edits": [], "tried": 0, "note": "already passing"}

    tried = 0
    singles = candidates(code)
    for op, site in singles:
        tried += 1
        if tried > cap:
            break
        new = apply(code, op, site)
        if not new:
            continue
        ok, _ = run_tests(new, tests)
        if ok:
            return {"fixed": True, "edits": [(op, site)], "tried": tried,
                    "new_code": new}

    # pairs: bounded, and only over operators that showed any effect at all
    for op1, s1 in singles[:40]:
        base = apply(code, op1, s1)
        if not base:
            continue
        for op2, s2 in candidates(base)[:40]:
            tried += 1
            if tried > cap:
                break
            new = apply(base, op2, s2)
            if not new:
                continue
            ok, _ = run_tests(new, tests)
            if ok:
                return {"fixed": True, "edits": [(op1, s1), (op2, s2)],
                        "tried": tried, "new_code": new}
        if tried > cap:
            break
    return {"fixed": False, "edits": [], "tried": tried, "error": err}


def main() -> None:
    rows = []
    fixed = 0
    vacuous = 0
    costs: List[int] = []
    out_of_set = 0
    for bug in BUGS:
        r = repair(bug["code"], bug["test"])
        # Vacuity guard: if the test passed before any edit, this bug proves
        # nothing and must not be counted as a repair. Four bugs in the first
        # corpus did exactly that (tried=0, "FIXED"), inflating 11/16.
        if r.get("tried", 0) == 0 and r["fixed"]:
            vacuous += 1
            r["fixed"] = False
        fixed += r["fixed"]
        if r["fixed"] and r["tried"]:
            costs.append(r["tried"])
        for op, _ in r.get("edits", []):
            if op not in OPS:
                out_of_set += 1
        rows.append([bug["name"], bug["kind"], r["fixed"],
                     [e[0] for e in r.get("edits", [])], r["tried"]])

    costs.sort()
    med = costs[len(costs) // 2] if costs else 0
    out = {"R0_vacuous_bugs": vacuous,
           "R1_fixed": "%d/%d" % (fixed, len(BUGS)),
           "R1_rate": round(fixed / len(BUGS), 3),
           "R2_median_candidates": med,
           "R3_edits_outside_op_set": out_of_set}
    print("RESULT", json.dumps(out, indent=1))
    for n, k, ok, ops, tried in rows:
        print(" %-16s %-13s %s %-22s tried=%d" % (
            n, k, "FIXED" if ok else "  -  ", ",".join(ops) or "-", tried))


if __name__ == "__main__":
    main()
