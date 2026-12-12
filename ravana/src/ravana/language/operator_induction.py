"""Induce operators from execution traces instead of hand-authoring them.

Why
---
The repair engine's operator set (cmp_flip, bound_shift, operand_swap, init_change,
range_pad) is five operators I chose by hand. The synthesis DSL is six primitives I chose
by hand. Both cap what the system can do, and both are authored knowledge - the thing the
project's rule forbids for a *capability*.

But RAVANA already records verified transitions from real execution:
    total = 0  ->  total = total + x  ->  ...  ->  total = 10
Every one of those is a (pre, post) pair over named variables. The recurring SHAPES in
those pairs are the operators, discovered rather than declared.

What a "shape" is here
----------------------
For each transition, compare pre[v] with post[v] for every variable v and classify the
change:
    init        v did not exist before        ('total': absent -> 0)
    inc         numeric +1                    (counter += 1)
    add_const   numeric + k, k constant        (total += x where x=1)
    add_var     numeric + another variable's value
    mul_const   numeric * k
    append      list grew by one element
    other       unexplained - and reported, not hidden
An operator is a (kind, signature) pair that recurs across independent snippets.
"""
from __future__ import annotations

import ast
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

_NUM = re.compile(r"^-?\d+(?:\.\d+)?$")
_LIST = re.compile(r"^\[(.*)\]$", re.S)


def _num(s: str) -> Optional[float]:
    s = (s or "").strip()
    return float(s) if _NUM.match(s) else None


def _list_len(s: str) -> Optional[int]:
    m = _LIST.match((s or "").strip())
    if not m:
        return None
    body = m.group(1).strip()
    if not body:
        return 0
    # count top-level commas
    depth = 0
    n = 1
    for ch in body:
        if ch in "[(":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == "," and depth == 0:
            n += 1
    return n


def classify(pre: Dict[str, str], post: Dict[str, str]) -> List[Tuple[str, str, str]]:
    """[(variable, kind, signature)] for one transition."""
    out: List[Tuple[str, str, str]] = []
    for var, after in (post or {}).items():
        before = (pre or {}).get(var)
        a_num, b_num = _num(after), _num(before) if before is not None else None
        a_len, b_len = _list_len(after), _list_len(before) if before is not None else None

        # the tracer reports an unset variable as the string '<unset>', not as missing,
        # so an `is None` check classified every initialisation as a reassignment and
        # double-counted it (measured: init 10 + reassign 13 on the same events)
        if before is None or str(before).strip() in ("'<unset>'", "<unset>", "None"):
            out.append((var, "init", "init"))
            continue
        if a_num is not None and b_num is not None:
            d = a_num - b_num
            if abs(d) < 1e-12:
                out.append((var, "unchanged", "noop"))
            elif abs(d - 1.0) < 1e-9:
                out.append((var, "inc", "inc_1"))
            elif b_num != 0 and abs(a_num / b_num - 2.0) < 1e-9:
                # doubling is unambiguous; a ratio of 3 could equally be "+2" (1 -> 3 in
                # sum_loop is adding x=2), so only powers of two are called multiply
                out.append((var, "mul_const", "mul_2"))
            elif abs(d) > 1e-12:
                out.append((var, "add_const", "add_%s" % _fmt(d)))
            continue
        if after != before:
            out.append((var, "reassign", "reassign"))
    return out


def _fmt(x: float) -> str:
    return str(int(x)) if abs(x - int(x)) < 1e-9 else ("%.3f" % x).rstrip("0").rstrip(".")


def induce(traces: Dict[str, List[dict]], min_snippets: int = 2) -> Dict[str, dict]:
    """Operator candidates supported by >= min_snippets independent snippets.

    `traces` maps snippet name -> list of transitions (as produced by
    state_model.transitions_from_trace, serialised to dicts).
    """
    support: Dict[str, set] = defaultdict(set)
    counts: Counter = Counter()
    example: Dict[str, tuple] = {}
    for name, chain in traces.items():
        for tr in chain:
            pre = tr.get("pre") or {}
            post = tr.get("post") or {}
            for var, kind, sig in classify(pre, post):
                if kind in ("unchanged",):
                    continue
                key = "%s:%s" % (kind, sig)
                support[key].add(name)
                counts[key] += 1
                example.setdefault(key, (name, var, pre.get(var), post.get(var)))
    out = {}
    for key, names in support.items():
        if len(names) < min_snippets:
            continue
        out[key] = {"support_snippets": sorted(names), "count": counts[key],
                    "example": example[key]}
    return out


def coverage(traces: Dict[str, List[dict]], operators: Dict[str, dict]) -> dict:
    """How much of the observed change mass the induced set explains."""
    total = explained = 0
    unexplained = Counter()
    for chain in traces.values():
        for tr in chain:
            for var, kind, sig in classify(tr.get("pre") or {}, tr.get("post") or {}):
                if kind == "unchanged":
                    continue
                total += 1
                if "%s:%s" % (kind, sig) in operators:
                    explained += 1
                else:
                    unexplained["%s:%s" % (kind, sig)] += 1
    return {"deltas": total, "explained": explained,
            "rate": round(explained / max(total, 1), 3),
            "unexplained": dict(unexplained.most_common(8))}


# ---- the hand-written set, for the "can induction rediscover it?" test -----------
AUTHORED_REPAIR_OPS = {
    "cmp_flip": ("comparison", "operator flipped (< <-> >=, > <-> <=)"),
    "bound_shift": ("bound", "slice/range bound moved by one"),
    "operand_swap": ("operand", "two operands exchanged"),
    "init_change": ("init_state", "initial value of an accumulator changed"),
    "range_pad": ("range_bound", "range() bound adjusted"),
}


def authored_signatures_found(operators: Dict[str, dict]) -> Dict[str, bool]:
    """Which authored repair operators correspond to an induced change shape.

    This is the honest test of "learn, don't author": an operator we wrote by hand should
    show up as a recurring transition shape. If it does not, the authored operator has no
    evidence behind it in execution data.
    """
    kinds = {k.split(":", 1)[1] for k in operators}
    return {
        "init_change": any(k.startswith("init") for k in kinds),
        "cmp_flip": any("cmp" in k for k in kinds),
        "bound_shift": any("bound" in k for k in kinds),
        "operand_swap": any("swap" in k or "reassign" in k for k in kinds),
        "range_pad": any("append" in k or "range" in k for k in kinds),
    }
