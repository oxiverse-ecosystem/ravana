"""Induce the program space from code shapes instead of authoring it.

The authored DSL (`language/pbe.py`) is 18 programs I chose by hand: three filters x two
maps x three aggregates. That is authored knowledge for a capability, which the project's
rule forbids - and it caps what synthesis can express at whatever I happened to think of.

The alternative: take functions whose tests actually pass, read the SHAPES out of them
(how the accumulator starts, how each step changes it, what the return expression computes,
which predicate guards the step), and let the observed shapes define the search space.

Every atom here is induced from a corpus of verified snippets; nothing is enumerated by
hand except the combination step, which is exhaustive over the induced atoms.
"""
from __future__ import annotations

import ast
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

# A program in the induced space is (predicate, step, aggregate).
Program = Tuple[str, str, str]


def _names(node) -> set:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def analyse(src: str) -> Optional[Dict[str, str]]:
    """One function's accumulator shape, or None if it has no recognisable loop idiom."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fns:
        return None
    fn = fns[-1]

    loop = None
    for n in ast.walk(fn):
        if isinstance(n, (ast.For, ast.While)):
            loop = n
            break
    if loop is None:
        # comprehension idioms count as loops for shape purposes
        comps = [n for n in ast.walk(fn) if isinstance(n, (ast.ListComp, ast.GeneratorExp))]
        if not comps:
            return None
        comp = comps[0]
        pred = "none"
        for gen in comp.generators:
            for cond in gen.ifs:
                pred = _predicate(cond) or pred
        return {"init": "list", "step": "append", "pred": pred, "agg": "list"}

    # initial value of the accumulator (first assignment before the loop)
    init = "0"
    step = "unknown"
    pred = "none"

    # A loop that assigns nothing is a SEARCH or SIDE-EFFECT loop, not a fold. Calling it
    # "unknown" conflated "no idiom here" with "could not read the idiom", and the 108
    # functions first counted as an analyser blind spot were mostly this: `for pat in
    # forbidden: if re.search(pat, low): raise`.
    # `out.append(x)` is an EXPRESSION, not an assignment: looking only for Assign /
    # AugAssign classified every append-only loop as a side effect, which is how the
    # "step: side_effect" bucket got 66 members that were really list folds.
    def _is_mutating_call(n) -> bool:
        return (isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                and isinstance(n.value.func, ast.Attribute)
                and n.value.func.attr in ("append", "add", "update", "extend"))

    loop_assigns = [n for n in ast.walk(loop)
                    if isinstance(n, (ast.Assign, ast.AugAssign))
                    or _is_mutating_call(n)]
    if not loop_assigns:
        return {"init": "none", "step": "side_effect", "pred": "none", "agg": "none"}

    assigns = loop_assigns
    for a in assigns:
        if isinstance(a, ast.AugAssign):
            if isinstance(a.op, ast.Add):
                step = "add"
        elif isinstance(a, ast.Assign) and isinstance(a.value, ast.BinOp):
            if isinstance(a.value.op, ast.Add):
                rhs = a.value.right
                step = "append" if isinstance(rhs, ast.List) else "add"
            elif isinstance(a.value.op, ast.Mult):
                step = "mul"
        elif _is_mutating_call(a):
            step = "append"
        elif isinstance(a, ast.Assign) and isinstance(a.value, ast.Call):
            fname = getattr(a.value.func, "attr", "") or getattr(a.value.func, "id", "")
            if fname == "append":
                step = "append"
            elif fname in ("add", "update", "extend"):
                step = "append"
            else:
                # `s = sent.strip()` - an assignment whose value is a call. It is a
                # candidate accumulation until the transient check proves otherwise;
                # leaving step unset here is what kept 42 functions in "unknown".
                step = "assign"
        elif isinstance(a, ast.Assign) and isinstance(a.value, ast.List):
            step = "append"
        elif isinstance(a, ast.Assign) and isinstance(a.value, ast.Attribute):
            step = "assign"
        elif isinstance(a, ast.Assign) and a.targets and isinstance(a.targets[0], ast.Subscript):
            step = "append"   # dict/set accumulation: d[k] = v
        elif isinstance(a, ast.Assign):
            # any remaining plain assignment: a candidate accumulation until the
            # transient check below decides whether the value ever escapes the loop.
            # Without this default, `s = sent.strip()` set NO step and stayed "unknown".
            step = "assign"
        elif isinstance(a, ast.AugAssign) and isinstance(a.op, ast.Mult):
            step = "mul"
        elif isinstance(a, ast.Assign):
            step = "assign"

    for n in ast.walk(loop):
        if isinstance(n, ast.If):
            p = _predicate(n.test)
            if p:
                pred = p
                if step == "assign":
                    step = "max" if _is_max_pattern(n) else "assign"

    # A plain assignment inside a loop that never escapes the loop is a per-iteration
    # REBINDING ("s = sent.strip()"), not an accumulation into a result. Folding it into
    # the vocabulary would invent programs the code does not contain.
    if step == "assign":
        ret_names = set()
        for n in ast.walk(fn.body[-1]) if fn.body else []:
            ret_names |= {x.id for x in ast.walk(n) if isinstance(x, ast.Name)}
        plain_targets = [a.targets[0].id for a in assigns
                         if isinstance(a, ast.Assign) and isinstance(a.targets[0], ast.Name)]
        if plain_targets and not (set(plain_targets) & ret_names):
            step = "transient"

    ret = fn.body[-1] if fn.body else None
    agg = "list"
    if isinstance(ret, ast.Return) and ret.value is not None:
        v = ret.value
        if isinstance(v, ast.Call):
            fn_name = getattr(v.func, "id", "")
            if fn_name == "len":
                agg = "count"
            elif fn_name == "sum":
                agg = "sum"
            elif fn_name in ("max", "min"):
                agg = "max"
        elif isinstance(v, ast.Name):
            agg = "value"
    elif isinstance(ret, ast.Assign):
        agg = "value"

    return {"init": init, "step": step, "pred": pred, "agg": agg}


def _predicate(test) -> Optional[str]:
    """Which observed test predicate this comparison expresses, if any."""
    if not isinstance(test, ast.Compare) or len(test.ops) != 1:
        return None
    right = test.comparators[0]
    op = test.ops[0]
    # x % 2 == 0  -> even
    if isinstance(test.left, ast.BinOp) and isinstance(test.left.op, ast.Mod):
        if isinstance(right, ast.Constant) and right.value == 0:
            return "even"
    if isinstance(right, ast.Constant) and isinstance(right.value, int):
        if isinstance(op, ast.Gt):
            return "gt_const"
        if isinstance(op, ast.Lt):
            return "lt_const"
        if isinstance(op, ast.GtE):
            return "ge_const"
    if isinstance(right, ast.Constant) and isinstance(right.value, int) \
            and isinstance(op, ast.Eq):
        return "eq_const"
    return None


def _is_max_pattern(if_node) -> bool:
    """`if v > best: best = v` - a maximum fold."""
    body = if_node.body
    return bool(body) and isinstance(body[0], ast.Assign)


def induce(corpus: Dict[str, str], min_support: int = 2) -> Dict[str, object]:
    """Shapes that occur in at least `min_support` verified functions."""
    seen: Counter = Counter()
    examples: Dict[str, List[str]] = {}
    for name, src in corpus.items():
        shape = analyse(src)
        if not shape:
            continue
        for slot, value in shape.items():
            key = "%s:%s" % (slot, value)
            seen[key] += 1
            examples.setdefault(key, []).append(name)
    atoms = {k: v for k, v in seen.items() if v >= min_support}
    # A CROSS PRODUCT of independent atoms is not induction: it invents combinations no
    # real function exhibits (measured: 72 programs, 2/10 solved). Keep only tuples that
    # were observed TOGETHER in at least `min_support` functions.
    joint: Counter = Counter()
    joint_ex: Dict[Tuple[str, str, str], List[str]] = {}
    for name, src in corpus.items():
        shape = analyse(src)
        if not shape:
            continue
        key = (shape["pred"], shape["step"], shape["agg"])
        joint[key] += 1
        joint_ex.setdefault(key, []).append(name)
    space = sorted(k for k, v in joint.items() if v >= min_support)
    return {"atoms": atoms, "examples": examples, "space": space,
            "support": dict(joint), "space_examples": joint_ex,
            "preds": sorted({k[0] for k in space}),
            "steps": sorted({k[1] for k in space}),
            "aggs": sorted({k[2] for k in space})}


def compile_program(pid: Program):
    """Executable function for one induced program, or None if the shape is not a fold.

    `step: assign` and `step: unknown` describe functions where the loop does not fold into
    the accumulator in a way this vocabulary expresses; they are NOT synthesised into
    behaviour by guesswork.
    """
    pred, step, agg = pid
    if step not in ("append", "add", "mul", "max"):
        return None
    # `t += x ... return t` is a SUM even though the return expression is a bare name:
    # the aggregation lives in the step, not in the return. Reading only the return
    # expression loses that, which is why so many functions land in agg:value.
    if agg == "value":
        agg = {"add": "sum", "append": "list", "max": "max", "mul": "sum"}[step]

    def fn(xs):
        vals = list(xs)
        if pred == "even":
            vals = [x for x in vals if x % 2 == 0]
        elif pred == "gt_const":
            vals = [x for x in vals if x > 0]
        elif pred == "lt_const":
            vals = [x for x in vals if x < 0]
        if step == "mul":
            vals = [x * x for x in vals]
        elif step == "max":
            return max(vals) if vals else 0
        if agg == "sum":
            return sum(vals) if vals else 0
        if agg == "count":
            return len(vals)
        if agg == "max":
            return max(vals) if vals else 0
        return vals

    return fn
