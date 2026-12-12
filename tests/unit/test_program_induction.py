"""Shape analysis must separate three things it first conflated.

"unknown" meant, at once: a loop that folds nothing (a search with `raise`), a
per-iteration rebinding (`s = sent.strip()`), and a genuine idiom the analyser could not
read. Only the third is a blind spot, and P56 wrongly reported all 108 such functions as
one.
"""
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]
for p in (PROJ, PROJ / "ravana" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ravana.language.program_induction import analyse, compile_program, induce  # noqa: E402


def test_search_loop_is_not_a_fold():
    src = ('def find(xs):\n    for x in xs:\n        if x > 0:\n            raise ValueError(x)\n'
           '    return None')
    assert analyse(src)["step"] == "side_effect"


def test_per_iteration_rebinding_is_transient():
    src = ('def clean(xs):\n    for x in xs:\n        s = x.strip()\n'
           '        if not s:\n            return False\n    return None')
    assert analyse(src)["step"] == "transient"


def test_accumulating_add_is_recognised():
    src = ('def total(xs):\n    t = 0\n    for x in xs:\n        t += x\n    return t')
    assert analyse(src)["step"] == "add"


def test_append_is_recognised():
    src = ('def squares(xs):\n    out = []\n    for x in xs:\n'
           '        out.append(x * x)\n    return out')
    assert analyse(src)["step"] == "append"


def test_transient_shapes_never_become_programs():
    # a shape that is not a fold must not be synthesised into behaviour
    assert compile_program(("none", "transient", "value")) is None
    assert compile_program(("none", "side_effect", "none")) is None


def test_space_is_joint_not_cross_product():
    corpus = {
        "a": "def a(xs):\n    out = []\n    for x in xs:\n        out.append(x)\n    return out",
        "b": "def b(xs):\n    out = []\n    for x in xs:\n        out.append(x)\n    return out",
        "c": "def c(xs):\n    t = 0\n    for x in xs:\n        t += x\n    return t",
        "d": "def d(xs):\n    t = 0\n    for x in xs:\n        t += x\n    return t",
    }
    res = induce(corpus, min_support=2)
    # two observed shapes, NOT the 2x2 cross product of their atoms.
    # The raw tuples carry agg "value" (the return expression is a bare name); the
    # aggregation is read from the STEP at compile time.
    assert set(res["space"]) == {("none", "append", "value"), ("none", "add", "value")}
    assert ("even", "add", "sum") not in res["space"]
