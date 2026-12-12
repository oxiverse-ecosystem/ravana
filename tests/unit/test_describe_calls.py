"""Reading code means RUNNING it, not reporting that you stored it.

Measured failure (P53): handing RAVANA a snippet plus "what does this code do?" answered
"learned that - 15 new code symbols, 18 new relations". The describer exec'd the module but
never CALLED the function, so nothing was traced and the turn fell through to bookkeeping.
Brains do not answer "what does this do" from an inventory either: Ivanova et al. 2020
(eLife 9:e58906) show code comprehension engages domain-general reasoning, and the
program-comprehension literature (Pennington 1987) distinguishes a TEXT model from a
SITUATION model - the running behaviour, not the tokens.
"""
import sys
from pathlib import Path

import pytest

PROJ = Path(__file__).resolve().parents[2]
for p in (PROJ, PROJ / "ravana" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ravana.language.code_sandbox import describe_calls, infer_calls  # noqa: E402


def test_infers_arguments_from_usage():
    calls = infer_calls("def build(n):\n    out = []\n    for i in range(n):\n"
                        "        out.append(i)\n    return out")
    assert calls and calls[0][0] == "build"
    assert isinstance(calls[0][1][0], int)


def test_list_parameter_gets_a_list():
    calls = infer_calls("def keep(xs):\n    return [x for x in xs]")
    assert isinstance(calls[0][1][0], list)


def test_describes_a_function_from_execution():
    said = describe_calls("def build(n):\n    out = []\n    for i in range(n):\n"
                          "        out.append(i * i)\n    return out")
    assert said and said.startswith("I ran it")
    assert "returns" in said


def test_reports_exception_as_behaviour():
    said = describe_calls("def bad(n):\n    return n / 0")
    assert said and "raises" in said.lower()


def test_question_appended_to_snippet_does_not_break_it():
    # the chat extractor hands back "<code>\n\nwhat does this code do?"
    raw = ("def keep_big(xs, k):\n    return [x for x in xs if x > k]\n\n"
           "what does this code do?")
    said = describe_calls(raw)
    assert said and "returns" in said


def test_distinct_arguments_per_position():
    # identical args to every slot cannot show a permutation
    calls = infer_calls("def rotate(a, b, c):\n    return b, c, a")
    assert calls[0][1] != calls[1][1]


def test_module_without_a_function_yields_nothing():
    assert describe_calls("x = 1 + 1") is None
