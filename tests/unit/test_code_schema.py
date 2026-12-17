"""Tests for brain-inspired NL code learning, schema abstraction, and synthesis."""
from __future__ import annotations

import os
import sys

from ravana.chat.code_learning import CodeLearner
from ravana.language.code_schema import (
    CodeSchemaMemory,
    abstract_function_to_schema,
    parse_nl_code_goal,
)


def _exec_fn(code: str, fn_name: str = "f"):
    ns = {}
    exec(code, ns)
    return ns[fn_name]


# ── Language Front-End: NL Goal Parser ──────────────────────────────────────

def test_parse_nl_goal_distinguishes_write_from_explain():
    g = parse_nl_code_goal("write a python function that adds two numbers")
    assert g is not None
    assert g.kind == "function"
    assert g.arity == 2
    assert g.param_types == ["number", "number"]
    assert "adds" in g.action_tokens or "add" in g.action_tokens

    assert parse_nl_code_goal("what is a function") is None
    assert parse_nl_code_goal("explain what a for loop does") is None
    assert parse_nl_code_goal("what is a loop") is None


def test_parse_nl_goal_extracts_explicit_name_and_types():
    g = parse_nl_code_goal("create a function called rev_str that reverses a string")
    assert g is not None
    assert g.explicit_name == "rev_str"
    assert g.arity == 1
    assert g.param_types == ["string"]


# ── Schema Abstraction (Alpha-Renaming / Plan Equivalence) ──────────────────

def test_alpha_equivalent_functions_share_schema_id():
    s1 = abstract_function_to_schema("def add(a, b):\n    return a + b\n")
    s2 = abstract_function_to_schema("def sum_two(x, y):\n    return x + y\n")
    assert s1 is not None and s2 is not None
    assert s1.schema_id == s2.schema_id
    assert s1.arity == 2


# ── System 2 Cold-Start Synthesis + Execution Verification + Chunking ───────

def test_system2_cold_start_synthesizes_and_chunks():
    mem = CodeSchemaMemory()
    assert len(mem.schemas) == 0

    cases = [
        ("write a python function that adds two numbers", (2, 3), 5),
        ("write a python function that returns the square of a number", (4,), 16),
        ("write a python function that returns the larger of two numbers", (2, 9), 9),
        ("write a python function that reverses a string", ("abc",), "cba"),
        ("write a python function that sums even numbers in a list", ([1, 2, 3, 4],), 6),
        ("write a python function that computes the factorial of a number", (5,), 120),
    ]
    for prompt, args, want in cases:
        goal = parse_nl_code_goal(prompt)
        assert goal is not None
        res = mem.synthesize(goal)
        assert res is not None, f"failed to synthesize: {prompt}"
        code, _schema, mode = res
        assert mode == "system2_synthesized"
        fn = _exec_fn(code, "f")
        assert fn(*args) == want

    # Soar/ACT-R chunking: verified syntheses are now stored as schemas
    assert len(mem.schemas) == len(cases)

    # Re-asking hits System 1 fast schema retrieval!
    goal_again = parse_nl_code_goal("write a python function that adds two numbers")
    res2 = mem.synthesize(goal_again)
    assert res2 is not None
    _, _, mode2 = res2
    assert mode2 == "system1_schema"


# ── Continual Learning from Taught Novel Pattern + Persistence ──────────────

def test_learner_teaches_novel_pattern_and_persists():
    learner = CodeLearner(None)
    # Teach a custom pattern NOT in _PRIMITIVE_OPS
    taught = (
        "here is a function that clamps negative numbers to zero:\n"
        "```python\n"
        "def clamp_zero(x):\n"
        "    return x if x > 0 else 0\n"
        "```"
    )
    info = learner.learn(taught, context_prose=taught)
    assert info["schemas_added"] == 1

    # Save & restore into a fresh CodeLearner
    saved = learner.to_dict()
    restored = CodeLearner(None)
    restored.load_dict(saved)

    # Ask in natural language without naming clamp_zero!
    res = restored.synthesize_from_nl(
        "write a python function that clamps negative numbers to zero"
    )
    assert res is not None
    code, _sc, mode = res
    assert mode == "system1_schema"
    fn = _exec_fn(code, "f")
    assert fn(-5) == 0
    assert fn(7) == 7


def test_extract_code_blocks_from_html_teaches_learner():
    from ravana.language.page_ingest import extract_code_blocks_from_html

    html = """
    <html><head><title>Celsius to Fahrenheit in Python</title></head>
    <body>
      <p>Here is a helper:</p>
      <pre><code>>>> def c_to_f(c):
...     return c * 9 / 5 + 32
</code></pre>
      <code>not valid python {{{</code>
    </body></html>
    """
    blocks = extract_code_blocks_from_html(html)
    assert len(blocks) == 1
    assert "def c_to_f(c):" in blocks[0]

    learner = CodeLearner(None)
    res = learner.learn(blocks[0], context_prose="Celsius to Fahrenheit in Python")
    assert res["schemas_added"] == 1
    synth = learner.synthesize_from_nl("write a python function that converts celsius to fahrenheit")
    assert synth is not None
    code, _sc, mode = synth
    assert mode == "system1_schema"
    fn = _exec_fn(code, "f")
    assert fn(0) == 32
    assert fn(100) == 212


def test_adaptive_ddm_gating_and_negative_feedback_persists():
    g = parse_nl_code_goal("write a python function that converts celsius to fahrenheit")
    assert g is not None
    assert g.arity == 1
    assert g.param_types == ["number"]

    mem = CodeSchemaMemory()
    # Cold start: should NOT false-match binary subtraction for celsius->fahrenheit
    assert mem.synthesize(g) is None

    # Negative feedback suppresses a misfired op_id for that context and persists
    mem.record_feedback("bin_add", ["combine", "widgets"], positive=False)
    saved = mem.to_dict()
    restored = CodeSchemaMemory.from_dict(saved)
    assert restored.op_stats["bin_add"]["losses"] == 1
    assert restored._is_negatively_excluded("bin_add", ["combine", "widgets"])
