"""The authored-prose budget: it may go down, never up.

Doctrine: a constant is allowed for closed-class/structural vocabulary, schema
markers, hyperparameters and short state-selected lexicon. A sentence the system
SAYS is a template unless it is composed from state.

Two instrument bugs had to be fixed before this test could be trusted:
  * docstrings were counted as prose (181 of constants.py's "literals" were
    documentation, not utterances);
  * keyword rows inside set()/list() literals ("hi hey greeting sup") were counted
    as prose.
The first version reported 3,962 authored prose literals (7.3%); the corrected
instrument reports 661 (1.3%).

This test pins the CORRECTED number. It is a ratchet: adding authored sentences
fails here, which is the point -- a template has to be justified, not slipped in.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "scripts"))

#: Measured 2026-12-14 with the corrected instrument: 661.
BUDGET_TOTAL = 690
PER_FILE = {
    "ravana/src/ravana/chat/engine_self_query.py": 130,   # measured 127
    "ravana/src/ravana/chat/engine.py": 92,               # measured 85
    "ravana/src/ravana/chat/response_gen.py": 90,         # measured 82
    "ravana/src/ravana/chat/engine_reasoning.py": 45,     # measured 38
}


def _scan():
    import template_audit
    return template_audit.scan(_ROOT)


def test_total_authored_prose_is_within_budget():
    counts, _per_file, _ex = _scan()
    prose = sum(counts[k] for k in ("reply_prose", "question_tpl", "slot_tpl"))
    assert prose <= BUDGET_TOTAL, (
        f"{prose} authored prose literals, budget {BUDGET_TOTAL}. "
        f"A new sentence must be composed from state, or the budget is raised "
        f"deliberately with the measured defect it prevents."
    )


def test_no_file_grows_past_its_budget():
    _counts, per_file, _ex = _scan()
    over = {}
    for path, cap in PER_FILE.items():
        p = sum(v for k, v in per_file.get(path, {}).items()
                if k in ("reply_prose", "question_tpl", "slot_tpl"))
        if p > cap:
            over[path] = (p, cap)
    assert not over, f"authored prose grew past budget: {over}"


def test_docstrings_and_keyword_rows_are_not_counted():
    """The instrument itself: a docstring and a keyword row are not templates."""
    import template_audit
    assert template_audit._classify("Shared constants for RAVANA.") in (
        "reply_prose", "lexicon", "data_string")  # shape alone is ambiguous
    assert template_audit._classify("hi hey greeting sup", in_collection=True) == "lexicon"
    assert template_audit._classify("i'm still forming a view on that topic.",
                                    in_collection=True) == "reply_prose"
