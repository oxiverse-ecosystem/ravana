"""Definitions are append-only candidates, selected at read time.

The defect this replaces: `self._definitions[k] = v` was destructive, so a
re-learn could replace a good value with a merely plausible one -- measured, a
web round replaced "Quartz is a hard mineral composed of silica" with a fragment
of another discussion that scored higher on the quality heuristic.

Reinforcement is the second half of the requirement: repeating a value is
evidence, and evidence accumulates instead of overwriting. A chat taught value
carries testimony weight, so one user statement outranks several web repeats
until the repetition is substantial and better shaped.
"""
import os
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))

from ravana.language.definition_store import (  # noqa: E402
    DefinitionStore, DefinitionView)


def _store(**kw):
    def q(t):
        return 1.0 if t.lower().startswith("quartz is a") else 0.5
    return DefinitionStore(tempfile.mkdtemp(), quality_fn=q)


def test_better_value_is_not_destroyed_by_a_worse_one():
    st = _store()
    st.add("quartz", "Quartz is a hard mineral composed of silica", source="web")
    st.add("quartz", "quartz is formed by crystallizing from molten magma",
           source="web")
    assert st.best("quartz") == "Quartz is a hard mineral composed of silica"
    assert len(st.alternatives("quartz")) == 2      # both kept


def test_reinforcement_eventually_wins():
    st = _store()
    st.add("quartz", "Quartz is a hard mineral composed of silica", source="web")
    for _ in range(6):
        st.add("quartz", "quartz is formed by crystallizing from molten magma",
               source="web")
    assert st.best("quartz") == "quartz is formed by crystallizing from molten magma"


def test_chat_testimony_outweighs_repetition():
    st = _store()
    st.add("quartz", "quartz is formed by crystallizing from molten magma",
           source="web")
    for _ in range(3):
        st.add("quartz", "quartz is formed by crystallizing from molten magma",
               source="web")
    st.add("quartz", "Quartz is a hard mineral composed of silica", source="chat")
    assert st.best("quartz") == "Quartz is a hard mineral composed of silica"


def test_retraction_withdraws_without_deleting():
    st = _store()
    st.add("quartz", "Quartz is a hard mineral", source="web")
    st.add("quartz", "quartz is formed by crystallizing", source="web")
    st.retract("quartz", "Quartz is a hard mineral")
    assert st.best("quartz") == "quartz is formed by crystallizing"
    assert all("hard mineral" not in a["text"] for a in st.alternatives("quartz"))


def test_view_writes_through_append_only():
    st = _store()
    view = DefinitionView(st, st.view())
    view["quartz"] = "Quartz is a hard mineral"
    view["quartz"] = "quartz is formed by crystallizing"
    assert view["quartz"] == "Quartz is a hard mineral"
    assert len(st.alternatives("quartz")) == 2


def test_selection_survives_reload():
    d = tempfile.mkdtemp()

    def q(t):
        return 1.0 if t.lower().startswith("quartz is a") else 0.5

    st = DefinitionStore(d, quality_fn=q)
    st.add("quartz", "Quartz is a hard mineral", source="web")
    st.add("quartz", "quartz is formed by crystallizing", source="web")
    again = DefinitionStore(d, quality_fn=q)
    assert again.best("quartz") == "Quartz is a hard mineral"
    assert len(again.alternatives("quartz")) == 2
