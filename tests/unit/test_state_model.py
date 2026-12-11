"""A program step is a state transition, and an impossible one must be rejected.

Bars:
  S1  pre + adds - deletes == post (consistency is checked, not assumed)
  S2  an inconsistent transition is rejected
  S3  a trace becomes a chain of transitions over the RIGHT variable
  S4  path_to_goal finds the prefix that reaches a goal state
  S5  serialisation round-trips byte-identically

The failure guarded by S3: the first version keyed state by the action's text, so
transitions read {'total = total + x': '3'} and no goal on `total` could ever match.
"""
import json
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]
for p in (PROJ, PROJ / "ravana" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ravana.language.state_model import (  # noqa: E402
    Transition, path_to_goal, transitions_from_trace)


def test_adds_and_deletes_are_derived():
    t = Transition(action="x = 2", pre={"x": "1", "y": "5"}, post={"x": "2", "y": "5"})
    assert t.adds == {"x": "2"}
    assert t.deletes == []
    assert t.is_consistent()


def test_delete_list_is_recorded():
    t = Transition(action="del y", pre={"x": "1", "y": "5"}, post={"x": "1"})
    assert t.deletes == ["y"]
    assert t.is_consistent()


def test_inconsistent_transition_is_rejected():
    bad = Transition(action="x = 2", pre={"x": "1"}, post={"x": "9"},
                     adds={"x": "2"})
    assert bad.is_consistent() is False


def test_trace_keys_on_the_variable_not_the_action():
    tr = transitions_from_trace(
        [(1, "0"), (3, "1"), (3, "3")], "total",
        {1: "total = 0", 3: "total = total + x"})
    assert [t.post for t in tr] == [{"total": "0"}, {"total": "1"}, {"total": "3"}]


def test_path_to_goal():
    tr = transitions_from_trace([(1, "0"), (3, "6"), (3, "10")], "total",
                                {1: "total = 0", 3: "total = total + x"})
    path = path_to_goal(tr, {"total": "6"})
    assert path is not None and path[-1].post["total"] == "6"
    assert path_to_goal(tr, {"total": "999"}) is None


def test_round_trip():
    t = Transition(action="x = 2", pre={"x": "1"}, post={"x": "2"}, line=7)
    row = t.to_row(subject="demo", source="trace")
    back = Transition.from_row(row)
    assert back.pre == t.pre and back.post == t.post
    assert back.adds == t.adds and back.line == t.line
    assert json.loads(json.dumps(row)) == row


def test_transition_store_is_separate_and_round_trips(tmp_path):
    from ravana.language.state_model import TransitionStore
    path = str(tmp_path / "data" / "transitions.jsonl")
    st = TransitionStore(path)
    chain = [Transition(action="total = 0", pre={}, post={"total": "0"}, line=1),
             Transition(action="total = total + x", pre={"total": "0"},
                        post={"total": "1"}, line=3)]
    assert st.add_chain(chain, "total", "trace:sum_loop") == 2

    again = TransitionStore(path)
    assert again.count() == 2
    assert again.chains()[-1].post["total"] == "1"


def test_transition_store_ignores_non_transition_rows(tmp_path):
    from ravana.language.state_model import TransitionStore
    path = tmp_path / "data" / "transitions.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text('{"kind":"proposition","subject":"water"}\n'
                    '{"kind":"transition","action":"x = 1","pre":{},"post":{"x":"1"}}\n',
                    encoding="utf-8")
    st = TransitionStore(str(path))
    assert st.count() == 1
