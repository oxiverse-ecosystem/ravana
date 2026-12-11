"""A fact base that cannot withdraw a wrong fact gets LESS trustworthy as it learns.

Bars encoded here:
  C1  two sources with different targets for the same (subject, relation) are
      reported as a conflict, not silently merged
  C2  a retraction removes the fact from live knowledge
  C3  the retraction SURVIVES A RESTART (the tombstone is applied at load) — the
      failure this test exists for: a delete-from-memory that comes back on reboot
  C4  restating the SAME fact from another source is not a conflict
"""
import json
import sys
import tempfile
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]
for p in (PROJ, PROJ / "ravana" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ravana.language.learned_props import LearnedProps  # noqa: E402


def _store(tmp_path):
    return LearnedProps(root=str(tmp_path))


def test_conflicting_targets_are_flagged(tmp_path):
    st = _store(tmp_path)
    st.add_sentence("basalt is found in oceanic crust", source="page-a")
    st.add_sentence("basalt is found in continental crust", source="page-b")
    conf = st.conflicts()
    key = "basalt|located_in"
    assert key in conf, conf
    assert len(conf[key]) == 2


def test_same_fact_restated_is_not_a_conflict(tmp_path):
    st = _store(tmp_path)
    st.add_sentence("basalt is found in oceanic crust", source="page-a")
    st.add_sentence("basalt is found in oceanic crust", source="page-b")
    assert st.conflicts() == {}


def test_retraction_removes_from_live_knowledge(tmp_path):
    st = _store(tmp_path)
    st.add_sentence("basalt is found in oceanic crust", source="page-a")
    n = st.retract("basalt", "located_in")
    assert n == 1
    assert st.targets_for("basalt", "located_in") == []


def test_retraction_survives_reload(tmp_path):
    # The failure this guards: retract() drops the key from memory, the row stays
    # on disk, and the next process loads the fact straight back.
    st = _store(tmp_path)
    st.add_sentence("basalt is found in oceanic crust", source="page-a")
    st.retract("basalt", "located_in", reason="source contradicted itself")

    reloaded = _store(tmp_path)
    assert reloaded.targets_for("basalt", "located_in") == []
    # The history is still on disk, which is the point: retracted, not erased.
    rows = [json.loads(l) for l in open(reloaded.path, encoding="utf-8")]
    assert any(r.get("retracted") for r in rows)


def test_tombstone_is_traceable(tmp_path):
    st = _store(tmp_path)
    st.add_sentence("basalt is found in oceanic crust", source="page-a")
    st.retract("basalt", "located_in", reason="wrong page")
    rows = [json.loads(l) for l in open(st.path, encoding="utf-8")]
    tomb = [r for r in rows if r.get("retracted")][0]
    assert tomb["reason"] == "wrong page"
    assert tomb["subject"] == "basalt"
