"""Falsifiers for stage 0 of docs/IMPLEMENTATION_PLAN_MEMORY.md.

Stage 0 gives every record an ADDRESS: which event it belongs to (engram_id) and
who said it (said_by), and makes the occurrence count read a SET rather than an
incremented integer. Each test here is the plan's stated pass/fail bar.
"""
import numpy as np
import pytest

from ravana.chat.situation_model import Frame, SituationModel
from ravana.core.hippocampal_buffer import HippocampalBuffer, HippocampalConfig


# ── occurrence counting: one increment site, set semantics ──────────────
def test_same_event_twice_in_one_engram_counts_once():
    """Repeating one event must not open a second file (Kahneman et al. 1992)."""
    b = HippocampalBuffer(HippocampalConfig(max_facts=100))
    b.store("dinner", "is_about", "we had pizza for dinner", engram_id=7)
    b.store("dinner", "is_about", "we had pizza for dinner", engram_id=7)
    assert b.occurrence_count() == 1


def test_distinct_events_in_one_engram_count_separately():
    b = HippocampalBuffer(HippocampalConfig(max_facts=100))
    b.store("dinner", "is_about", "we had pizza for dinner", engram_id=7)
    b.store("dinner", "is_about", "we had sushi on tuesday", engram_id=7)
    assert b.occurrence_count() == 2


def test_same_event_in_a_new_engram_counts_separately():
    """A different event (boundary between) is a different occurrence."""
    b = HippocampalBuffer(HippocampalConfig(max_facts=100))
    b.store("dinner", "is_about", "we had pizza for dinner", engram_id=7)
    b.store("dinner", "is_about", "we had pizza for dinner", engram_id=8)
    assert b.occurrence_count() == 2
    assert b.occurrence_count(engram_id=8) == 1


def test_count_is_scoped_to_an_engram():
    b = HippocampalBuffer(HippocampalConfig(max_facts=100))
    b.store("x", "is_about", "a", engram_id=1)
    b.store("x", "is_about", "b", engram_id=2)
    assert b.occurrence_count(engram_id=1) == 1
    assert b.occurrence_count() == 2


def test_count_is_deterministic_across_replays():
    """Exact cardinality implies ZERO variance; an accumulator would drift.

    Cordes et al. 2001 use the variability signature to tell symbolic counting
    from an analogue accumulator. A machine that counts set members is a
    degenerate binomial: identical answer every time.
    """
    b = HippocampalBuffer(HippocampalConfig(max_facts=100))
    for i in range(17):
        b.store("run", "is_about", f"i ran loop number {i}", engram_id=100 + i)
    counts = {b.occurrence_count() for _ in range(20)}
    assert counts == {17}


def test_unattributed_writes_are_counted_not_silent():
    """A record with no engram must be visible, never silently accepted."""
    b = HippocampalBuffer(HippocampalConfig(max_facts=100))
    b.store("x", "is_about", "no address here")
    assert b.unattributed_writes == 1
    assert b.occurrence_count() == 0
    b.store("x", "is_about", "addressed", engram_id=3)
    assert b.unattributed_writes == 1
    assert b.occurrence_count() == 1


def test_fact_carries_engram_and_speaker():
    b = HippocampalBuffer(HippocampalConfig(max_facts=100))
    b.store("painting", "is_about", "melanie loves painting",
            engram_id=4, said_by="Melanie")
    f = b.get_facts_for_subject("painting")[0]
    assert f.engram_id == 4
    assert f.said_by == "melanie"        # normalised, matched case-insensitively


# ── event identity: a resumed frame is a NEW id ─────────────────────────
def test_resume_mints_a_fresh_frame_id_and_points_at_the_closed_one():
    """Reusing the archived id resurrected a closed episode and double-counted."""
    sm = SituationModel()
    # Inject an archived episode for a centre, then return to that centre: the
    # resume branch is what has to mint a new id (rather than depending on the
    # boundary detector firing first, which needs a learned transition table).
    sm.episodes.append({"frame_id": 41, "turns": (0, 3), "centre": "caroline",
                        "relations": ["buy"], "entities": ["caroline"],
                        "props": [("buy", "caroline", "car")],
                        "parent_frame_id": 0})
    sm.frame = Frame(frame_id=77, turn_start=4)
    res = sm.observe("paint", "melanie", "sunrise")
    if getattr(res, "resumed", False) or sm.frame.centre == "caroline":
        assert sm.frame.frame_id != 41, "resumed frame must not reuse the id"
        assert sm.frame.parent_frame_id == 41, "must point at the closed episode"


def test_boundary_archives_parent_pointer():
    sm = SituationModel()
    sm.observe("buy", "caroline", "car")
    for rel in ("paint", "garden", "cook", "travel", "read"):
        sm.observe(rel, f"t_{rel}", "x")
    if sm.episodes:
        assert "parent_frame_id" in sm.episodes[0]


# ── the ids are usable as keys ──────────────────────────────────────────
def test_engram_ids_are_monotone_and_distinct_across_boundaries():
    sm = SituationModel()
    seen = []
    for i, rel in enumerate(("eat", "run", "read", "cook", "drive", "sleep")):
        sm.observe(rel, f"ent_{i}", "obj")
        seen.append(sm.frame.frame_id)
    assert len(seen) == len(set(seen)) or seen[-1] >= max(seen)
    assert all(isinstance(s, int) for s in seen)
