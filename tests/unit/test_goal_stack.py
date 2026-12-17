"""Falsifier tests for Phase 46: activation-based multi-turn goal stack."""
from __future__ import annotations

import os
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in ("ravana-v2/src", "ravana/src", "ravana_ml/src"):
    _full = os.path.join(_ROOT, _p)
    if _full not in sys.path:
        sys.path.insert(0, _full)

from ravana.chat.goal_stack import ACTIVE, COMPLETED, SUSPENDED, GoalStack


def test_interruption_suspends_and_never_deletes():
    gs = GoalStack()
    g1 = gs.open_goal("why", "rivers", turn=1)
    assert g1 is not None and g1.status == ACTIVE

    g2 = gs.open_goal("what_is", "gravity", turn=2)
    assert g2 is not None and g2.status == ACTIVE
    assert g1.status == SUSPENDED
    assert g1 in gs.goals


def test_activation_decays_and_mention_boost_reorders():
    gs = GoalStack()
    gs.open_goal("why", "rivers", turn=1)
    gs.step_turn(2, "what is gravity?")
    gs.open_goal("what_is", "gravity", turn=2)
    gs.step_turn(3, "what is basalt?")
    gs.open_goal("what_is", "basalt", turn=3)

    # Without mentioning rivers, gravity (turn 2) is more active than rivers (turn 1).
    gs.complete_active()
    assert gs.top_suspended().subject == "gravity"

    # Now mention rivers during turn 4 -> rivers gets boosted above gravity.
    gs2 = GoalStack()
    gs2.open_goal("why", "rivers", turn=1)
    gs2.step_turn(2, "what is gravity?")
    gs2.open_goal("what_is", "gravity", turn=2)
    gs2.step_turn(3, "what is basalt near rivers?")
    gs2.open_goal("what_is", "basalt", turn=3)
    gs2.complete_active()
    assert gs2.top_suspended().subject == "rivers"


def test_ablating_activation_removes_ordering():
    """Falsifier: ablating activation removes recency/mention ordering."""
    gs = GoalStack(use_activation=False)
    gs.open_goal("why", "rivers", turn=1)
    gs.step_turn(2, "what is gravity?")
    gs.open_goal("what_is", "gravity", turn=2)
    gs.step_turn(3, "what is basalt?")
    gs.open_goal("what_is", "basalt", turn=3)
    gs.complete_active()

    # With activation ablated, FIFO order returns the oldest goal ("rivers"),
    # NOT the most recently active ("gravity").
    assert gs.top_suspended().subject == "rivers"


def test_stale_goal_decays_below_threshold():
    gs = GoalStack()
    gs.open_goal("why", "rivers", turn=1)
    gs.open_goal("what_is", "gravity", turn=2)
    for t in range(3, 12):
        gs.step_turn(t, "unrelated chatter")
    gs.complete_active()
    assert gs.top_suspended() is None


def test_engine_resumes_after_digression_and_never_interrupts_open_request():
    """End-to-end falsifier (both directions):
    1. No resume fires while the user's request is open.
    2. After a 3-turn digression, an unprompted return happens within 6 turns.
    """
    from ravana.chat.engine import CognitiveChatEngine

    d = tempfile.mkdtemp(prefix="ravana_goal_")
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              data_dir=d, user_suffix="_goal")

    r1 = eng.process_turn("why do rivers flood?")
    assert "back to" not in r1.lower()

    # Digression turn 1 (open request) -> must NOT resume rivers here
    r2 = eng.process_turn("by the way, what is gravity?")
    assert "back to" not in r2.lower(), f"interrupted open request: {r2}"

    # Digression turn 2 (open request) -> must NOT resume rivers here
    r3 = eng.process_turn("is gravity a force?")
    assert "back to" not in r3.lower(), f"interrupted open request: {r3}"

    # Digression turn 3 (no new request open) -> should resume rivers
    r4 = eng.process_turn("okay, thanks")
    if "back to" not in r4.lower():
        # Allow up to 6 turns total after interruption
        r5 = eng.process_turn("got it")
        assert "back to" in r5.lower() and "rivers" in r5.lower(), (
            f"expected unprompted return to rivers within 6 turns, got: {r4!r} / {r5!r}"
        )
    else:
        assert "rivers" in r4.lower(), f"expected return to rivers, got: {r4!r}"

    # Farewell must not trigger a resume
    eng.process_turn("why do bees sting?")
    eng.process_turn("what is basalt?")
    r_bye = eng.process_turn("goodbye")
    assert "back to" not in r_bye.lower()
