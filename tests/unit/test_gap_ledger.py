"""A gap must survive the turn that noticed it (Phase 43).

Baseline: `InformationGapTracker.mark_asked` POPPED the gap from the queue, so a gap
existed for exactly one turn. Measured: the agent asked nothing, `pending_gaps` was
null, and "what were you going to ask me?" got "hello. we were on quokka."

The refutation conditions, stated before the code:
* ask-rate must be non-monotonic in knowledge (`p(1-p)`), peaking at half-knowledge;
* a gap with no learning progress must be demoted, not re-asked;
* a second attempt must NOT reuse the first attempt's surface form.
"""
import math
import os
import sys
import tempfile

_PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_PROJ, "ravana", "src"))

from ravana.chat.gap_ledger import (  # noqa: E402
    ASKED, DORMANT, GapLedger, GapRecord,
)


def _ledger():
    return GapLedger(path=os.path.join(tempfile.mkdtemp(prefix="ravana_gap_"), "gaps.json"))


def test_a_gap_survives_the_turn_that_asked_about_it():
    lg = _ledger()
    lg.register("basalt", turn=3)
    lg.mark_asked("basalt", turn=3, form="what is basalt?")
    # the whole defect: the old tracker popped it here
    assert "basalt" in lg.gaps
    assert lg.gaps["basalt"].status == ASKED
    assert lg.last_asked() is not None
    assert "basalt" in lg.summary()


def test_the_gap_curve_peaks_at_half_knowledge():
    """p(1-p): a total unknown and a near-known are both weaker than half-known."""
    low = GapRecord(term="a", p_know=0.05).gap_magnitude()
    mid = GapRecord(term="b", p_know=0.5).gap_magnitude()
    high = GapRecord(term="c", p_know=0.95).gap_magnitude()
    assert mid > low and mid > high, (low, mid, high)


def test_no_learning_progress_demotes_instead_of_re_asking():
    lg = _ledger()
    lg.register("flurbex", turn=0)
    for _ in range(3):
        lg.record_touch("flurbex", 0.0)
    assert lg.gaps["flurbex"].status == DORMANT
    assert lg.next_ask(turn=99) is None, "a dead gap was offered again"


def test_progress_keeps_a_gap_alive():
    lg = _ledger()
    lg.register("basalt", turn=0)
    lg.record_touch("basalt", 0.6)
    assert lg.gaps["basalt"].status != DORMANT
    assert lg.gaps["basalt"].p_know > 0.35


def test_a_non_answer_advances_the_ladder_and_spaces_the_retry():
    lg = _ledger()
    lg.register("basalt", turn=0)
    lg.mark_asked("basalt", turn=0, form="what is basalt?")
    lg.on_non_answer("basalt", turn=1)
    g = lg.gaps["basalt"]
    assert g.rung == 1
    assert g.due_at > 1, "the retry was not spaced"
    # and it must not be offered on the very next turn
    assert lg.next_ask(turn=2) is None


def test_the_second_attempt_must_differ_in_surface_form():
    lg = _ledger()
    lg.register("basalt", turn=0)
    lg.mark_asked("basalt", turn=0, form="what is basalt?")
    lg.on_non_answer("basalt", turn=1)
    g = lg.gaps["basalt"]
    g.status = "open"
    g.due_at = 0
    # give it a priority above the threshold so only the FORM rule can refuse it
    g.salience, g.lp_hat, g.attempts = 2.0, 1.0, 0
    # same form -> refused
    assert lg.next_ask(turn=50, form_fn=lambda _g: "what is basalt?") is None
    # different form -> offered
    assert lg.next_ask(turn=50, form_fn=lambda _g: "is basalt a rock?") is not None


def test_pursuit_budget_ends_in_dormancy():
    lg = _ledger()
    lg.register("basalt", turn=0)
    for t in range(4):
        lg.mark_asked("basalt", turn=t)
        lg.on_non_answer("basalt", turn=t)
    assert lg.gaps["basalt"].status == DORMANT
    assert lg.next_ask(turn=100) is None


def test_a_closed_gap_is_not_reopened_by_seeing_the_term_again():
    lg = _ledger()
    lg.register("basalt", turn=0)
    lg.close("basalt", by="answered")
    assert lg.register("basalt", turn=5) is None
    assert lg.gaps["basalt"].status == "closed"


def test_the_ledger_survives_a_reload():
    d = tempfile.mkdtemp(prefix="ravana_gap2_")
    path = os.path.join(d, "gaps.json")
    lg = GapLedger(path=path)
    lg.register("basalt", turn=2)
    lg.mark_asked("basalt", turn=2, form="what is basalt?")
    lg2 = GapLedger(path=path)
    assert "basalt" in lg2.gaps
    assert lg2.gaps["basalt"].status == ASKED
    assert lg2.gaps["basalt"].forms == ["what is basalt?"]


def test_affect_propensity_gates_the_ask():
    """Curiosity follows appraisal: a suppressed state asks nothing."""
    lg = _ledger()
    lg.register("basalt", turn=0)
    lg.gaps["basalt"].due_at = 0
    assert lg.next_ask(turn=10, propensity=0.0) is None
    assert lg.next_ask(turn=10, propensity=1.0) is not None


def test_counters_and_stats_track_lifecycle_and_mid_pknow_peak():
    lg = _ledger()
    lg.register("total_unknown", turn=0, p_know=0.02)
    lg.register("mid_gap", turn=0, p_know=0.50)
    lg.register("near_known", turn=0, p_know=0.95)
    pick = lg.next_ask(turn=0)
    assert pick is not None and pick.term == "mid_gap"
    lg.mark_asked("mid_gap", turn=0, form="what is mid_gap?")
    lg.close("near_known", by="answered")
    for t in range(1, 3):
        lg.on_non_answer("total_unknown", turn=t)
    st = lg.stats(turn=3)
    assert st["counters"] == {"opened": 3, "asked": 1, "closed": 1, "dormant": 1}
    assert st["asked_buckets"]["mid"] == 1
    assert st["asked_buckets"]["low"] == 0
    assert st["asked_buckets"]["high"] == 0
