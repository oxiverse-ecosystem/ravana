"""Falsifiers from docs/RESEARCH_TEMPORAL_ORDER.md, as executable tests.

Each test below is the "what would prove this mechanism wrong" line from the
research document. If one fails, the mechanism is wrong for this corpus and the
fix is not a threshold tweak — it is a different mechanism.
"""
import math

import numpy as np
import pytest

from ravana.chat.temporal_context import (
    ChronoAxis,
    DriftContext,
    EpisodeRef,
    LogTimeBank,
    OrderJudge,
    TwoChannelMatch,
)


# ── 1. drift context ────────────────────────────────────────────────────
def test_drift_stays_unit_norm_under_any_input():
    """TCM's rho exists to keep ||c|| == 1; if it drifts, recency is unbounded."""
    rng = np.random.default_rng(7)
    dc = DriftContext(dim=64, beta=0.35)
    for _ in range(200):
        v = rng.normal(size=64).astype(np.float32)
        if rng.random() < 0.1:
            v = v * 100.0          # scale must not matter: input is normalised
        dc.update(v)
        assert math.isclose(float(np.linalg.norm(dc.c)), 1.0, abs_tol=1e-4)


def test_drift_zero_input_is_a_noop():
    rng = np.random.default_rng(1)
    dc = DriftContext(dim=64)
    dc.update(rng.normal(size=64).astype(np.float32))
    before = dc.c.copy()
    dc.update(np.zeros(64, dtype=np.float32))
    assert np.allclose(before, dc.c)


def test_drift_gives_recency_ordering():
    """The context after e2 must resemble e2's code more than e1's."""
    rng = np.random.default_rng(3)
    dc = DriftContext(dim=64, beta=0.6)
    e1 = rng.normal(size=64).astype(np.float32)
    c1 = dc.c.copy()
    dc.update(e1)
    e2 = rng.normal(size=64).astype(np.float32)
    dc.update(e2)
    assert dc.similarity(e2) > dc.similarity(c1)


# ── 2. scale-invariant time ─────────────────────────────────────────────
def test_logtime_discriminability_is_ratio_not_difference():
    """Equal age RATIOS must be similarly discriminable across scales."""
    bank = LogTimeBank(tau0_s=3600.0, ratio=2.0, k=12)
    short = bank.discriminability(2 * 3600.0, 6 * 3600.0)          # 2h vs 6h
    long = bank.discriminability(2 * 86400.0, 6 * 86400.0)         # 2d vs 6d
    linear_gap_short = bank.discriminability(2 * 3600.0, 6 * 3600.0)
    linear_gap_long = bank.discriminability(2 * 86400.0, 2 * 86400.0 + 4 * 3600.0)
    # same ratio -> comparable; equal absolute gap at a different scale -> not
    assert abs(short - long) < 0.35, (short, long)
    assert long != pytest.approx(linear_gap_long, abs=0.05)
    assert linear_gap_short > linear_gap_long


def test_logtime_more_separation_means_more_discriminable():
    bank = LogTimeBank()
    near = bank.discriminability(5 * 3600.0, 5.5 * 3600.0)
    far = bank.discriminability(5 * 3600.0, 30 * 3600.0)
    assert far > near


def test_logtime_missing_age_is_zero_not_a_guess():
    bank = LogTimeBank()
    assert bank.discriminability(None, 100.0) == 0.0


# ── 3. chronotopic axis ─────────────────────────────────────────────────
def test_chrono_axis_recovers_true_order():
    """If the leading direction is uncorrelated with order, the mechanism fails."""
    rng = np.random.default_rng(11)
    dim = 16
    direction = rng.normal(size=dim)
    direction /= np.linalg.norm(direction)
    axis = ChronoAxis(dim=dim, eta=0.05, seed=1)
    codes = []
    for t in range(60):
        code = direction * (t / 60.0) + 0.15 * rng.normal(size=dim)
        axis.observe(code.astype(np.float32))
        codes.append(code)
    coords = []
    for code in codes:
        c = axis.coordinate(code.astype(np.float32))
        coords.append(c if c is not None else 0.0)
    # Spearman-free check: coords rise with time (allow small noise).
    early = float(np.mean(coords[:10]))
    late = float(np.mean(coords[-10:]))
    assert late > early


# ── 4. the decision ─────────────────────────────────────────────────────
def test_judge_uses_dates_when_present():
    judge = OrderJudge()
    a = EpisodeRef(text="samsung", age_s=10 * 86400.0, bound=True, source="s1")
    b = EpisodeRef(text="laptop", age_s=2 * 86400.0, bound=True, source="s2")
    v = judge.judge(a, b)
    assert v.order == "a_first" and v.channel == "date"
    assert v.confidence > 0


def test_judge_is_asymmetric_under_swap():
    """Swapping the arguments must flip the verdict — a symmetric judge is broken."""
    judge = OrderJudge()
    a = EpisodeRef(text="A", age_s=10 * 86400.0, bound=True)
    b = EpisodeRef(text="B", age_s=2 * 86400.0, bound=True)
    assert judge.judge(a, b).order == "a_first"
    assert judge.judge(b, a).order == "b_first"


def test_familiarity_only_option_is_named_as_a_gap_not_asserted():
    """Familiarity-only evidence must never BE the answer (Koutstaal & Schacter).

    The bound event may be placed at low confidence (the research doc's own
    recommended output: "you got the Samsung first — I have no record of which
    laptop you got"), but the unbound option may only appear as a named gap.
    """
    judge = OrderJudge()
    a = EpisodeRef(text="samsung galaxy s22", age_s=10 * 86400.0,
                   bound=True, source="s1")
    b = EpisodeRef(text="dell xps 13", age_s=None, bound=False,
                   familiarity=0.8)
    v = judge.judge(a, b)
    assert v.order == "a_first"          # the BOUND side is placed
    assert v.confidence <= 0.25          # ... and it says how sure it is
    assert "dell xps 13" in v.partial    # the unbound side is a gap
    # the reverse argument order must not promote the unbound option
    v2 = judge.judge(b, a)
    assert v2.order == "b_first"
    assert "dell xps 13" in v2.partial


def test_judge_without_any_signal_is_unknown_not_a_guess():
    judge = OrderJudge()
    v = judge.judge(EpisodeRef(text="x"), EpisodeRef(text="y"))
    assert v.order == "unknown" and v.channel == "none"


# ── 5. two-channel matching ─────────────────────────────────────────────
def test_familiarity_alone_can_never_assert():
    m = TwoChannelMatch(min_recollection=0.35)
    assert not m.assertable(recollection=0.0, familiarity=0.9,
                            has_source=True)
    assert not m.assertable(recollection=0.5, familiarity=0.5,
                            has_source=False)
    assert m.assertable(recollection=0.6, familiarity=0.3, has_source=True)


def test_recollection_discriminates_more_sharply_than_familiarity():
    """A shared rare feature separates the right episode far better than gist.

    Same cue against two episodes: one where the discriminating term is bound,
    one where only the category term is. Familiarity ranks them 2:1; the
    recollection channel must separate them much more sharply, which is what
    lets a bound episode be asserted while a category mate is not.
    """
    idf = {"laptop": 1.0, "xps": 6.0, "new": 1.0}
    m = TwoChannelMatch(idf=idf)
    cue = ["xps", "new"]
    rec_right, fam_right = m.score(cue, ["xps", "new"])
    rec_gist, fam_gist = m.score(cue, ["laptop", "new"])
    assert rec_right > rec_gist
    assert (rec_right / max(1e-9, rec_gist)) > (fam_right / max(1e-9, fam_gist))
    # the gist match is familiarity-only: it must not be assertable
    assert not m.assertable(rec_gist, fam_gist, has_source=True)
