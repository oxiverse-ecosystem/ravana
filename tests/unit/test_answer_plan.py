"""Falsifiers for stage 1 (docs/IMPLEMENTATION_PLAN_MEMORY.md barrier 1).

The module's central claim: a value must be COMPUTED or ABSENT, and dispatch is on
closed-class interrogative features rather than on question wording. Each test is
one of the plan's stated bars.
"""
from datetime import date

import pytest

from ravana.chat import answer_plan as ap


# ── dispatch is feature-keyed, not wording-keyed ───────────────────────
@pytest.mark.parametrize("q,expect", [
    ("How many times did I fix the fence?", ap.CARDINALITY),
    ("how much did I spend on the fence", ap.CARDINALITY),
    ("How long did it take to fix the fence?", ap.DURATION),
    ("how often do I water the plants", ap.DURATION),
    ("When did I fix the fence?", ap.INTERVAL),
    ("what date did I fix the fence", ap.INTERVAL),
    ("Who did I meet first?", ap.ENTITY),
    ("Is the fence fixed?", ap.TRUTH),
    ("did I fix the fence", ap.TRUTH),
])
def test_dispatch_maps_features_to_value_types(q, expect):
    assert ap.dispatch(q).target_type == expect


def test_dispatch_does_not_depend_on_the_head_noun():
    """Held-out phrasing with the same features must dispatch identically."""
    a = ap.dispatch("How many times did I rewire the greenhouse?")
    b = ap.dispatch("How many times did I fix the fence?")
    assert a.target_type == b.target_type == ap.CARDINALITY


# ── cardinality: identity, members, invariants ──────────────────────────
def test_cardinality_requires_members_for_an_exact_count():
    with pytest.raises(ValueError):
        ap.Cardinality(n=3)
    with pytest.raises(ValueError):
        ap.Cardinality(n=2, members=("a", "a"))     # 2 != distinct 1


def test_counting_dedupes_by_event_identity_not_by_text():
    plan = ap.dispatch("How many times did I fix the fence?")
    occ = [(("engram1", "fixed the fence"), "i fixed the fence"),
           (("engram1", "fixed the fence"), "i fixed the fence")]   # same identity
    out = ap.evaluate_cardinality(plan, occ, match="fence")
    assert out.value.n == 1


def test_same_words_in_a_new_engram_is_a_second_occurrence():
    plan = ap.dispatch("How many times did I fix the fence?")
    occ = [(("engram1", "fixed the fence"), "i fixed the fence"),
           (("engram2", "fixed the fence"), "i fixed the fence")]
    assert ap.evaluate_cardinality(plan, occ, match="fence").value.n == 2


def test_count_with_no_members_is_unbound_not_zero():
    """Zero would be a claim about the world; unbound is a claim about the store."""
    plan = ap.dispatch("How many times did I fix the fence?")
    out = ap.evaluate_cardinality(plan, [], match="fence")
    assert not out.bound
    assert out.value is ap.UNBOUND


def test_count_respects_a_date_scope():
    plan = ap.dispatch("How many times did I fix the fence in June?")
    occ = [("e1", "fence work"), ("e2", "fence work"), ("e3", "fence work")]
    dates = {"e1": date(2023, 6, 2), "e2": date(2023, 6, 20),
             "e3": date(2023, 4, 1)}
    out = ap.evaluate_cardinality(plan, occ, match="fence",
                                  since=date(2023, 6, 1),
                                  until=date(2023, 6, 30), dates=dates)
    assert out.value.n == 2


# ── calendar arithmetic (public invariants, not answers) ────────────────
def test_weekday_before_is_strictly_before():
    anchor = date(2023, 5, 25)                     # a Thursday
    assert anchor.weekday() == 3
    assert ap.weekday_before(anchor, "sunday") == date(2023, 5, 21)
    # the anchor's own weekday must step back a full week
    assert ap.weekday_before(anchor, "thursday") == date(2023, 5, 18)


def test_weekday_after_is_strictly_after():
    anchor = date(2023, 5, 25)
    assert ap.weekday_after(anchor, "sunday") == date(2023, 5, 28)
    assert ap.weekday_after(anchor, "thursday") == date(2023, 6, 1)


def test_unknown_weekday_stays_unbound():
    plan = ap.dispatch("When did I fix the fence?")
    out = ap.evaluate_interval_relation(plan, anchor=date(2023, 5, 25),
                                        weekday="notaday")
    assert not out.bound


def test_interval_label_reproduces_the_relation_not_just_the_date():
    """The measured near-miss: gold 'The sunday before 25 May 2023'."""
    plan = ap.dispatch("When did I fix the fence?")
    out = ap.evaluate_interval_relation(plan, anchor=date(2023, 5, 25),
                                        weekday="sunday")
    assert out.value.start == date(2023, 5, 21)
    assert "sunday" in out.value.label and "before" in out.value.label


# ── duration and truth ─────────────────────────────────────────────────
def test_duration_computes_the_span_exactly():
    plan = ap.dispatch("How long did it take?")
    out = ap.evaluate_duration(plan, start=date(2023, 5, 1), end=date(2023, 5, 9))
    assert isinstance(out.value, ap.Measure)
    assert out.value.value == 8 and out.value.unit == "day"
    assert ap.realize(out) == "8 days"


def test_truth_without_a_witness_is_unbound_not_false():
    plan = ap.dispatch("Is the fence fixed?")
    out = ap.evaluate_truth(plan, predicate_holds=None)
    assert not out.bound
    out2 = ap.evaluate_truth(plan, predicate_holds=False, witness="no record")
    assert out2.bound and out2.value.value is False


# ── realization: terse and factual ─────────────────────────────────────
def test_realize_is_terse_and_factual():
    plan = ap.dispatch("How many times did I fix the fence?")
    out = ap.evaluate_cardinality(plan, [(("e1", "x"), "i fixed the fence")],
                                  match="fence")
    assert ap.realize(out) == "1 time"
    out3 = ap.evaluate_cardinality(
        plan, [(("e1", "x"), "a"), (("e2", "y"), "b"), (("e3", "z"), "c")],
        match="")
    assert ap.realize(out3) == "3 times"


def test_realize_unbound_names_the_gap():
    plan = ap.dispatch("How many times did I fix the fence?")
    plan.restrictor["head"] = "the fence"
    assert "no record" in ap.realize(plan)
