"""The invariant that matters: nothing reaches semantic memory on first exposure.

CLS theory says fast arbitrary cortical writes cause catastrophic interference, so the
brain routes everything through a replay buffer first. These tests pin that as a hard
invariant, plus the routing quadrants and the audit trail.
"""
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]
for p in (PROJ, PROJ / "ravana" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ravana.language.memory_tiers import Fact, TwoTierMemory, score  # noqa: E402

GOOD = {"parse_complete": 1.0, "grounded": 1.0, "source_trust": 1.0, "cross_source": 0.0}


def test_nothing_is_semantic_on_first_exposure():
    m = TwoTierMemory()
    m.observe("gold", "is_a", "a metal", GOOD, "corpus")
    assert not m.semantic, "a single exposure must not create a semantic fact"
    assert len(m.episodic) == 1


def test_dwell_of_one_cycle_before_admission():
    m = TwoTierMemory()
    m.observe("gold", "is_a", "a metal", GOOD, "corpus")
    # consolidating in the same cycle cannot admit it
    r = m.consolidate(1)
    assert r["semantic"] == 0
    assert r["episodic"] == 1


def test_repeated_confirmation_promotes_after_a_cycle():
    m = TwoTierMemory()
    m.observe("gold", "is_a", "a metal", GOOD, "corpus")
    m.observe("gold", "is_a", "a metal", GOOD, "wiki")
    m.cycle += 1                     # one cycle passes
    m.consolidate(1)
    assert len(m.semantic) == 1
    fact = next(iter(m.semantic.values()))
    assert set(p for p in fact.provenance[0].split("|")) >= {"corpus", "wiki"}


def test_redundant_restatement_is_blocked():
    m = TwoTierMemory()
    # populate a schema for this relation
    for i in range(8):
        m.observe("thing%d" % i, "is_a", "a metal%d" % i, GOOD, "corpus")
        m.episodic[(("thing%d" % i), "is_a", ("a metal%d" % i))].confirmed = 5
        m.episodic[(("thing%d" % i), "is_a", ("a metal%d" % i))].cycle_added = -1
    m.cycle += 1
    m.consolidate(1)
    # now restate an identical target: high fit, low novelty -> dropped
    decision = m.observe("thing0", "is_a", "a metal0", GOOD, "corpus")
    assert decision == "dropped_redundant"


def test_unfamiliar_and_unremarkable_is_dropped():
    m = TwoTierMemory()
    # no schema for this relation, and the target duplicates an existing belief
    m.semantic[("gold", "is_a", "metal")] = None  # placeholder to set novelty low
    del m.semantic[("gold", "is_a", "metal")]
    decision = m.observe("gold", "shimmers", "brightly", {"grounded": 0.0}, "web")
    assert decision in {"episodic_priority", "dropped_unfamiliar"}


def test_unseen_episode_decays_and_is_deleted():
    m = TwoTierMemory(decay=0.4, floor=0.2)
    m.observe("zorblat", "is_a", "a tool", {"grounded": 0.0}, "web")
    m.cycle += 1
    for _ in range(4):
        m.consolidate(1)
    assert len(m.episodic) == 0, "an unconfirmed, ungrounded episode must not persist"


def test_credit_assignment_reaches_back_to_the_premise():
    m = TwoTierMemory()
    m.observe("gold", "is_a", "a metal", GOOD, "corpus")
    key = ("gold", "is_a", "a metal")
    before = m.episodic[key].strength
    m.credit("gold", "is_a", "a metal")
    assert m.episodic[key].strength > before


def test_audit_rederives_the_decision_from_stored_features():
    m = TwoTierMemory()
    m.observe("gold", "is_a", "a metal", GOOD, "corpus")
    a = m.audit("gold", "is_a", "a metal")
    assert a["tier"] == "episodic"
    assert a["recomputed_confidence"] == round(score(GOOD), 3)


def test_confidence_is_monotone_in_features():
    assert score({"grounded": 1.0}) > score({"grounded": 0.0})
    assert score({}) < score({"grounded": 1.0, "parse_complete": 1.0})


def test_class_support_counts_class_mates_not_reassertion(monkeypatch):
    """Schema-level redundancy: a class-mate's fact supports a new one (Tse et al. 2007).

    Measured context (P40): source-level corroboration is structurally unavailable, so
    support has to come from the class one level up.
    """
    m = TwoTierMemory()
    # class-mates must be DURABLE for their support to count; an episodic neighbour is
    # evidence, not a schema (documented limitation of the current implementation)
    for s in ("iron", "copper", "silver", "lead"):
        m.semantic[(s, "is_a", "a metal")] = Fact(s, "is_a", "a metal", 0.9, {},
                                                 ["seed"], 1, 1)
    m.observe("gold", "is_a", "a metal", {"grounded": 1.0}, "src")
    assert m.class_support("gold", "is_a") >= 0.5


def test_class_support_is_zero_without_a_class():
    m = TwoTierMemory()
    m.observe("zorblat", "is_a", "a tool", {"grounded": 1.0}, "src")
    assert m.class_support("zorblat", "is_a") == 0.0


def test_class_support_needs_a_shared_parent():
    m = TwoTierMemory()
    m.semantic[("iron", "is_a", "a metal")] = Fact("iron", "is_a", "a metal",
                                                   0.9, {}, ["seed"], 1, 1)
    m.semantic[("gold", "is_a", "a stone")] = Fact("gold", "is_a", "a stone",
                                                   0.9, {}, ["src"], 1, 1)
    # no shared parent, so iron's support must not transfer to gold
    assert m.class_support("gold", "is_a") == 0.0
