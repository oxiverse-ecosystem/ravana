"""Eviction policy falsifiers (stage 3, docs/IMPLEMENTATION_PLAN_MEMORY.md barrier 5).

The old rule deleted the OLDEST fact when the buffer overflowed — recency-as-
deletion, which no cited account supports and which measurably lost LoCoMo session
1 (419 turns against `max_facts=50`). These tests pin the replacement policy:
redundant first, then low-salience, then least-distinctive, then oldest.
"""
from ravana.core.hippocampal_buffer import HippocampalBuffer, HippocampalConfig


def _buf(cap: int) -> HippocampalBuffer:
    return HippocampalBuffer(HippocampalConfig(max_facts=cap, decay_turns=1000))


def test_an_early_distinctive_fact_survives_a_flood_of_redundant_ones():
    """The measured failure: session 1 is evicted before the questions arrive."""
    b = _buf(20)
    b.store("guitar", "is_about", "caroline started guitar lessons in may")
    for i in range(40):
        # 40 near-duplicates of ONE fact: all share 'pottery camping melanie weekend'
        b.store(f"pottery{i}", "is_about",
                "melanie loves pottery camping melanie weekend", engram_id=1)
    objs = [f.object for f in b._all_facts]
    assert any("guitar lessons" in o for o in objs), (
        "the early distinctive fact was evicted by redundant company")


def test_redundant_facts_are_dropped_before_distinct_ones():
    b = _buf(10)
    for i in range(6):
        b.store(f"distinct{i}", "is_about",
                f"unique topic number {i} with words{i} distinct{i} content")
        b.advance_turn()
    for i in range(10):
        b.store(f"dup{i}", "is_about",
                "melanie pottery camping weekend melanie pottery")
        b.advance_turn()
    kept = [f.object for f in b._all_facts]
    assert sum(1 for o in kept if o.startswith("unique topic")) == 6, kept
    assert sum(1 for o in kept if o.startswith("melanie pottery")) <= 4


def test_user_self_disclosure_survives_over_equal_aged_non_user_fact():
    b = _buf(6)
    b.store("cat", "is_about", "my cat is named pixel and she is grey",
            user_fact=True)
    for i in range(10):
        b.store(f"other{i}", "is_about",
                f"unrelated remark number {i} about the weather today")
    objs = [f.object for f in b._all_facts]
    assert any("pixel" in o for o in objs)


def test_recency_is_only_the_last_tiebreak():
    """With all facts distinct and equally salient, the oldest still goes first."""
    b = _buf(5)
    for i in range(9):
        b.store(f"s{i}", "is_about", f"topic{i} alpha{i} beta{i} gamma{i} delta{i}")
        b.advance_turn()                      # trimming happens on turn advance
    kept = sorted(f.turn_number for f in b._all_facts)
    assert kept == [4, 5, 6, 7, 8], kept        # the four oldest went


def test_engram_and_speaker_survive_a_state_roundtrip():
    b = _buf(20)
    b.store("painting", "is_about", "melanie loves painting", engram_id=7,
            said_by="melanie")
    state = b.get_state()
    b2 = _buf(20)
    b2.set_state(state)
    f = b2._all_facts[0]
    assert f.engram_id == 7 and f.said_by == "melanie"
    assert b2.occurrence_count() == 1
