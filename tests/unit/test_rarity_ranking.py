"""Rarity-weighted ranking of dated facts for "when did X happen" questions.

Measured motivation (docs/ANALYSIS_CAT2.md, q75): raw cue overlap ranked Melanie's camping turn from
session 6 above the roadtrip turn, even though the roadtrip fact already carried the correctly resolved
date (14 October against a 20 October session). The cue that identifies an event is the one almost no
fact shares; the cue every fact shares identifies nothing.
"""
from __future__ import annotations

from ravana.chat.engine_reasoning import rank_facts_by_rarity


class Fact:
    def __init__(self, object_, absolute_date=None):
        self.object = object_
        self.absolute_date = absolute_date


def _overlap(cues):
    # Occurrence counts, like the engine's _text_cue_score: a tie on rare cues must be broken by how
    # much of the text actually matches, not by input order.
    return lambda f: sum((f.object or "").lower().count(c) for c in cues)


def test_rare_cue_outranks_a_fact_with_more_common_cues():
    cues = {"family", "roadtrip"}
    camping = Fact("melanie's family loved the camping trip last year")
    roadtrip = Fact("that roadtrip this past weekend was insane")
    others = [Fact("melanie's family had a great time"), Fact("family dinner was fun")]
    facts = [camping, roadtrip] + others
    ranked = rank_facts_by_rarity(facts, cues, _overlap(cues))
    assert ranked[0] is roadtrip


def test_ties_fall_back_to_raw_overlap():
    cues = {"camping", "trip"}
    short = Fact("camping trip")
    long_ = Fact("camping trip, then another camping trip by the lake")
    ranked = rank_facts_by_rarity([short, long_], cues, _overlap(cues))
    assert ranked[0] is long_


def test_all_cues_common_preserves_overlap_order():
    cues = {"picnic"}
    a = Fact("picnic")
    b = Fact("picnic picnic in the park with everyone")
    ranked = rank_facts_by_rarity([a, b], cues, _overlap(cues))
    assert ranked[0] is b


def test_empty_inputs_are_safe():
    assert rank_facts_by_rarity([], {"x"}, lambda f: 0) == []
    f = Fact("something")
    assert rank_facts_by_rarity([f], set(), lambda _: 0) == [f]
