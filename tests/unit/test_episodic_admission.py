"""Admission rule for the episodic candidate on "when did X happen" questions.

Built from the LoCoMo cat-2 pair that the previous rule got half right (docs/ANALYSIS_CAT2.md):

* q75 — "When did Melanie's family go on a roadtrip?" The episodic candidate matched only common cues
  ("family", "time") and carried a session-default date, while the stored fact matched "roadtrip" and
  carried the grounder-resolved 14 October. Rarity alone promoted the wrong record here.
* q54 — "When did Caroline apply to adoption agencies?" The episodic candidate matched "adoption" and
  "agencies" (both rare) and dated the event correctly, so it must still be allowed to win.

The rule therefore requires BOTH a rare cue AND a strict improvement on the pre-existing
(exact, explicit, semantic) ordering. Rarity alone cost q54 0.45 token F1; overlap alone lost q75.
"""
from __future__ import annotations

from ravana.chat.engine_reasoning import count_rare_cues, prefer_episodic_candidate


def _corpus(n_filler=40):
    return ["we talked about the family and the time we spent"] * n_filler + [
        "hey caroline, that roadtrip this past weekend was insane",
        "researching adoption agencies has been a dream",
    ]


def test_rare_cue_is_counted_and_common_cue_is_not():
    corpus = _corpus()
    assert count_rare_cues("hey caroline, that roadtrip was insane", {"family", "roadtrip"}, corpus) == 1
    assert count_rare_cues("we talked about the family", {"family", "roadtrip"}, corpus) == 0


def test_rare_cue_with_better_ordering_wins(q54_q75_pair=None):
    # q75 shape: episodic rare 1, fact rare 1, episodic ordering better -> allow
    assert prefer_episodic_candidate((1, 2, 0, 0), 1, 1, 1, 0, 0) is True


def test_no_rare_cue_never_overrides():
    # q75's losing shape: episodic matched only common cues
    assert prefer_episodic_candidate((0, 2, 0, 0), 0, 1, 1, 0, 0) is False


def test_rare_but_not_better_ordering_does_not_override():
    assert prefer_episodic_candidate((2, 2, 1, 1), 2, 1, 2, 1, 1) is False


def test_rarer_but_weaker_ordering_does_not_override():
    assert prefer_episodic_candidate((2, 1, 0, 0), 2, 1, 2, 0, 0) is False


def test_empty_episodic_text_counts_zero():
    assert count_rare_cues("", {"roadtrip"}, _corpus()) == 0
