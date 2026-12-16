"""Two repetition budgets: fixed terms, non-repeated assertions (Phase 44).

Baseline: the same question twice returned identical text (similarity 1.000).

The design decision under test is the one the literature forces: humans CONSERVE lexis
and vary structure (structural priming OR 1.67, Mahowald et al. 2016; conceptual pacts,
Brennan & Clark 1996). So a term must never be swapped for a synonym while a fact may
not be re-asserted unchanged.
"""
import os
import sys
import tempfile

_PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_PROJ, "ravana", "src"))
sys.path.insert(0, os.path.join(_PROJ, "ravana_ml", "src"))

from ravana.chat.variety import RECENT_TURNS, SpeechLedger  # noqa: E402


def test_a_term_pact_is_never_penalised():
    sl = SpeechLedger()
    sl.note_term("biscuit", "biscuit", 1)
    sl.note_term("biscuit", "the dog", 2)      # a second naming does not move the pact
    assert sl.terms.term_for("biscuit") == "biscuit"
    assert sl.terms.reuse_weight("biscuit") == 1.0


def test_re_asserting_the_same_fact_is_detected():
    sl = SpeechLedger()
    sl.record("gravity", "Gravity is a fundamental force.", turn=5)
    assert sl.was_said("gravity", "Gravity is a fundamental force.", 6)
    # a paraphrase of the same content is the SAME fact, normalised
    assert sl.was_said("gravity", "gravity is a fundamental force", 7)


def test_the_redundancy_window_closes():
    sl = SpeechLedger()
    sl.record("gravity", "Gravity is a fundamental force.", turn=5)
    assert not sl.was_said("gravity", "Gravity is a fundamental force.",
                           5 + RECENT_TURNS + 1)


def test_different_facts_are_not_flagged():
    sl = SpeechLedger()
    sl.record("gravity", "Gravity is a fundamental force.", turn=1)
    assert not sl.was_said("gravity", "Gravity weakens with distance.", 2)


def test_repetition_rate_is_measurable():
    sl = SpeechLedger()
    sl.record("x", "same text", turn=1)
    sl.record("x", "same text", turn=2)
    assert sl.repetition_rate(turn=2) > 0.4


def test_variety_picks_an_unseen_realization_from_the_store():
    """The alternative comes from a store the system already has -- never a synonym."""
    from ravana.chat.engine import CognitiveChatEngine
    d = tempfile.mkdtemp(prefix="ravana_var_")
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              data_dir=d, user_suffix="_var")

    class _Store:
        def __init__(self):
            self.rows = [{"text": "A flood is an overflow of water."},
                         {"text": "A flood covers land that is usually dry."}]

        def alternatives(self, subject):
            return self.rows

    eng._definition_store = _Store()
    eng._last_user_input = "what is flood?"
    sl = eng._speech_ledger()
    first = "A flood is an overflow of water."
    sl.record("flood", first, turn=int(getattr(eng, "turn_count", 0) or 0))
    alt = eng._variety_alternative("flood", first)
    assert alt and alt != first, alt
    assert alt.startswith("A flood covers"), alt


def test_near_duplicate_definitions_are_skipped_and_distinct_ones_drop_similarity_below_06():
    import difflib
    import tempfile
    from ravana.chat.engine import CognitiveChatEngine

    d = tempfile.mkdtemp(prefix="ravana_var2_")
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              data_dir=d, user_suffix="_var2")

    class _MultiStore:
        def alternatives(self, subject):
            if subject == "gravity":
                return [
                    {"text": "Gravity is a fundamental force."},
                    {"text": "Gravity is the force by which a planet or other body draws objects toward its centre."},
                ]
            if subject == "quokka":
                return [{"text": "The quokka is a small macropod native to Australia."}]
            return []

    eng._definition_store = _MultiStore()
    eng._definitions["gravity"] = "Gravity is a fundamental force."
    eng._definitions["quokka"] = "The quokka is a small macropod native to Australia."

    # Multi-definition subject -> < 0.6 and no 'as before,' marker
    r1 = eng.process_turn("what is gravity?")
    r2 = eng.process_turn("what is gravity?")
    sim_multi = difflib.SequenceMatcher(None, r1.lower(), r2.lower()).ratio()
    assert sim_multi < 0.6, f"expected < 0.6 for multi-def subject, got {sim_multi:.3f}: {r1!r} vs {r2!r}"
    assert "as before" not in r2.lower()

    # Single-definition subject -> keeps 'as before,' marker
    q1 = eng.process_turn("what is a quokka?")
    q2 = eng.process_turn("what is a quokka?")
    assert "as before" in q2.lower(), f"expected marker for single-def subject, got {q2!r}"

    # Prefix-overlapping duplicate definitions must be skipped by _variety_alternative
    class _OverlapStore:
        def alternatives(self, subject):
            return [
                {"text": "A river is a natural stream of fresh water that flows on land."},
                {"text": "A river is a natural stream of fresh water that flows on land. It may run dry in summer."},
            ]

    eng._definition_store = _OverlapStore()
    eng._speech_ledger().record("river", "A river is a natural stream of fresh water that flows on land.", turn=5)
    assert eng._variety_alternative("river", "A river is a natural stream of fresh water that flows on land.") == ""
