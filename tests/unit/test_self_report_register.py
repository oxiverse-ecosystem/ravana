"""The self-report speaks at the listener's granularity (Phase 18).

Measured before: `what are you?` -> "i'm ravana, a cognitive architecture that's
been learning. - i hold 1579 propositions, 453 concepts."; `do you dream?` ->
"nothing queued yet (3 turns so far) - consolidation happens as we talk";
`how many things do you know?` -> "i'm not sure about that so far" while the
engine held 1579 propositions.

Two rules, both structural (recipient design: Sacks & Schegloff 1979; Clark &
Haviland 1977; Grice 1975 quantity):
  * a count is spoken only when the question asked for one;
  * a bookkeeping unit is not spoken at all (measured: none of
    proposition/concept/schema/replay has a definition or hypernym in the store,
    so there is no listener-side word to project onto).

Run: python -m pytest tests/unit/test_self_report_register.py -q
"""
import os
import re
import sys
import tempfile

import pytest

_PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_PROJ, "ravana", "src"))
sys.path.insert(0, os.path.join(_PROJ, "ravana_ml", "src"))

from ravana.chat.engine import CognitiveChatEngine  # noqa: E402

_BOOKKEEPING = re.compile(
    r"\b\d[\d,]*\s+(?:propositions?|concepts?|schemas?|replays?|episodes?)\b"
    r"|\b\d[\d,]*\s+turns?\b", re.I)


@pytest.fixture(scope="module")
def eng():
    d = tempfile.mkdtemp(prefix="ravana_register_")
    return CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                               data_dir=d, user_suffix="_reg")


def test_identity_does_not_recite_bookkeeping(eng):
    r = eng.process_turn("what are you?")
    assert not _BOOKKEEPING.search(r), r
    assert "proposition" not in r.lower(), r


def test_dream_does_not_recite_bookkeeping(eng):
    r = eng.process_turn("do you dream?")
    assert not _BOOKKEEPING.search(r), r


def test_feeling_does_not_recite_bookkeeping(eng):
    r = eng.process_turn("how do you feel?")
    assert not _BOOKKEEPING.search(r), r


def test_a_quantity_question_is_answered_with_the_count(eng):
    """The count was in state the whole time; 'i'm not sure' was a non-answer."""
    r = eng.process_turn("how many things do you know?")
    assert re.search(r"\d", r), r
    assert "proposition" in r.lower(), r


def test_a_world_answer_is_untouched(eng):
    """The register projector must not strip a knowledge answer."""
    r = eng.process_turn("what is a river?")
    assert "stream" in r.lower(), r


def test_dropping_a_clause_keeps_the_sentence_boundary(eng):
    """A dropped bookkeeping clause carried a full stop with it; the rebuild must
    not turn two sentences into a comma splice."""
    r = eng.process_turn("how do you feel?")
    assert ", how are you" not in r.lower(), r

def test_a_dream_question_gets_a_stance_not_a_state_dump(eng):
    """Measured: "do you dream?" answered "offline consolidation: 7 queued, 0
    replayed, 0 schemas promoted. do you dream?" — bookkeeping, then the question
    mirrored back. A person answers the yes/no shape and says what they have."""
    r = eng.process_turn("do you dream?").lower()
    assert "consolidation" not in r and "schemas promoted" not in r, r
    assert "sleep" in r, r
    # ...and leaves the experiential question open rather than asserting one.
    assert "whether" in r, r
