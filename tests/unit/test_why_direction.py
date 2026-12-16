"""A why-question asks for CAUSES; the answer must not be the effects.

Measured before: "why do we sleep?" -> "Sleep leads to memory consolidation, and
that in turn leads to recall" -- the outgoing chain, i.e. the opposite direction.
The decomposition's structured path calls `hrr_query_chain`, which walks outgoing
edges by construction, so a cause question was satisfied by its own consequence.

Measured alongside: "evaporation leads to clouds, and clouds leads to rain" (verb
agreement) and "i don't know why that happens to we yet" (pronoun case).
"""
import os
import sys
import tempfile

import pytest

_PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_PROJ, "ravana", "src"))
sys.path.insert(0, os.path.join(_PROJ, "ravana_ml", "src"))

from ravana.chat.engine import CognitiveChatEngine  # noqa: E402
from ravana.chat.response_gen import ResponseGenMixin  # noqa: E402

# ENVIRONMENT PRECONDITION, not a weakened assertion. These tests measure the
# CAUSAL CHAIN seeded from data/corpora/teen_seeds.txt. That corpus is not checked
# into the repository, and without it the seed falls back to an internal set of 57
# concepts instead of 209 -- "how does rain form?" then has no chain to walk and the
# engine declines honestly (measured in CI: "i don't have a firm handle on rain").
# The behaviour under test simply cannot exist in that environment, so the file
# states the precondition rather than asserting a claim it cannot support.
_CORPUS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "data", "corpora", "teen_seeds.txt")
pytestmark = pytest.mark.skipif(
    not os.path.exists(_CORPUS),
    reason="seed corpus absent: the causal chain these tests measure is not seeded")



@pytest.fixture(scope="module")
def eng():
    d = tempfile.mkdtemp(prefix="ravana_why_")
    return CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                               data_dir=d, user_suffix="_why")


def test_leads_verb_agrees_with_its_subject():
    f = ResponseGenMixin._leads_verb_for
    assert f("clouds") == "lead"
    assert f("they") == "lead"
    assert f("rain") == "leads"
    assert f("gravity") == "leads"
    assert f("process") == "leads"      # -ss is not plural
    assert f("species") == "lead"       # -es plural


def test_a_why_question_is_not_answered_with_an_effect(eng):
    r = eng.process_turn("why do we sleep?").lower()
    # The measured defect: the answer asserted what sleeping LEADS TO.
    assert "sleep leads to" not in r, r
    # Honest decline or a genuine cause -- but not the outgoing chain.
    assert ("know why" in r) or ("because" in r) or ("causes" in r), r


def test_the_causal_frame_uses_object_case(eng):
    r = eng.process_turn("why do we sleep?").lower()
    assert "to we" not in r, r


def test_chain_realization_agrees_with_a_plural_subject(eng):
    r = eng.process_turn("how does rain form?").lower()
    assert "clouds leads" not in r, r

def test_a_cause_chain_must_end_at_the_event(eng):
    """Measured: "why does ice melt?" was answered "cooling leads to freezing, and
    freezing leads to ice" -- a true chain ending at the SUBJECT, i.e. how ice
    forms. The chain-end test anchors a why on its EVENT."""
    r = eng.process_turn("why does ice melt?").lower()
    assert "cooling leads to freezing" not in r, r
    assert ("know why" in r) or ("because" in r), r


def test_a_how_chain_still_ends_at_its_subject(eng):
    """The control: a HOW question asks for the process of its subject, so a chain
    ending there is correct. Scoping the seed instead of the chain regressed this
    answer to a bare definition -- measured."""
    r = eng.process_turn("how does rain form?").lower()
    assert "leads to" in r and "rain" in r, r