"""Tests for event-time binding, anaphora carry, and quote-faithful options.

Design: docs/RESEARCH_EVENT_TIME_BINDING.md (falsifiers in § 3).
"""
from datetime import datetime, timedelta

import pytest

from ravana.chat.engine_reasoning import ReasoningMixin
from ravana.core.hippocampal_buffer import FactTriple, HippocampalBuffer


class _Buf:
    def __init__(self, facts):
        self._all_facts = facts
        self.facts = {"x": list(facts)}


class _Fake:
    """Minimal host for the two reasoning mixin methods (no engine boot)."""

    _answer_sequence_recall = ReasoningMixin._answer_sequence_recall
    _answer_ordering_episodic = ReasoningMixin._answer_ordering_episodic

    def __init__(self, facts):
        self.hippocampal_buffer = _Buf(facts)
        self._last_strategy = ""
        self._IRREGULAR_VERBS = {"bought": "buy", "got": "get"}


def _fact(obj, when, ctx="", subj="x"):
    return FactTriple(
        subject=subj, predicate="is_about", object=obj, turn_number=0,
        session_date=when, absolute_date=when, context_entity=ctx,
        encoding_context=None,
    )


def test_quoted_option_keeps_its_quotes():
    # Gold "'The Hate U Give'" — stripping the quote lost the exact hit.
    now = datetime(2023, 6, 1)
    f_a = _fact("i finished reading 'the hate u give' yesterday", now - timedelta(days=10))
    f_b = _fact("i finished the nightingale last week", now - timedelta(days=3))
    host = _Fake([f_a, f_b])
    out = host._answer_sequence_recall(
        "Which book did I finish reading first, 'The Hate U Give' or 'The Nightingale'?")
    assert out is not None
    assert "'the hate u give'" in out


def test_quoted_option_with_trailing_head_noun():
    now = datetime(2023, 6, 1)
    f_a = _fact("i attended the effective time management workshop", now - timedelta(days=2))
    f_b = _fact("i attended the data analysis using python webinar", now - timedelta(days=9))
    host = _Fake([f_a, f_b])
    out = host._answer_sequence_recall(
        "Which event did I attend first, the 'Effective Time Management' workshop "
        "or the 'Data Analysis using Python' webinar?")
    assert out is not None
    assert "'data analysis using python' webinar" in out


def test_onset_binding_uses_event_time_not_report_time(monkeypatch):
    # Event time: purchase = 3 weeks before session (May 1);
    # malfunction = 1 month before session (Apr 22) -> malfunction first.
    sess = datetime(2023, 5, 22, 9, 38)
    f_have = _fact("i'm having some issues with my coffee maker's performance lately",
                   sess)
    f_buy = _fact("i bought it about three weeks ago", sess - timedelta(days=21),
                  ctx="coffee maker")
    f_fix = _fact("i had to take mine to a repair shop last month", sess - timedelta(days=30),
                  ctx="stand mixer")
    f_back = _fact("i got my stand mixer back from the repair shop", sess + timedelta(hours=2))
    host = _Fake([f_have, f_buy, f_fix, f_back])
    out = host._answer_ordering_episodic(
        "Which event happened first, the purchase of the coffee maker "
        "or the malfunction of the stand mixer?")
    assert out is not None
    assert "malfunction of the stand mixer" in out.lower()


def test_anaphora_context_entity_survives_reload():
    buf = HippocampalBuffer()
    buf.store(subject="bought", predicate="is_about",
              object="i bought it about three weeks ago",
              absolute_date=datetime(2023, 5, 1),
              context_entity="coffee maker")
    state = buf.get_state()
    assert state["facts"][0]["context_entity"] == "coffee maker"
    buf2 = HippocampalBuffer()
    buf2.set_state(state)
    assert buf2._all_facts[0].context_entity == "coffee maker"


def test_salient_discourse_entity_is_structural():
    from ravana.chat.engine import CognitiveChatEngine
    f = CognitiveChatEngine._salient_discourse_entity
    assert f("I'm having some issues with my coffee maker's performance lately.") == "coffee maker"
    assert f("recipes that don't require a stand mixer, just in case mine breaks down") == "stand mixer"
    assert f("I feel great today.") == ""


def test_salient_discourse_entity_demonstrative():
    from ravana.chat.engine import CognitiveChatEngine
    f = CognitiveChatEngine._salient_discourse_entity
    assert f("She's still in potty-training, and I've been using those "
             "eco-friendly training pads from Chewy.com.") == "eco-friendly training pads"


def test_ordering_keeps_interior_determiners_and_content_lemmas():
    # Anchored determiner strip + shared lemmatisation + content-only cue
    # features: "fixing the fence" keeps its verb, and "trimming"/"trimmed"
    # share a lemma. Event time (not report time) sets the order.
    now = datetime.now()
    f_fence = _fact("i just fixed that broken fence three weeks ago, "
                    "where my goats like to graze", now - timedelta(days=21))
    f_hoof = _fact("i trimmed the goats' hooves about two weeks ago",
                   now - timedelta(days=14))
    host = _Fake([f_fence, f_hoof])
    out = host._answer_ordering_episodic(
        "Which task did I complete first, fixing the fence "
        "or trimming the goats' hooves?")
    assert out is not None
    assert "fixing the fence came first" in out.lower()
