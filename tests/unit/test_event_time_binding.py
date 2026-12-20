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


def test_speaker_turn_registered_once_before_early_router(monkeypatch, tmp_path):
    """Participant-scoped utterance indexing happens in the wrapper, before
    any router early return, and is not duplicated when _mine runs later."""
    monkeypatch.setenv("RAVANA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("RAVANA_OFFLINE", "1")
    from ravana.chat.engine import CognitiveChatEngine
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix="et_participant_top",
                              data_dir=str(tmp_path))
    try:
        eng.process_turn(
            "Caroline: I'm thrilled to make a family for kids who need one. "
            "It'll be tough as a single parent, but I'm up for the challenge!")
        records = eng._participant_recall_index().records
        hits = [r for r in records if "single parent" in r["text"].lower()]
        assert len(hits) == 1
        assert eng._participant_recall_index().answer(
            "What is Caroline's relationship status?") is not None
    finally:
        try:
            eng.stop_background_learning()
        except Exception:
            pass


def test_statement_answered_by_early_router_is_still_encoded(monkeypatch, tmp_path):
    """Early-return routers (e.g. typed_duration on 'three months in advance')
    must not bypass episodic encoding (row19 Airbnb-advance frame)."""
    monkeypatch.setenv("RAVANA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("RAVANA_OFFLINE", "1")
    from ravana.chat.engine import CognitiveChatEngine
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix="et_early_ingest")
    try:
        eng.process_turn("(Session 2, dated 2023/05/27 (Sat) 06:10)")
        eng.process_turn(
            "I'm planning a trip to San Francisco and was wondering if you "
            "could recommend some good neighborhoods to stay in. By the way, "
            "I've had a great experience with Airbnb in the past, like when I "
            "stayed in Haight-Ashbury for my best friend's wedding and had to "
            "book three months in advance.")
        facts = list(getattr(eng.hippocampal_buffer, "_all_facts", []) or [])
        assert any("book three months in advance" in
                   str(getattr(f, "object", "")).lower() for f in facts)
        from ravana.core.event_time import frames_for_facts
        frs = frames_for_facts(facts)
        assert any(getattr(f, "advance_duration", None) is not None
                   and f.advance_duration.months == 3.0 for f in frs)
    finally:
        try:
            eng.stop_background_learning()
        except Exception:
            pass


def test_qualitative_duration_quantifiers_ground_relative_to_session():
    from ravana.core.temporal_grounding import DateGrounder
    dg = DateGrounder()
    sess = datetime(2023, 5, 28, 2, 2)
    few = dg.resolve_relative("a few months ago", sess)
    couple = dg.resolve_relative("a couple of days ago", sess)
    several = dg.resolve_relative("several weeks ago", sess)
    assert few is not None and few.date.year == 2023 and few.date.month == 2
    assert few.granularity == "month"
    assert couple is not None and couple.date == sess - timedelta(days=2)
    assert several is not None and several.granularity == "week"


def test_future_planning_weekend_does_not_shadow_past_event_clause():
    """Row 39: 'this weekend' is future planning; the past event time for
    meeting Tom is 'a few months ago'. The weekend clause must not win."""
    from ravana.core.temporal_grounding import DateGrounder
    dg = DateGrounder()
    sess = datetime(2023, 5, 28, 2, 2)
    text = ("I'm planning to volunteer at another charity event this weekend "
            "and I was wondering if you could help me. I recall that a few "
            "months ago, I volunteered at a charity event and met a guy "
            "named Tom who's involved with the organization.")
    gd = dg.ground_utterance(text, sess)
    assert gd is not None
    assert gd.granularity == "month"
    assert gd.date < datetime(2023, 4, 1)
