"""Tests for the flagged Task 5 consumer wiring in the engine.

Flag RAVANA_CONCEPT_LEARNER (default ON, opt out =0): when on, stream types with
enough accumulated ConceptLearner evidence materialize as graph nodes;
when off, `_observe_concept_stream` is a no-op and no learner is created.

Each test boots one engine with a fresh unique suffix (isolated store,
same pattern as scripts/measure_linggen_ce.py) and never saves.
"""
import os
import time

os.environ.setdefault("RAVANA_OFFLINE", "1")

from ravana.chat.engine import CognitiveChatEngine  # noqa: E402

HARBOR_SENTENCES = [
    "fishing boats returned to the harbor at dusk",
    "the ferry crossed the harbor toward the lighthouse point",
    "gulls circled above the harbor waiting for scraps",
    "the harbor master inspected every moored vessel at dawn",
    "storm waves battered the harbor wall all night",
    "containers stacked the harbor yard near the cranes",
]


def _boot(tag):
    suffix = "conceptconsumer_%s_%s" % (
        tag, time.strftime("%Y%m%dT%H%M%S", time.gmtime()))
    return CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                               user_suffix=suffix)


def test_flag_off_is_noop(monkeypatch):
    monkeypatch.setenv("RAVANA_CONCEPT_LEARNER", "0")
    eng = _boot("off")
    # harbor is absent from the 322 seed labels (verified Stage A dump).
    assert "harbor" not in eng._concept_labels
    for sent in HARBOR_SENTENCES:
        assert eng._observe_concept_stream(sent) == 0
    # Even a full turn through the wrapper must not create a learner.
    eng.process_turn("what is a harbor used for by fishing boats?")
    assert getattr(eng, "_concept_learner", None) is None
    # Default flipped ON (pollution/persistence gate passed): unset = enabled.
    monkeypatch.delenv("RAVANA_CONCEPT_LEARNER", raising=False)
    assert eng._concept_learner_enabled() is True


def test_flag_on_materializes_after_evidence(monkeypatch):
    monkeypatch.setenv("RAVANA_CONCEPT_LEARNER", "1")
    eng = _boot("on")
    assert "harbor" not in eng._concept_labels
    created_total = 0
    for sent in HARBOR_SENTENCES:
        created_total += eng._observe_concept_stream(sent)
    assert created_total >= 1
    assert "harbor" in eng._concept_labels
    nodes = [n for n in eng.graph.nodes.values()
             if str(getattr(n, "label", "")).lower() == "harbor"]
    assert nodes, "expected a graph node labelled harbor"


def test_process_turn_hook_materializes_on_first_mention(monkeypatch):
    """Root-cause fix regression test: the hook lives at the process_turn
    wrapper top with evidence>=5, so a single varied question turn both
    observes into the learner and materializes the subject in that same
    turn (before _process_turn_impl grounding/resolution runs)."""
    monkeypatch.setenv("RAVANA_CONCEPT_LEARNER", "1")
    eng = _boot("turn")
    assert "harbor" not in eng._concept_labels
    eng.process_turn("what is a harbor used for by fishing boats?")
    learner = getattr(eng, "_concept_learner", None)
    assert learner is not None
    assert learner.evidence("harbor") >= 5
    assert "harbor" in eng._concept_labels
    # Grounding-order fix: the learner-materialized first word resolves
    # as the subject instead of the last-3-words phrase.
    subj, _conf, _method = eng._ground_query(
        "how does the harbor stay calm during storms outside?")
    assert subj == "harbor"


def test_planner_route_full_sentence_for_taught_subject(monkeypatch):
    """P1 wiring: a taught definition + typed edge lets the narrative
    planner answer the how-question with a full sentence naming the
    subject, instead of the bare definition fragment the definition
    route returns when the planner is unreachable."""
    monkeypatch.setenv("RAVANA_CONCEPT_LEARNER", "1")
    eng = _boot("planner")
    with __import__("contextlib").redirect_stdout(__import__("io").StringIO()):
        eng.process_turn("frost is a thin layer of ice crystals.")
        eng.process_turn("frost forms on cold surfaces during clear nights.")
        reply = eng.process_turn("how does frost form on the window pane?")
    low = (reply or "").lower()
    assert "frost" in low and "layer" in low
    assert low.strip() != "a thin layer of ice crystals"


def test_verb_tier_requires_higher_evidence(monkeypatch):
    """Pollution mitigation: non-noun types need evidence >= 20 to
    materialize; a single varied mention (evidence ~6) is not enough,
    repeated use is."""
    monkeypatch.setenv("RAVANA_CONCEPT_LEARNER", "1")
    eng = _boot("tier")
    sent = "the running stream sparkles in morning light"
    eng._observe_concept_stream(sent)
    assert "running" not in eng._concept_labels
    for _ in range(4):
        eng._observe_concept_stream(sent)
    assert "running" in eng._concept_labels


def test_sleep_drain_graduates_buffer_fact(monkeypatch):
    """P2 fix: sleep replay reactivates high-confidence buffer facts
    (rehearsal++), so a buffer-injected triple graduates to a typed
    graph edge on sleep even with no retrieval in between."""
    monkeypatch.setenv("RAVANA_CONCEPT_LEARNER", "1")
    eng = _boot("drain")
    eng.hippocampal_buffer.store(
        subject="zorblat portower", predicate="causes",
        object="kelvin depot", confidence=0.8)
    eng._sleep_consolidate()
    src = next((n for n in eng.graph.nodes.values()
                if str(getattr(n, "label", "")).lower()
                == "zorblat portower"), None)
    assert src is not None, "drain should have created the subject node"
    edges = [(getattr(e, "relation_type", None),
              str(getattr(eng.graph.nodes.get(t), "label", t)).lower())
             for (s, t), e in eng.graph.edges.items() if s == src.id]
    assert any(rel == "causal" and "kelvin" in lbl for rel, lbl in edges), edges
