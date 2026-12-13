"""Regression tests for brain-grounded fixes to observed chat limitations.

Covers:
1. PFC-BG working-memory gating: `_last_web_cands` cleared at turn boundary so
   stale web lookups cannot bleed into the next turn's uncertainty fallback.
2. Left-IFG / dlPFC anaphora resolution & vmPFC stance reversal: stance
   reversals with pronominal objects ("I got tired of jazz, I hate it now")
   acknowledge the resolved topic instead of echoing "you hate it now".
3. PFC speech-act gating: declarative "my name is Alex and I live in Seattle"
   is not intercepted by the biographical name-recall query guard.
4. Amygdala vs. vmPFC separation: transient affect states ("scared",
   "exhausted") are rejected from durable dispositional stance storage.
5. Left-IFG prosodic boundary control: subordinating transitions ("this
   typically happens when") do not insert an awkward comma or double period.
"""
import pytest


@pytest.fixture(scope="module")
def engine():
    from ravana.chat.engine import CognitiveChatEngine
    return CognitiveChatEngine(dim=64, seed=42, baby_mode=True)


def test_pfc_bg_web_cands_cleared_each_turn(engine):
    """Stale _last_web_cands from turn N must not bleed into turn N+1."""
    engine._last_web_cands = [
        "The sky is an unobstructed view upward from the surface of the earth."
    ]
    engine._last_web_plausibility = 0.9
    engine._last_web_trust = 0.9

    resp = engine.process_turn("who won the 2099 world cup?")
    assert "unobstructed view upward" not in resp.lower()
    assert engine._last_web_cands == []


def test_pfc_speech_act_gating_name_declaration_not_intercepted(engine):
    """Declarative 'my name is Alex...' must not be intercepted as a recall query."""
    # Pre-seed an existing name
    engine.user_model.personal_facts.assert_fact("i", "name", "likhith")
    # Interrogative recall still works
    recall = engine._structured_recall("what is my name?")
    assert recall is not None and "likhith" in recall.lower()

    # Declarative disclosure must NOT be intercepted by _structured_recall
    decl = engine._structured_recall("my name is Alex and I live in Seattle")
    assert decl is None, f"Declarative name disclosure wrongly intercepted: {decl!r}"


def test_amygdala_vmpfc_transient_affect_not_stored_as_stance():
    """Transient emotional states must not be stored as durable stances."""
    from ravana.chat.personal_fact_store import UserStanceStore

    store = UserStanceStore()
    store.express_stance("scared", polarity=0.8, confidence=0.7)
    store.express_stance("exhausted", polarity=-0.6, confidence=0.7)
    store.express_stance("jazz music", polarity=0.8, confidence=0.7)

    assert store.query_stance("scared") is None
    assert store.query_stance("exhausted") is None
    assert store.query_stance("jazz music") is not None


def test_left_ifg_anaphora_stance_reversal_no_pronoun_echo(engine):
    """Stance reversal with pronoun 'it' must surface resolved topic, not 'it now'."""
    engine.user_model.opinions.express_stance("jazz music", polarity=0.8, confidence=0.7)
    engine.user_model.opinions.advance_turn()
    engine.user_model.opinions.reverse_stance(
        "jazz music", utterance="actually i got tired of jazz, i hate it now"
    )
    assert engine.user_model.opinions.last_reversal is not None

    ack = engine._process_self_disclosure_stmt(
        "actually I got tired of jazz, I hate it now"
    )
    assert "jazz music" in ack.lower(), f"Expected resolved topic in ack, got: {ack!r}"
    assert "hate it now" not in ack.lower(), f"Unresolved pronoun echoed: {ack!r}"


def test_left_ifg_synthesizer_subordinating_transition_no_comma_no_double_period():
    """Subordinating transitions must not insert a comma or leave double periods."""
    from ravana.core.sub_answer_synthesizer import SubAnswerSynthesizer
    from ravana.core.question_decomposition import QuestionCategory

    synth = SubAnswerSynthesizer()
    utterances = [
        {
            "text": "Sky leads to blue.",
            "transition": "",
            "transition_type": "cause",
            "is_first": True,
            "is_last": False,
        },
        {
            "text": "Light scatters via Rayleigh scattering..",
            "transition": "this typically happens when",
            "transition_type": "conditions",
            "is_first": False,
            "is_last": True,
        },
    ]
    out = synth._weave_narrative(utterances, "sky", list(QuestionCategory)[0])
    assert "when," not in out.lower(), f"Awkward comma after subordinating 'when': {out!r}"
    assert "This typically happens when " in out, f"Transition not capitalized/joined cleanly: {out!r}"
    assert ".." not in out, f"Double period remained: {out!r}"
