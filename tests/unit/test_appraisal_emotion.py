"""Appraisal-based emotion: the rules that a polarity lexicon could not express.

Regression target (measured before the change, live engine):
    "my grandmother died last night"  -> VAD unchanged (0.00 / 0.30 / 0.50)
    "thanks, that helped a lot"       -> valence went NEGATIVE
Both because the model was a positive/negative word sum, not an appraisal.

Theory: Scherer (2005) Social Science Information 44(4):695-729 (Stimulus
Evaluation Checks); Moors, Ellsworth, Scherer & Frijda (2013) Emotion Review
5(2):119-124. VAD space: Russell (1980); Mehrabian & Russell (1974).
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana-v2", "src"))

from ravana.core.appraisal import Appraisal, appraise_text  # noqa: E402
from ravana_grace.core.emotion import VADConfig, VADEmotionEngine  # noqa: E402


# ── appraisal structure ──────────────────────────────────────────────────
def test_loss_of_a_possessed_entity_is_negative_without_any_lexicon():
    """No sentiment words anywhere: the appraisal requires only possession
    plus a definite past change. 'died' need not be a 'negative word'."""
    ap = appraise_text("my grandmother died last night", learned_vad={})
    assert ap.congruence <= -0.8, ap
    assert ap.relevance >= 0.8, ap          # a valued other IS a goal
    v, a, _d = ap.to_stimulus()
    assert v <= -0.6 and a >= 0.4, (v, a)


def test_neutral_factual_question_has_little_valence():
    ap = appraise_text("what is water?", learned_vad={})
    v, _a, _d = ap.to_stimulus()
    assert abs(v) <= 0.1, ap


def test_gratitude_is_positive_and_relevant():
    ap = appraise_text("thanks, that helped a lot", learned_vad={})
    v, _a, _d = ap.to_stimulus()
    assert v > 0.1, ap


def test_negation_flips_learned_polarity():
    lex = {"wonderful": 1.0}
    pos = appraise_text("that is wonderful", learned_vad=lex)
    neg = appraise_text("that is not wonderful", learned_vad=lex)
    assert pos.congruence > 0.5 and neg.congruence < -0.5, (pos, neg)


def test_dominance_is_a_coping_scale_in_the_engines_range():
    """The live engine clips dominance to [0, 1] with 0.5 neutral, so appraisal
    must not emit a [-1, 1] rescale (measured: neutral turns fell to 0.0)."""
    for text in ("hi", "my dog ran away yesterday", "can you help me?"):
        _v, _a, d = appraise_text(text, learned_vad={}).to_stimulus()
        assert 0.0 <= d <= 1.0, (text, d)


def test_hedged_loss_is_less_intense_than_definite_loss():
    definite = appraise_text("my dog died", learned_vad={})
    hedged = appraise_text("maybe my dog died", learned_vad={})
    assert definite.relevance > hedged.relevance, (definite, hedged)


# ── VAD dynamics ─────────────────────────────────────────────────────────
def test_arousal_has_a_tonic_floor():
    """A turn with no stimulus must not drag arousal below baseline -- that is
    what made an ordinary conversation read as drowsiness (0.30 -> 0.18)."""
    eng = VADEmotionEngine()
    base = eng.config.baseline_arousal
    for _ in range(10):
        eng.update(dt=1.0)
    assert abs(eng.state.arousal - base) < 0.02, eng.state.arousal


def test_dominance_stays_near_neutral_under_no_stimulus():
    eng = VADEmotionEngine()
    for _ in range(10):
        eng.update(dt=1.0)
    assert abs(eng.state.dominance - 0.5) < 0.05, eng.state.dominance


def test_valence_tracks_a_strong_stimulus_and_decays_back():
    eng = VADEmotionEngine()
    eng.update(stimulus_valence=-0.8, dt=1.0)
    assert eng.state.valence < -0.15, eng.state.valence
    for _ in range(12):
        eng.update(dt=1.0)
    assert abs(eng.state.valence) < 0.1, eng.state.valence


def test_one_beravement_moves_valence_more_than_residue_can_undo():
    """Appraisal must dominate background mood, not the reverse."""
    eng = VADEmotionEngine()
    eng.state.valence = 0.24                     # a good day so far
    eng.update(stimulus_valence=-0.8, dt=1.0)
    assert eng.state.valence < 0.0, eng.state.valence


def test_appraisal_label_is_debug_only_and_total():
    for text in ("hi", "my grandmother died last night", "thanks!",
                 "i am terrified", "what is water?"):
        assert isinstance(appraise_text(text, learned_vad={}).label(), str)


# ── engine integration: appraisal runs on EVERY turn, not per router ──────
def test_engine_appraises_turns_that_early_return():
    """The original wiring called _update_emotion inside a few routers, so a
    greeting or an acknowledgement path never appraised at all. The state must
    move for a bereavement even though that turn takes an early return."""
    from ravana.chat.engine import CognitiveChatEngine
    eng = CognitiveChatEngine(dim=64, seed=7, baby_mode=True,
                              user_suffix="_appraisal_unit")
    before = eng.emotion.state.valence
    eng.process_turn("my grandmother died last night")
    assert eng.emotion.state.valence < before - 0.05, (
        before, eng.emotion.state.valence)
    assert eng.emotion.state.arousal > eng.emotion.config.baseline_arousal


def test_engine_acknowledges_a_loss_instead_of_filing_it_as_a_fact():
    """A bereavement is not an attribute. Measured before: "my grandmother died
    last night" -> "got it -- from what you said, my grandmother died last
    night -- i'll keep that as a rough picture"."""
    from ravana.chat.engine import CognitiveChatEngine
    eng = CognitiveChatEngine(dim=64, seed=7, baby_mode=True,
                              user_suffix="_loss_unit")
    r = eng.process_turn("my grandmother died last night").lower()
    assert "grandmother died" not in r, r          # no echo of the premise
    assert ("sorry" in r or "loss" in r), r


def test_passing_an_exam_is_not_a_bereavement():
    """"passed" alone is not a death; only "passed away"/"passed on" are."""
    from ravana.chat.engine import CognitiveChatEngine
    eng = CognitiveChatEngine(dim=64, seed=7, baby_mode=True,
                              user_suffix="_pass_unit")
    r = eng.process_turn("i got my results and i passed").lower()
    assert "sorry" not in r and "loss" not in r, r


# ── learning: the vocabulary acquires its affective load ──────────────────
def test_affect_is_learned_from_an_emotional_episode(monkeypatch):
    """No word list can know "died"; the user's reaction teaches it.

    Root cause this pins: the affect lexicon was a frozen 96-word seed with no
    writer, so "died"/"funeral"/"loss" could never acquire valence no matter how
    long the conversation ran.
    """
    from ravana.chat.engine import CognitiveChatEngine
    eng = CognitiveChatEngine(dim=64, seed=7, baby_mode=True,
                              user_suffix="_cond_unit")
    assert getattr(eng, "_affect_lexicon", {}).get("died") is None
    eng.process_turn("my grandmother died last night")
    eng.process_turn("i am devastated, i cannot stop crying")
    assert eng._affect_lexicon.get("died", 0.0) < -0.3, eng._affect_lexicon
    assert eng._attachment_for("grandmother") >= 0.3


def test_learned_loss_generalises_to_an_unseen_entity(monkeypatch):
    """After one episode, a death of an entity never mentioned is recognised --
    with the bootstrap kin list DISABLED, so only learned knowledge can do it."""
    monkeypatch.setenv("RAVANA_KIN_SEED", "0")
    from ravana.chat.engine import CognitiveChatEngine
    cold = CognitiveChatEngine(dim=64, seed=7, baby_mode=True,
                              user_suffix="_gen_cold")
    assert "sorry" not in cold.process_turn("my uncle died yesterday").lower()

    warm = CognitiveChatEngine(dim=64, seed=7, baby_mode=True,
                               user_suffix="_gen_warm")
    warm.process_turn("my grandmother died last night")
    warm.process_turn("i am devastated, i cannot stop crying")
    assert warm._affect_lexicon.get("died", 0.0) < -0.3
    warm.process_turn("my uncle died yesterday")
    # The APPRASAL generalises: an unseen entity's death is judged a loss.
    # The REPLY is stricter by design -- it condoles only for a valued other
    # (attached / animate / kin), so a device dying is not a bereavement even
    # though it is mildly negative. These are two different questions and the
    # test pins the one that learning is supposed to answer.
    ap = warm._last_appraisal
    assert "possessive_loss" in ap.basis, ap.basis
    assert ap.to_stimulus()[0] < 0.0


def test_negation_is_local_and_does_not_flip_a_whole_utterance():
    """Measured defect: "i am devastated, i cannot stop crying" has "cannot",
    which flipped the whole polarity to POSITIVE and taught the system that
    "died" was good."""
    ap = appraise_text("i am devastated, i cannot stop crying",
                       learned_vad={"devastated": -1.0})
    assert ap.congruence < -0.5, ap
    neg = appraise_text("i am not happy", learned_vad={"happy": 1.0})
    assert neg.congruence < 0.0, neg
