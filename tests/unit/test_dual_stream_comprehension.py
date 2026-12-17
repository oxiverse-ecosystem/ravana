"""Unit tests for Dual-Stream Brain-Faithful Comprehension (Ventral + Dorsal)."""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))

from ravana.language.comprehension import (
    DualStreamComprehender,
    VentralConstructionStore,
    DorsalArgumentParser,
)


def test_ventral_construction_binds_theme_not_predicate():
    comp = DualStreamComprehender()
    parsed = comp.parse("Have you ever heard of bioluminescence?")
    assert parsed.route == "ventral_chunk"
    assert parsed.focus == "bioluminescence"
    assert "heard" not in parsed.focus
    assert "ever" not in parsed.focus


def test_ventral_learns_novel_construction_from_chat_and_web():
    comp = DualStreamComprehender()
    # Unseen frame: "are you familiar with [X]"
    comp.observe_utterance("Are you familiar with neuroplasticity?", source="chat")
    comp.observe_utterance("Are you familiar with epigenetics?", source="web")

    assert ("are", "you", "familiar", "with") in comp.ventral.frames
    parsed = comp.parse("Are you familiar with dark matter?")
    assert parsed.route == "ventral_chunk"
    assert parsed.focus == "dark matter"


def test_dorsal_argument_structure_locks_theme_focus():
    dorsal = DorsalArgumentParser()
    parsed = dorsal.parse("Have you wondered about superconductivity?")
    assert parsed.route == "dorsal_syntax"
    assert parsed.agent == "you"
    assert parsed.predicate == "wonder"
    assert parsed.preposition == "about"
    assert parsed.theme == "superconductivity"
    assert parsed.focus == "superconductivity"


def test_dorsal_learns_verb_frames_from_web_text():
    comp = DualStreamComprehender()
    res = comp.observe_utterance(
        "Chlorophyll absorbs sunlight during photosynthesis. "
        "Deep-sea creatures rely on bioluminescence.",
        source="web",
    )
    assert res["verb_frames_observed"] >= 1
    assert ("rely", "on") in comp.dorsal.verb_frames


def test_comprehender_state_roundtrip():
    comp1 = DualStreamComprehender()
    comp1.observe_utterance("Have you read about astrobiology?", source="chat")
    comp1.observe_utterance("Have you read about exoplanets?", source="web")
    state = comp1.get_state()

    comp2 = DualStreamComprehender()
    comp2.set_state(state)
    parsed = comp2.parse("Have you read about pulsars?")
    assert parsed.route == "ventral_chunk"
    assert parsed.focus == "pulsars"


def test_discourse_opener_stripped_before_wh_parse():
    comp = DualStreamComprehender()
    p = comp.parse("by the way, what is gravitational lensing?")
    assert p.speech_act == "wh"
    assert p.focus == "gravitational lensing"
    assert p.preposition == ""


def test_syntactic_context_preserves_nominal_compounds():
    comp = DualStreamComprehender()
    p1 = comp.parse("the morning walk was unusually quiet")
    assert p1.focus == "morning walk"
    assert p1.predicate == "be"

    p2 = comp.parse("what is machine learning?")
    assert p2.speech_act == "wh"
    assert p2.focus == "machine learning"

    p3 = comp.parse("coral bleaching affects ocean reefs")
    assert p3.focus == "coral bleaching"


def test_learns_discourse_openers_and_nominal_forms_from_experience():
    comp = DualStreamComprehender()
    comp.observe_utterance("just to clarify, what is entropy?", source="chat")
    comp.observe_utterance("just to clarify, how does osmosis work?", source="chat")
    assert "just to clarify" in comp.dorsal.learned_discourse_openers
    p = comp.parse("just to clarify, what is gravitational lensing?")
    assert p.speech_act == "wh"
    assert p.focus == "gravitational lensing"

    comp.observe_utterance("What is gravitational lensing?", source="chat")
    assert comp.dorsal.nominal_forms.get("lensing", 0) >= 1

    state = comp.get_state()
    comp2 = DualStreamComprehender()
    comp2.set_state(state)
    assert "just to clarify" in comp2.dorsal.learned_discourse_openers
    assert comp2.dorsal.nominal_forms.get("lensing", 0) >= 1
