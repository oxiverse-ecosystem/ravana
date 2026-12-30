"""Unit tests for relational-slot + QUD episodic memory (docs/RESEARCH_RELATIONAL_SLOT_QUD.md)."""
from __future__ import annotations

import pickle

import pytest

from ravana.chat.dialogue_slots import DialogueSlotIndex


def _vec_fn(word: str):
    """Tiny deterministic distributional space: clusters by stem-based basis."""
    w = (word or "").lower().strip()
    if not w:
        return None
    basis = [
        ("instrument", "violin", "clarinet", "piano", "guitar"),
        ("game", "games", "sport"),
        ("pottery", "bowl", "cup", "vase"),
        ("book", "read", "novel"),
        ("pet", "cat", "dog", "luna", "oliver"),
    ]
    for i, group in enumerate(basis):
        if any(w == g or w.startswith(g) for g in group):
            v = [0.0] * (len(basis) + 1)
            v[i] = 1.0
            return v
    v = [0.0] * (len(basis) + 1)
    v[-1] = 1.0
    return v


def _records():
    return [
        {"owner": "caroline", "text": "Do you play any instruments?", "question": True, "session": 0, "date": "1:00 pm", "ack": False},
        {"owner": "melanie", "text": "Yeah, I play clarinet! Started when I was young.", "question": False, "session": 0, "date": "1:01 pm", "ack": False},
        {"owner": "caroline", "text": "I love painting and pottery.", "question": False, "session": 0, "date": "1:02 pm", "ack": False},
        {"owner": "melanie", "text": "I play violin too.", "question": False, "session": 1, "date": "1:05 pm", "ack": False},
        {"owner": "melanie", "text": "These games are fun.", "question": False, "session": 1, "date": "1:06 pm", "ack": False},
    ]


def _needs_spacy():
    if DialogueSlotIndex._nlp() is None:
        pytest.skip("spaCy model unavailable")


def test_qud_pair_encoded_and_pattern_completed(monkeypatch):
    _needs_spacy()
    idx = DialogueSlotIndex(vector_fn=_vec_fn)
    recs = _records()
    idx.build(recs, {"melanie", "caroline"})
    assert idx.qud, "stored interrogative must bind to its next-turn reply"
    pair = idx.qud[0]
    assert pair["a_idx"] > pair["q_idx"]
    assert "clarinet" in pair["a_text"].lower()
    cands = idx.qud_candidates("What instruments do you play?", "melanie", {"melanie", "caroline"}, recs)
    assert cands and "clarinet" in cands[0][1]["a_text"].lower()


def test_qud_respects_disable_flag(monkeypatch):
    _needs_spacy()
    monkeypatch.setenv("RAVANA_DIALOGUE_SLOTS_QUD", "0")
    idx = DialogueSlotIndex(vector_fn=_vec_fn)
    recs = _records()
    idx.build(recs, {"melanie", "caroline"})
    assert idx.qud_candidates("What instruments do you play?", "melanie", {"melanie", "caroline"}, recs) == []


def test_parse_question_copular_wh_head_and_nested_owner():
    _needs_spacy()
    idx = DialogueSlotIndex(vector_fn=_vec_fn)
    q = idx._parse_question("What are Melanie's pets' names?", "melanie", {"melanie", "caroline"})
    assert "name" in q["wh_nouns"]
    assert "be" in q["preds"]
    assert q["nested"] == "melanie::pet"


def test_type_agreement_absence_is_zero_not_neutral():
    idx = DialogueSlotIndex(vector_fn=_vec_fn)
    q = {"wh_nouns": []}
    assert idx._type_agreement("violin", [1.0, 0.0], q) == 0.0
    q2 = {"wh_nouns": ["instrument"]}
    assert idx._type_agreement("violin", _vec_fn("violin"), q2) > 0.9
    assert idx._type_agreement("games", _vec_fn("games"), q2) < 0.1


def test_set_values_gated_by_default_and_aggregates_in_encoding_order(monkeypatch):
    _needs_spacy()
    idx = DialogueSlotIndex(vector_fn=_vec_fn)
    recs = _records()
    speakers = {"melanie", "caroline"}
    idx.build(recs, speakers)
    assert idx.set_values("What instruments does Melanie play?", "melanie", speakers, recs) == []
    monkeypatch.setenv("RAVANA_DIALOGUE_SLOTS_SET", "1")
    vals = idx.set_values("What instruments does Melanie play?", "melanie", speakers, recs)
    joined = " ".join(vals).lower()
    assert "violin" in joined
    assert "games" not in joined


def test_calibrated_type_threshold_in_range_and_index_picklable():
    _needs_spacy()
    idx = DialogueSlotIndex(vector_fn=_vec_fn)
    idx.build(_records(), {"melanie", "caroline"})
    assert 0.08 <= idx.type_threshold <= 0.32
    restored = pickle.loads(pickle.dumps(idx))
    assert len(restored.slots) == len(idx.slots)
    assert len(restored.qud) == len(idx.qud)
