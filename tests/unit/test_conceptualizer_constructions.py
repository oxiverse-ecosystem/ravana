"""Phase 50+ falsifier tests: PreverbalIntent -> Formulator (no static prose)."""
from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in ("ravana-v2/src", "ravana/src", "ravana_ml/src"):
    _full = os.path.join(_ROOT, _p)
    if _full not in sys.path:
        sys.path.insert(0, _full)

from ravana.chat.speech_plan import PreverbalIntent, realize_intent


def test_preverbal_intent_realizes_all_relations_without_slot_templates():
    for rel, expected_vp in (
        ("is_a", "are kinds of"),
        ("causal", "lead to"),
        ("part_of", "are part of"),
        ("contrastive", "push against"),
        ("analogical", "work like"),
        ("temporal", "come before"),
        ("semantic", "connect to"),
    ):
        out = realize_intent(PreverbalIntent(act="compare_shared", target="energy", relation=rel))
        assert expected_vp in out and "energy" in out, out

    assert "no record of" in realize_intent(PreverbalIntent(act="recall_miss", target="my bird", question=True))
    assert "multiple senses" in realize_intent(PreverbalIntent(act="disambiguate", target="bass"))
    assert "not sure about" in realize_intent(PreverbalIntent(act="uncertain", target="pulsar", question=True))
    assert "curious about" in realize_intent(PreverbalIntent(act="ask_curiosity", target="quokka"))
