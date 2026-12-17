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


def test_construction_store_demotes_corrected_construction_and_rotates():
    import tempfile
    from ravana.chat.construction_store import MIN_WEIGHT, ConstructionStore

    d = tempfile.mkdtemp(prefix="ravana_cxg_")
    path = os.path.join(d, "constructions.json")
    cs = ConstructionStore(path=path)

    first = cs.select("uncertain", turn=1)
    assert first is not None
    first_id = first.cid

    # Three corrections/failures drop weight below MIN_WEIGHT and replace it
    for _ in range(3):
        cs.record_outcome(first_id, success=False)
    assert cs.constructions[first_id].weight < MIN_WEIGHT

    nxt = cs.select("uncertain", turn=2)
    assert nxt is not None and nxt.cid != first_id

    # Reload preserves learned weights
    cs2 = ConstructionStore(path=path)
    assert cs2.constructions[first_id].weight < MIN_WEIGHT


def test_construction_store_can_acquire_and_realize_new_construction():
    from ravana.chat.construction_store import ConstructionStore

    cs = ConstructionStore()
    c = cs.acquire("uncertain", ["haven't mapped", "$target", "yet."], cid="custom_unc")
    assert c.learned is True
    out = cs.realize(PreverbalIntent(act="uncertain", target="quasar"), turn=10)
    assert "haven't mapped quasar yet." == out


def test_distributional_modifier_induction_excludes_unseen_degree_adverbs():
    from ravana.chat.curiosity import InformationGapTracker

    tr = InformationGapTracker()
    # Novel modifier "blorpy" (not in _SKIP) used before 3 distinct predicate heads
    tr.observe("i feel blorpy tired", turn=1, definitions={})
    tr.observe("the sky looks blorpy bright", turn=2, definitions={})
    tr.observe("the soup seems blorpy warm", turn=3, definitions={})
    assert "blorpy" in tr.learned_modifiers()
    assert "blorpy" not in tr.gaps

    # Later even in a non-copular sentence, "blorpy" is excluded as a modifier,
    # while a real noun ("origami") is kept.
    cands = tr.candidate_terms(
        "i tried blorpy origami", learned_modifiers=tr.learned_modifiers()
    )
    assert "blorpy" not in cands
    assert "origami" in cands
