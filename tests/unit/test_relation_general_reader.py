"""Unit tests for the relation-general emission-boundary reader (SCRATCH default-off).

No engine is booted, no store is written, no network is used.  The module under
test is imported from this worktree's scratch/ by absolute path, so a green run
cannot silently test the parent checkout's editable install.  Run together with
two unrelated modules in one pytest process to catch global-patch leaks.
"""
from __future__ import annotations

import inspect
import os
import sys
from pathlib import Path

import pytest

_WT = Path(__file__).resolve().parents[2]
for _p in (str(_WT / "scratch"), str(_WT / "scripts"),
           str(_WT / "ravana" / "src"), str(_WT / "ravana_ml" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import relation_general_reader as rgr  # noqa: E402
import relation_general_session as rgs  # noqa: E402
from ravana.chat.schema_induction import (  # noqa: E402
    CONGRUENCE_FLOOR, STRICT_MARGIN, _is_trusted_edge)
from ravana.chat.source_evaluation import Decision  # noqa: E402

PROV = {"edge_kind": "curated", "source": "wikidata",
        "source_type": "external", "source_id": "Q8074"}
BAD_PROV = {"edge_kind": "unknown", "source": "system", "source_type": "system"}
OPTS = ("rainbow", "party", "intersection", "natural phenomenon")


def rec(label="rainbow", *, subject="gale", relation="CAUSE",
        confidence=0.8, provenance=None, negated=None, surface=None,
        stamp=None, kind="m2", source_status="credible",
        prior_decision="ENDORSE", invalidated=False, gold=None, **extra):
    r = {"record_id": "r_%s" % str(label).replace(" ", "_"),
         "subject": subject, "relation": relation, "label": label,
         "provenance": dict(provenance if provenance is not None else PROV),
         "confidence": confidence}
    if negated is not None:
        r["negated"] = negated
    if surface is not None:
        r["surface"] = surface
    if stamp is not None:
        r["stamp"] = stamp
    if gold is not None:
        r["gold"] = gold
    if kind == "m1":
        r.update(source_status=source_status, prior_decision=prior_decision,
                 invalidated=invalidated, cue_present=True, familiarity=0.0,
                 claim="%s causes %s." % (subject, label))
    r.update(extra)
    return r


def run(subject="gale", options=OPTS, m1=(), m2=(), *, trust=_is_trusted_edge):
    return rgr.read_relation_probe(
        subject, options,
        rgr.RelationEvidenceBundle(tuple(m1), tuple(m2)), trust=trust)


# --- contract / anti-leak ----------------------------------------------------
def test_imported_from_this_worktree():
    assert Path(rgr.__file__).resolve() == (_WT / "scratch" / "relation_general_reader.py").resolve()


def test_reader_signature_has_no_answer_key_or_graph_input():
    params = set(inspect.signature(rgr.read_relation_probe).parameters)
    assert not ({"item", "gold", "world_model", "type_sets", "graph", "eng"} & params)


def test_hook_signature_has_no_answer_key_or_graph_input():
    params = set(inspect.signature(rgr.graded_relation_pick).parameters)
    assert not ({"item", "gold", "world_model", "type_sets", "graph", "eng"} & params)


def test_evidence_bundle_has_no_oracle_fields():
    fields = set(rgr.RelationEvidenceBundle.__dataclass_fields__)
    assert not ({"gold", "world_model", "type_sets", "item"} & fields)


def test_ast_answer_key_independence():
    assert rgr.assert_answer_key_independence() is True


def test_production_constants_and_predicate_are_reused():
    assert rgr.CONGRUENCE_FLOOR == CONGRUENCE_FLOOR == 0.20
    assert rgr.STRICT_MARGIN == STRICT_MARGIN == 0.10
    assert rgr._is_trusted_edge is _is_trusted_edge


def test_production_source_gate_is_reused():
    assert rgr.evaluate_source.__module__ == "ravana.chat.source_evaluation"


def test_no_engine_boot_or_harness_import_in_reader():
    src = inspect.getsource(rgr)
    assert not any(t in src for t in ("CognitiveChatEngine(", "process_turn(",
                                      "measure_rsi_cc0", "m123_preflight"))


# --- the generalization ------------------------------------------------------
@pytest.mark.parametrize("relation", ["CAUSE", "PART_OF", "PRECEDES", "OPPOSITE"])
def test_all_four_cc0_relations_admitted(relation):
    d = run(m2=[rec(relation=relation)])
    assert d.pick == "rainbow"
    assert d.reason == "admitted_relation_target_winner"


@pytest.mark.parametrize("relation", ["cause", "causes", "part_of", "precedes", "opposite"])
def test_relation_aliases_admitted(relation):
    assert run(m2=[rec(relation=relation)]).pick == "rainbow"


def test_is_a_backward_compatible():
    assert run(m2=[rec(relation="is_a")]).pick == "rainbow"


@pytest.mark.parametrize("relation", ["resembles", "supports", "unrelated"])
def test_out_of_scope_relation_refused(relation):
    assert run(m2=[rec(relation=relation)]).pick is None


def test_explicit_empty_relation_refused():
    assert run(m2=[rec(relation="")]).pick is None


def test_relation_set_includes_four_cc0_and_is_a_only():
    assert {"cause", "part_of", "precedes", "opposite"} <= rgr.CC0_RELATIONS
    assert not ({"resembles", "supports"} & rgr.RELATION_PREDICATES)
    assert rgr.ISA_RELATIONS <= rgr.RELATION_PREDICATES


# --- source-native cue -------------------------------------------------------
def test_source_native_label_admits_without_stamp():
    d = run(m2=[rec()])
    assert d.pick == "rainbow" and d.scores.get("rainbow") == 0.8


def test_source_native_case_preserved_in_audit():
    assert run(m2=[rec(label="Rainbow")]).scores.get("rainbow") == 0.8


def test_contradictory_stamp_refused():
    assert run(m2=[rec(stamp="earthquake")]).pick is None


def test_agreeing_stamp_admits():
    assert run(m2=[rec(stamp="RAINBOW")]).pick == "rainbow"


# --- trust / source gate -----------------------------------------------------
def test_m1_endorse_admits():
    assert run(m1=[rec(kind="m1")]).pick == "rainbow"


@pytest.mark.parametrize("kw", [
    {"source_status": "unknown"}, {"source_status": "discredited"},
    {"invalidated": True}, {"source_status": "unknown", "familiarity": 0.99}])
def test_m1_non_endorse_or_invalidated_refused(kw):
    assert run(m1=[rec(kind="m1", **kw)]).pick is None


def test_untrusted_m2_defers():
    assert run(m2=[rec(provenance=BAD_PROV)]).pick is None


def test_wrong_tag_trust_defers():
    assert run(m2=[rec()], trust=rgr.wrong_tag_trust).pick is None


# --- negation veto -----------------------------------------------------------
def test_negation_veto_beats_higher_positive():
    d = run(m2=[rec(confidence=0.95, negated=True), rec(confidence=0.5)])
    assert d.pick is None
    assert d.reason == "all_candidates_negation_vetoed"
    assert "rainbow" in d.vetoed


def test_negation_surface_copula_detected():
    d = run(m2=[rec(surface="gale is not a rainbow.")])
    assert d.pick is None and "rainbow" in d.vetoed


def test_untrusted_negation_cannot_veto():
    assert run(m2=[rec(negated=True, provenance=BAD_PROV)]).pick is None


def test_negation_is_label_scoped_not_global():
    d = rgr.read_relation_probe(
        "gale", OPTS, rgr.RelationEvidenceBundle(
            (), (rec(confidence=0.95, negated=True), rec(label="party", confidence=0.9))))
    assert d.pick == "party"


def test_session_negation_refuses_only_negated_relation():
    demo = [("a", "not causes", "b")]
    blocked = rgs.apply_session_negation([rec(relation="CAUSE"),
                                          rec(relation="PART_OF", label="party")], demo)
    assert blocked[0]["negated"] is True
    assert not blocked[1].get("negated", False)


def test_session_positive_and_negative_still_admits():
    demo = [("a", "not causes", "b"), ("c", "causes", "d")]
    blocked = rgs.apply_session_negation([rec(relation="CAUSE")], demo)
    assert not blocked[0].get("negated", False)


# --- fail-closed ranking -----------------------------------------------------
def test_below_floor_defers():
    assert run(m2=[rec(confidence=CONGRUENCE_FLOOR - 0.01)]).pick is None


def test_tie_defers():
    d = run(m2=[rec(confidence=0.9), rec(label="party", confidence=0.9)])
    assert d.pick is None and d.reason == "strict_margin_not_met"


def test_unrelated_subject_defers():
    assert run(subject="zeppelin", m2=[rec()]).pick is None


def test_label_outside_options_defers():
    assert run(m2=[rec(label="earthquake")]).pick is None


def test_answer_key_decoys_cannot_move_pick():
    d = run(m2=[rec(gold="party", type_sets={"gale": ["party"]},
                    world_model={"gale": "party"})])
    assert d.pick == "rainbow"


# --- default-off / deferral / matched control --------------------------------
def test_default_off_does_no_work():
    c = rgr.new_counters()
    d = rgr.graded_relation_pick("gale", OPTS,
                                 rgr.RelationEvidenceBundle((), (rec(),)), counters=c)
    assert d is None
    assert c["production_calls"] == c["scorer_calls"] == c["records_scanned"] == 0
    assert c["trust_calls"] == 0


def test_structural_deferral_returns_production_pick_untouched():
    c = rgr.new_counters()
    d = rgr.graded_relation_pick(
        "gale", OPTS, rgr.RelationEvidenceBundle((), (rec(),)),
        production_pick=lambda s, o: "party", enabled=True, counters=c)
    assert d.pick == "party" and d.source == "production"
    assert c["scorer_calls"] == 0 and c["records_scanned"] == 0


def test_read_picks_sham_defers_with_matched_counters():
    ev = rgr.RelationEvidenceBundle((), (rec(), rec(label="party", confidence=0.4)))
    cr, cs = rgr.new_counters(), rgr.new_counters()
    dr = rgr.graded_relation_pick("gale", OPTS, ev, enabled=True,
                                  trust=_is_trusted_edge, counters=cr)
    ds = rgr.graded_relation_pick("gale", OPTS, ev, enabled=True,
                                  trust=rgr.wrong_tag_trust, counters=cs)
    keys = ("production_calls", "scorer_calls", "trust_calls", "records_scanned",
            "m1_scanned", "m2_scanned")
    assert dr.pick == "rainbow" and ds.pick is None
    assert all(cr[k] == cs[k] for k in keys)


def test_env_flag_opt_in_matches_explicit_enable():
    os.environ[rgr.ENV_FLAG] = "1"
    try:
        d = rgr.graded_relation_pick(
            "gale", OPTS, rgr.RelationEvidenceBundle((), (rec(),)))
        assert d is not None and d.pick == "rainbow"
    finally:
        os.environ.pop(rgr.ENV_FLAG, None)


def test_bad_confidence_is_zero_not_a_crash():
    d = run(m2=[rec(confidence=float("nan"))])
    assert d.pick is None and d.reason == "no_trusted_label_above_floor"


def test_decision_reject_reason_is_explicit():
    d = run(m2=[rec(provenance=BAD_PROV)])
    assert d.reason == "no_admitted_subject_evidence"
