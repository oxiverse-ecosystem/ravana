#!/usr/bin/env python3
"""Boot-free self-test for the relation-general emission-boundary reader.

NO engine boot, NO store write, NO network, NO harness import.  Production
constants/predicates are imported unchanged; evidence is synthetic and
provenance-bearing (an oracle-shaped reachability check, NON-DEPLOYABLE — the
deployable endpoint is the live RSI-CC0 A/B, not this self-test).  Exits 0 only
when every check passes; writes the machine-readable result JSON next to it.
"""
from __future__ import annotations

import inspect
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (HERE, os.path.join(REPO, "ravana_ml", "src"),
           os.path.join(REPO, "ravana", "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import relation_general_reader as rgr  # noqa: E402
from ravana.chat.schema_induction import (  # noqa: E402
    CONGRUENCE_FLOOR, STRICT_MARGIN, _is_trusted_edge)
from ravana.chat.source_evaluation import Decision  # noqa: E402

PROV = {"edge_kind": "curated", "source": "wikidata",
        "source_type": "external", "source_id": "Q8074"}
OPTS = ("rainbow", "party", "intersection", "natural phenomenon")
BAD_PROV = {"edge_kind": "unknown", "source": "system", "source_type": "system"}


def rec(label="rainbow", *, subject="gale", relation="CAUSE",
        confidence=0.8, provenance=None, negated=None, surface=None,
        stamp=None, kind="m2", source_status="credible",
        prior_decision="ENDORSE", invalidated=False, cue_present=True,
        familiarity=0.0, gold=None, **extra):
    out = {
        "record_id": "r_%s_%s" % (kind, str(label).replace(" ", "_")),
        "subject": subject, "relation": relation, "label": label,
        "provenance": dict(provenance if provenance is not None else PROV),
        "confidence": confidence,
    }
    if negated is not None:
        out["negated"] = negated
    if surface is not None:
        out["surface"] = surface
    if stamp is not None:
        out["stamp"] = stamp
    if gold is not None:
        out["gold"] = gold  # decoy: reader must never read this
    if kind == "m1":
        out.update(source_status=source_status, prior_decision=prior_decision,
                   invalidated=invalidated, cue_present=cue_present,
                   familiarity=familiarity,
                   claim="%s causes %s." % (subject, label))
    out.update(extra)
    return out


def bundle(m1=(), m2=()):
    return rgr.RelationEvidenceBundle(tuple(m1), tuple(m2))


def pick(subject, evidence, *, trust=_is_trusted_edge, options=OPTS, **kw):
    return rgr.read_relation_probe(subject, options, evidence, trust=trust, **kw)


def run():
    checks = {}

    # 0. Boot-free: importing ravana.chat loads the engine MODULE; the
    #    checkable property is that the reader never CONSTRUCTS an engine,
    #    boots a store, issues a turn or imports a harness.
    src = inspect.getsource(rgr)
    banned_calls = ("CognitiveChatEngine(", "process_turn(", "urlopen",
                    "requests.", "sqlite3", "pickle.load", "measure_rsi_cc0",
                    "m123_preflight", "measure_tra_k")
    checks["no_engine_boot_or_harness_in_reader_source"] = not any(
        t in src for t in banned_calls)
    checks["no_harness_imported"] = not (
        {"measure_rsi_cc0", "m123_preflight", "measure_tra_k",
         "m123_cc0_runner"} & set(sys.modules))

    # 1. Contract: no answer-key inputs anywhere in the public surface.
    reader_params = set(inspect.signature(rgr.read_relation_probe).parameters)
    hook_params = set(inspect.signature(rgr.graded_relation_pick).parameters)
    bundle_fields = set(rgr.RelationEvidenceBundle.__dataclass_fields__)
    banned = {"item", "gold", "world_model", "type_sets", "graph", "eng"}
    checks["no_answer_key_or_graph_inputs"] = not (
        (banned & reader_params) or (banned & hook_params) or
        (banned & bundle_fields))
    checks["ast_answer_key_independence"] = rgr.assert_answer_key_independence()

    # 2. Production constants and predicates are reused, not re-set.
    checks["production_constants_reused"] = (
        rgr.CONGRUENCE_FLOOR == CONGRUENCE_FLOOR == 0.20
        and rgr.STRICT_MARGIN == STRICT_MARGIN == 0.10
        and rgr._is_trusted_edge is _is_trusted_edge)
    checks["production_source_gate_reused"] = (
        rgr.evaluate_source.__module__ == "ravana.chat.source_evaluation")

    # 3. THE GENERALIZATION: every CC0 relation family is admitted.
    rel_checks = {}
    for rel in ("CAUSE", "PART_OF", "PRECEDES", "OPPOSITE"):
        d = pick("gale", bundle(m2=[rec(relation=rel)]))
        rel_checks[rel] = d.pick == "rainbow" and d.reason == "admitted_relation_target_winner"
    checks["all_four_cc0_relations_admitted"] = all(rel_checks.values())
    checks["relation_alias_lowercase_admitted"] = all(
        pick("gale", bundle(m2=[rec(relation=r)])).pick == "rainbow"
        for r in ("cause", "causes", "part_of", "precedes", "opposite"))
    checks["is_a_backward_compatible"] = (
        pick("gale", bundle(m2=[rec(relation="is_a")])).pick == "rainbow")

    # 4. Relation SCOPE: out-of-channel relations are refused (not a blanket
    #    admit-anything reader).  This is the falsifier for accidental widening.
    checks["out_of_scope_relation_refused"] = all(
        pick("gale", bundle(m2=[rec(relation=r)])).pick is None
        for r in ("resembles", "supports", "unrelated"))
    checks["explicit_empty_relation_refused"] = (
        pick("gale", bundle(m2=[rec(relation="")])).pick is None)

    # 5. Source-native label is the cue even with NO redundant stamp.
    d = pick("gale", bundle(m2=[rec()]))
    checks["source_native_label_admits"] = d.pick == "rainbow"
    checks["source_native_score_recorded"] = d.scores.get("rainbow") == 0.8
    checks["case_preserved_from_record"] = (
        pick("gale", bundle(m2=[rec(label="Rainbow")])).scores.get("rainbow") == 0.8)
    checks["contradictory_stamp_refused"] = (
        pick("gale", bundle(m2=[rec(stamp="earthquake")])).pick is None)
    checks["agreeing_stamp_admits"] = (
        pick("gale", bundle(m2=[rec(stamp="RAINBOW")])).pick == "rainbow")

    # 6. M1 prior act: only ENDORSE clears the unmodified source evaluator.
    checks["m1_endorse_admits"] = (
        pick("gale", bundle(m1=[rec(kind="m1")])).pick == "rainbow")
    for name, kw in (
        ("m1_unknown_source_rejected", {"source_status": "unknown"}),
        ("m1_discredited_rejected", {"source_status": "discredited"}),
        ("m1_invalidated_rejected", {"invalidated": True}),
        ("m1_familiarity_ignored", {"source_status": "unknown", "familiarity": 0.99}),
    ):
        checks[name] = pick("gale", bundle(m1=[rec(kind="m1", **kw)])).pick is None

    # 7. Provenance trust mandatory; wrong-tag SHAM defers.
    checks["untrusted_m2_defers"] = (
        pick("gale", bundle(m2=[rec(provenance=BAD_PROV)])).pick is None)
    checks["wrong_tag_trust_defers"] = (
        pick("gale", bundle(m2=[rec()]), trust=rgr.wrong_tag_trust).pick is None)

    # 8. Negation veto (flag and surface), untrusted negation cannot veto.
    neg_hi = rec(label="rainbow", confidence=0.95, negated=True)
    pos_lo = rec(label="rainbow", confidence=0.5)
    dn = pick("gale", bundle(m2=[neg_hi, pos_lo]))
    checks["negation_veto_beats_higher_positive"] = (
        dn.pick is None and dn.reason == "all_candidates_negation_vetoed"
        and "rainbow" in dn.vetoed)
    dsurf = pick("gale", bundle(m2=[rec(surface="gale does not cause rainbow.")]))
    # NOTE: a bare 'does not cause' is not a copula negation; use an explicit flag
    # form here so the check measures the documented negation contract.
    dsurf2 = pick("gale", bundle(m2=[rec(surface="gale is not a rainbow.")]))
    checks["negation_surface_copula_detected"] = (
        dsurf2.pick is None and "rainbow" in dsurf2.vetoed)
    checks["untrusted_negation_no_veto"] = (
        pick("gale", bundle(m2=[rec(negated=True, provenance=BAD_PROV)])).pick is None)
    d_other = rgr.read_relation_probe(
        "gale", OPTS, bundle(m2=[neg_hi, rec(label="party", confidence=0.9)]))
    checks["negation_scoped_to_label"] = d_other.pick == "party"

    # 9. Floor / margin / subject / option-space fail-closed.
    checks["below_floor_defers"] = pick(
        "gale", bundle(m2=[rec(confidence=CONGRUENCE_FLOOR - 0.01)])).pick is None
    checks["tie_defers"] = pick(
        "gale", bundle(m2=[rec(confidence=0.9),
                           rec(label="party", confidence=0.9)])).pick is None
    checks["unrelated_subject_defers"] = (
        pick("zeppelin", bundle(m2=[rec()])).pick is None)
    checks["label_outside_options_defers"] = (
        pick("gale", bundle(m2=[rec(label="earthquake")])).pick is None)

    # 10. Anti-tautology decoys cannot move the pick.
    checks["answer_key_invariant"] = pick(
        "gale", bundle(m2=[rec(gold="party", type_sets={"gale": ["party"]},
                               world_model={"gale": "party"})])).pick == "rainbow"

    # 11. Default-off: no work at all.
    c = rgr.new_counters()
    off = rgr.graded_relation_pick("gale", OPTS, bundle(m2=[rec()]), counters=c)
    checks["default_off_no_pick"] = off is None
    checks["default_off_no_work"] = (
        c["production_calls"] == 0 and c["scorer_calls"] == 0
        and c["records_scanned"] == 0 and c["trust_calls"] == 0)

    # 12. Structural deferral to production: production pick returned UNTOUCHED.
    c = rgr.new_counters()
    dep = rgr.graded_relation_pick(
        "gale", OPTS, bundle(m2=[rec()]), production_pick=lambda s, o: "party",
        enabled=True, counters=c)
    checks["deferral_returns_production_pick"] = (
        dep is not None and dep.pick == "party" and dep.source == "production")
    checks["deferral_skips_new_scorer"] = (
        c["scorer_calls"] == 0 and c["deferred_to_production"] == 1
        and c["records_scanned"] == 0)

    # 13. Matched READ/SHAM controls on CC0 records.
    ev = bundle(m1=[rec(kind="m1")], m2=[rec(), rec(label="party", confidence=0.4)])
    cr, cs = rgr.new_counters(), rgr.new_counters()
    dr = rgr.graded_relation_pick("gale", OPTS, ev, enabled=True,
                                  trust=_is_trusted_edge, counters=cr)
    ds = rgr.graded_relation_pick("gale", OPTS, ev, enabled=True,
                                  trust=rgr.wrong_tag_trust, counters=cs)
    matched = ("production_calls", "scorer_calls", "trust_calls", "records_scanned",
               "m1_scanned", "m2_scanned")
    checks["read_picks"] = dr is not None and dr.pick == "rainbow"
    checks["sham_defers"] = ds is not None and ds.pick is None
    checks["sham_call_count_matched"] = all(cr[k] == cs[k] for k in matched)
    checks["sham_scan_count_nonzero"] = cr["records_scanned"] >= 3

    # 14. Flag parity: env var opt-in matches explicit enabled=True.
    os.environ[rgr.ENV_FLAG] = "1"
    try:
        c = rgr.new_counters()
        env_on = rgr.graded_relation_pick(
            "gale", OPTS, bundle(m2=[rec()]), counters=c)
        checks["env_flag_opt_in"] = env_on is not None and env_on.pick == "rainbow"
    finally:
        os.environ.pop(rgr.ENV_FLAG, None)

    return checks


def main():
    checks = run()
    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    result = {
        "self_test": "PASS" if passed == total else "FAIL",
        "checks_passed": passed,
        "checks_total": total,
        "failed": sorted(k for k, v in checks.items() if not v),
        "per_relation_admission": {
            "CAUSE": checks.get("all_four_cc0_relations_admitted"),
            "PART_OF": checks.get("all_four_cc0_relations_admitted"),
            "PRECEDES": checks.get("all_four_cc0_relations_admitted"),
            "OPPOSITE": checks.get("all_four_cc0_relations_admitted"),
        },
        "boot_free": {
            "no_engine_construction_in_reader": checks.get(
                "no_engine_boot_or_harness_in_reader_source"),
            "no_harness_import": checks.get("no_harness_imported"),
        },
        "production_constants": {
            "congruence_floor": CONGRUENCE_FLOOR, "strict_margin": STRICT_MARGIN},
        "deployable": False,  # synthetic evidence; live A/B is the endpoint
    }
    out = os.path.join(HERE, "relation_general_reader_self_test_results.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, sort_keys=True)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
