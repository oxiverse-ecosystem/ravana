#!/usr/bin/env python3
"""BOOT-FREE G6 diagnostic: is the saturated READ pick confidence-driven?

Post-hoc only; NEVER changes the pre-registered verdict. Injects a higher-
credibility licensed CC0 edge for a FOIL and checks the reader flips its pick.
A flip shows the saturated 1.00 is a real graded-confidence signal (plumbing
evidence with G6 FLAG), not an unresponsive by-construction instrument.
"""
from __future__ import annotations
import collections, json, os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (HERE, os.path.join(REPO, "scripts"), os.path.join(REPO, "ravana", "src"),
           os.path.join(REPO, "ravana_ml", "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import cc0_confidence_write as cw
import m123_preflight as pf
import m123_cc0_runner as runner
import measure_rsi_cc0 as cc0
import relation_general_reader as rgr
import ri_realchannel_probe as pb
from ravana.chat.schema_induction import typed_slot_views_from_graph
from dataclasses import replace

STORE = os.environ.get("CC0_REPLAY_STORE", os.path.join(
    os.path.dirname(os.path.dirname(HERE)), "ravana_rsi_relreader", "scratch",
    "rsi_cc0_relread_data", "m123", "rsi_m123", "ravana_weights.pkl"))


def decide(g, subject, options, extra_facts=(), extra_snapshot=()):
    fake = type("E", (), {"graph": g})
    cw.write_cc0_confidence(fake, subjects=[subject], counters={}, enabled=True)
    for f in extra_facts:
        cw.write_cc0_confidence(fake, facts=[f], counters={}, enabled=True)
    views = [{k: getattr(v, k, "") for k in (
        "source", "relation_type", "target", "type_label", "edge_kind",
        "edge_source", "source_type", "confidence")}
        for v in typed_slot_views_from_graph(g)]
    snap = tuple(runner.cc0_relation_evidence(subject)) + tuple(extra_snapshot)
    bundle = pf.stage_arm_evidence(
        subject, options, ledger_records=[], graph_views=views,
        snapshot_evidence=snap,
        negated_pairs=(), arm="M1+M2+M3", counters=collections.Counter())
    d = rgr.graded_relation_pick(subject, options, bundle, enabled=True,
                                  counters=rgr.new_counters())
    return (None if d is None else d.pick), cw.graded_confidence(fake, subject, options[0])


def main():
    with open(STORE, "rb") as fh:
        base = pickle.load(fh).get("graph")
    it = runner.select_items("rsi", cc0, cc0.build_items(), 1)[0]
    q = it["near"]
    subj, opts, gold = q["subject"], [str(c) for c in q["candidates"]], q["gold_target"]
    foil = next(o for o in opts if o != gold)
    g1 = pickle.loads(pickle.dumps(base))
    pick_base, _ = decide(g1, subj, opts)
    # Inject a HIGHER-credibility CC0 fact for a foil: must flip the pick.
    f0 = pb.BY_SUB[subj][0]
    foil_fact = replace(f0, target=foil, credibility=1.0, rank="ontology#preferredrank")
    from ravana.learn.subject_type_evidence import Evidence
    foil_ev = Evidence(subject=subj, relation=f0.relation, type_name=foil,
                       assertion_text="%s %s %s." % (subj, f0.relation, foil),
                       source_text=f0.statement_url, source="wikidata",
                       license=f0.license, license_url=f0.license_url,
                       source_url=f0.statement_url, snapshot_sha256="diag",
                       credibility=1.0)
    g2 = pickle.loads(pickle.dumps(base))
    pick_inv, _ = decide(g2, subj, opts, extra_facts=[foil_fact],
                         extra_snapshot=[foil_ev])
    out = {"item": it["item_id"], "subject": subj, "options": opts, "gold": gold,
           "foil_injected": foil, "pick_baseline": pick_base,
           "pick_credibility_inverted": pick_inv,
           "flipped": pick_base != pick_inv and pick_inv == foil,
           "note": "post-hoc G6 diagnostic; does not change the pre-registered verdict"}
    print(json.dumps(out, indent=1))
    with open(os.path.join(HERE, "rsi_cc0_conf_g6_diagnostic.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
