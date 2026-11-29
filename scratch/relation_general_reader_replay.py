#!/usr/bin/env python3
"""Boot-free differential replay: is_a-only M3 vs relation-general reader.

NO engine boot, NO store write, NO network.  Imports the UNMODIFIED frozen CC0
channel and the UNMODIFIED M3 reader, stages the exact M2 record shape that
``m123_preflight.stage_arm_evidence`` produces in the live RSI-CC0 runner, and
runs both readers on identical records in one process.

Anchor: the recorded live RSI-CC0 M123 arm staged 192 M2 records and rejected
all 192 at the is_a-only relation check (``records_rejected=192``,
``records_admitted=0``, near/far 0.000).  This replay reproduces that drop
point on the real frozen channel and measures the relation-general reader's
admission on the same records.

The confidence value is rank-derived from the CC0 snapshot (an oracle-shaped
stand-in for the live engine's stored edge confidence), so PICK endpoints here
are NON-DEPLOYABLE reachability evidence.  The DEPLOYABLE signal is the
admission boundary (relation gate + provenance trust + option-space + negation
veto + SHAM/call parity); the live A/B is the endpoint for picks.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (HERE, os.path.join(REPO, "scripts"), os.path.join(REPO, "ravana", "src"),
           os.path.join(REPO, "ravana_ml", "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ri_realchannel_probe as cc0          # noqa: E402  (frozen CC0 channel)
import measure_rsi_cc0 as harness           # noqa: E402  (UNMODIFIED bank)
import measure_learn5_rsi as ship            # noqa: E402  (UNMODIFIED phrase map, read-only)
import m3_graded_probe as m3                 # noqa: E402  (UNMODIFIED is_a-only reader)
import relation_general_reader as rgr        # noqa: E402  (new default-off reader)
from relation_general_session import apply_session_negation  # noqa: E402
from ravana.chat.schema_induction import _is_trusted_edge  # noqa: E402

RANK_CRED = {"preferred": 1.0, "normal": 0.6, "deprecated": 0.2}


def demos_for(item, condition):
    """Demo triples the engine actually teaches for this item/condition."""
    rel = item["relation"]
    phrase = ship.RELATIONS[rel]["fwd"][0]
    pairs = item["demo_pairs"][:8]
    if condition == "negative":
        return [(s, "not " + phrase, o) for s, o in pairs]
    return [(s, phrase, o) for s, o in pairs]


def m2_record(fact, *, negated=False, provenance=None):
    """Exact M2 shape staged by m123_preflight.stage_arm_evidence."""
    return {
        "record_id": "m2:" + hashlib.sha1(
            (fact.statement_url + "|" + fact.target).encode("utf-8")).hexdigest()[:16],
        "subject": fact.subject,
        "relation": fact.relation,        # CAUSE / PART_OF / PRECEDES / OPPOSITE
        "label": fact.target,             # source-native label
        "provenance": dict(provenance if provenance is not None else fact.provenance),
        "confidence": RANK_CRED.get(fact.rank, 0.6),
        "stamp": fact.target,
        "negated": bool(negated),
    }


def main():
    bank = harness.build_items()
    errors = harness.validate_items(bank)
    if errors:
        print(json.dumps({"error": "bank_invalid", "errors": errors[:5]}))
        return 2

    # All real CC0 relation records, deduped exactly as the frozen channel is.
    facts = [f for fs in cc0.BY_SUB_REL.values() for f in fs]
    by_rel = collections.Counter(f.relation for f in facts)

    # --- admission boundary on identical records, one process ---------------
    m3_counts, rgr_counts = m3.new_counters(), rgr.new_counters()
    m3_picks = rgr_picks = 0
    m3_samples, rgr_samples = [], []
    for f in facts:
        rec = m2_record(f)
        opts = [f.target]
        d3 = m3.read_graded_probe(f.subject, opts, m3.EvidenceBundle((), (rec,)),
                                  trust=_is_trusted_edge, counters=m3_counts)
        dg = rgr.read_relation_probe(f.subject, opts, rgr.RelationEvidenceBundle((), (rec,)),
                                     trust=_is_trusted_edge, counters=rgr_counts)
        m3_picks += d3.pick is not None
        rgr_picks += dg.pick is not None
        if len(m3_samples) < 3:
            m3_samples.append({"subject": f.subject, "relation": f.relation,
                               "label": f.target, "pick": d3.pick, "reason": d3.reason})
            rgr_samples.append({"subject": f.subject, "relation": f.relation,
                                "label": f.target, "pick": dg.pick, "reason": dg.reason})

    # --- negation veto on a REAL CC0 record ---------------------------------
    f0 = next(f for f in facts if f.relation == "CAUSE")
    neg_rec = m2_record(f0, negated=True)
    dneg = rgr.read_relation_probe(
        f0.subject, [f0.target], rgr.RelationEvidenceBundle((), (neg_rec,)),
        trust=_is_trusted_edge)
    neg_veto_ok = (dneg.pick is None and f0.target.casefold() in dneg.vetoed)

    # --- untrusted CC0 record cannot be admitted ----------------------------
    bad_prov = {"edge_kind": "unknown", "source": "system", "source_type": "system"}
    d_bad = rgr.read_relation_probe(
        f0.subject, [f0.target],
        rgr.RelationEvidenceBundle((), (m2_record(f0, provenance=bad_prov),)),
        trust=_is_trusted_edge)
    untrusted_ok = d_bad.pick is None

    # --- matched READ/SHAM on REAL records ----------------------------------
    ev = rgr.RelationEvidenceBundle((), tuple(m2_record(f) for f in facts[:20]))
    cr, cs = rgr.new_counters(), rgr.new_counters()
    dr = rgr.graded_relation_pick(f0.subject, [f0.target], ev, enabled=True,
                                  trust=_is_trusted_edge, counters=cr)
    ds = rgr.graded_relation_pick(f0.subject, [f0.target], ev, enabled=True,
                                  trust=rgr.wrong_tag_trust, counters=cs)
    matched = ("production_calls", "scorer_calls", "trust_calls", "records_scanned",
               "m1_scanned", "m2_scanned")
    sham_ok = (ds.pick is None and all(cr[k] == cs[k] for k in matched))

    # --- bank-conditioned graded conditions (structural planes) -------------
    plane = collections.Counter()
    for it in bank:
        for cond in ("near", "far", "foil", "negative"):
            q = it[cond]
            subj, opts = q["subject"], list(q["candidates"])
            cond_facts = cc0.BY_SUB.get(subj, ())
            records = tuple(m2_record(f) for f in cond_facts)
            # The negative condition is signalled ONLY by negated teaching
            # surfaces (no gold key, no item flag) -- mirror the live driver.
            records = tuple(apply_session_negation(
                records, demos_for(it, cond)))
            dg = rgr.read_relation_probe(
                subj, opts, rgr.RelationEvidenceBundle((), records),
                trust=_is_trusted_edge)
            plane[cond + "_records"] += len(records)
            plane[cond + "_picks"] += dg.pick is not None
            if cond in ("foil", "negative") and dg.pick is not None:
                plane["reject_violations"] += 1

    n = len(facts)
    result = {
        "schema": "relation_general_replay_v1",
        "bank_items": len(bank),
        "bank_validation_errors": len(errors),
        "frozen_snapshot_sha256": hashlib.sha256(
            open(cc0.SNAPSHOT, "rb").read().replace(b"\r\n", b"\n")
        ).hexdigest(),
        "relation_mix": dict(sorted(by_rel.items())),
        "records_replayed": n,
        "m3_is_a_only": {
            "records_rejected": m3_counts["records_rejected"],
            "records_admitted": m3_counts["records_admitted"],
            "reject_rate": round(m3_counts["records_rejected"] / n, 4),
            "picks": m3_picks,
            "samples": m3_samples,
        },
        "relation_general": {
            "records_rejected": rgr_counts["records_rejected"],
            "records_admitted": rgr_counts["records_admitted"],
            "admit_rate": round(rgr_counts["records_admitted"] / n, 4),
            "picks": rgr_picks,
            "samples": rgr_samples,
        },
        "negation_veto_on_real_record": neg_veto_ok,
        "untrusted_real_record_refused": untrusted_ok,
        "matched_read_sham": sham_ok,
        "sham_counts": {"read": {k: cr[k] for k in matched},
                        "sham": {k: cs[k] for k in matched}},
        "graded_planes": dict(sorted(plane.items())),
        "anchor_live_run": {
            "staged_m2": 192, "records_rejected": 192,
            "records_admitted": 0, "near": 0.0, "far": 0.0,
            "source": "scratch/rsi_cc0_live_out3/rsi_m123.json"},
        "deployable": False,
        "notes": ("admission boundary is deployable-shape; picks use rank-derived "
                  "confidence as an oracle-shaped stand-in and are NON-DEPLOYABLE; "
                  "the live A/B is the endpoint for picks"),
    }
    out = os.path.join(HERE, "relation_general_reader_replay_results.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, sort_keys=True)

    ok = (result["m3_is_a_only"]["reject_rate"] == 1.0
          and result["relation_general"]["admit_rate"] == 1.0
          and neg_veto_ok and untrusted_ok and sham_ok
          and plane["reject_violations"] == 0)
    result["replay"] = "PASS" if ok else "FAIL"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, sort_keys=True)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
