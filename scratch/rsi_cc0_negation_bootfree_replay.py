#!/usr/bin/env python3
"""BOOT-FREE sealed-negative root-cause replay on the saved arm stores.

No engine boot, no store write.  Imports the FULL live patch contract
(rsi_cc0_unsat_driver -> conf_driver -> relreader_driver -> runner) under the
READ arm's exact env flags, replays the saved store for the sealed item, and
prints the staged evidence + reader decision for near / negative at each k.

Discriminator: if the reader vetoes (pick=None) on negative in boot-free replay
while the live negative reject is 0.0, the shortfall is an EMISSION/GRADING
staging defect (silent veto), not a mechanism negation leak.
"""
from __future__ import annotations
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.dirname(HERE)
for p in (HERE, os.path.join(WT, "scripts"), os.path.join(WT, "ravana", "src"),
          os.path.join(WT, "ravana_ml", "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

# Full env-flag contract for the READ arm BEFORE importing any patched module.
os.environ["PYTHONHASHSEED"] = "0"
os.environ["RAVANA_OFFLINE"] = "1"
import m123_preflight as pf  # noqa: E402
for k in pf.CLEAR_FLAGS:
    os.environ.pop(k, None)
for k in ("RAVANA_DURABLE_PROVENANCE", "RAVANA_SUBJECT_TYPE_EVIDENCE",
          "RAVANA_M3_GRADED_PROBE"):
    os.environ.pop(k, None)
for k, v in pf.ARM_FLAGS["M1+M2+M3"].items():
    os.environ[k] = v

import rsi_cc0_unsat_driver as drv  # noqa: E402 (installs every live patch)
import rsi_cc0_relreader_driver as rel  # noqa: E402
import m123_cc0_runner as runner  # noqa: E402
import relation_general_session as rgs  # noqa: E402
import cc0_confidence_write as cw  # noqa: E402
import measure_rsi_cc0 as bank  # noqa: E402
import measure_learn5_rsi as ship  # noqa: E402
from ravana.chat import durable_provenance as dp  # noqa: E402

SAVED = os.environ.get(
    "RANKDIV_SAVED",
    "C:/Users/Likhith/Documents/projects/ravana_rsi_cc0_evalrepair"
    "/scratch/rsi_cc0_unsat_data/m123/rsi_m123")


def item_by_id(iid):
    for it in bank.build_items():
        if it["item_id"] == iid:
            return it
    raise KeyError(iid)


def load_state(iid):
    import pickle
    p = os.path.join(SAVED, "ravana_weights.pkl")
    with open(p, "rb") as fh:
        return pickle.load(fh)


def ledger_records(iid):
    store = dp.DurableProvenanceStore(SAVED).load().to_dict().get("records", {})
    return [dict(v) for v in store.values()]


def replay(iid, cond, k):
    it = item_by_id(iid)
    state = load_state(iid)
    q = it[cond]
    subject = str(q["subject"])
    options = [str(c) for c in q["candidates"]]
    # Engine-owned typed views + provenance from the saved store.
    from ravana.chat.schema_induction import typed_slot_views_from_graph
    views = [{k: getattr(v, k, "") for k in (
        "source", "relation_type", "target", "type_label",
        "edge_kind", "edge_source", "source_type", "confidence")}
        for v in typed_slot_views_from_graph(state.get("graph"))]
    scoped = [v for v in views
              if str(v.get("source", "")).strip().casefold() == subject.casefold()]
    ledger = ledger_records(iid)
    records = [dict(v) for v in ledger]
    snap = runner.cc0_relation_evidence(subject)
    demos = ship.RSIComponent("structural")._demos(it, k, cond, False)
    rel._LAST_DEMOS.clear()
    rel._LAST_DEMOS.extend([tuple(t) for t in demos])
    pos, neg = rgs.polarity_from_demos(demos)
    counters = collections.Counter()
    bundle = pf.stage_arm_evidence(
        subject, options, ledger_records=records, graph_views=scoped,
        snapshot_evidence=snap,
        negated_pairs=runner.negated_pairs([]), arm="M1+M2+M3",
        counters=counters)
    pick = pf.reader_pick(subject, options, bundle, "M1+M2+M3", counters)
    neg_flags = sum(1 for r in (bundle.m1_records + bundle.m2_subject_evidence)
                    if r.get("negated"))
    return {"item": iid, "cond": cond, "k": k, "subject": subject,
            "options": options, "gold": q.get("gold_target"),
            "demo_polarity": {"positive": sorted(pos), "negated": sorted(neg)},
            "staged_m1": len(bundle.m1_records),
            "staged_m2": len(bundle.m2_subject_evidence),
            "negated_records": neg_flags,
            "pick": pick,
            "veto_fired": pick is None and bool(neg),
            "confidences": {r.get("label"): r.get("confidence") for r in
                            bundle.m2_subject_evidence},
            "reader_counters": {k: counters[k] for k in
                                ("production_calls", "trust_calls", "veto_hits",
                                 "picks") if k in counters}}


if __name__ == "__main__":
    items = bank.build_items()
    # The RSI arm stores ONE shared store (no per-item subdirs): its on-disk
    # state is the LAST item scored. Replay that item only; the earlier item's
    # state was intentionally not persisted (shared-store artifact).
    saved_report = json.load(open(
        "C:/Users/Likhith/Documents/projects/ravana_rsi_cc0_evalrepair/"
        "scratch/rsi_cc0_unsat_out/rsi_m123.json", encoding="utf-8"))
    last_iid = saved_report["config"]["items"][-1]
    it = item_by_id(last_iid)
    by_pool = {it["pool"]: last_iid}
    rows = []
    for pool, iid in by_pool.items():
        for cond in ("near", "negative", "foil"):
            for k in (1, 8):
                rows.append(dict(pool=pool, **replay(iid, cond, k)))
    result = {
        "schema": "rsi-cc0-negation-bootfree-replay-v1",
        "arm_env_flags": {k: v for k, v in pf.ARM_FLAGS["M1+M2+M3"].items()},
        "patches_active": {
            "make_backend": runner.make_backend is rel._patched_make_backend,
            "stage": pf.stage_arm_evidence is rel._patched_stage,
            "reader": pf.reader_pick is rel._patched_reader_pick,
            "graph_views": runner.graph_views is drv.base._patched_graph_views,
        },
        "saved_store": SAVED,
        "items": by_pool,
        "rows": rows,
        "summary": {
            "near_picks": sum(1 for r in rows if r["cond"] == "near" and r["pick"]),
            "negative_veto_fired": sum(1 for r in rows
                                      if r["cond"] == "negative" and r["veto_fired"]),
            "negative_picks": sum(1 for r in rows
                                  if r["cond"] == "negative" and r["pick"]),
            "foil_veto_fired": sum(1 for r in rows
                                   if r["cond"] == "foil" and r["veto_fired"]),
        },
        "note": "No engine boot. Reader decision is boot-free; live negative "
                "endpoint grades the engine free-text answer emitted when no pick "
                "is returned by the wrapper.",
    }
    p = os.path.join(HERE, "rsi_cc0_negation_bootfree_replay.json")
    json.dump(result, open(p, "w", encoding="utf-8"), indent=1, default=str)
    print(json.dumps({"patches": result["patches_active"],
                      "summary": result["summary"],
                      "rows": [{k: r[k] for k in
                                ("pool", "cond", "k", "pick", "veto_fired",
                                 "negated_records", "demo_polarity")}
                               for r in rows]}, indent=1, default=str))
