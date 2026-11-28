#!/usr/bin/env python3
"""BOOT-FREE, READ-ONLY classification of the repl20 M123 F5 foil picks.

Does NOT regrade rows, relax F5, change gates/thresholds/items/scoring, boot an
engine, or write to any arm store. It reuses the FROZEN runner/staging code to
reproduce the 3 M123 picks / 0 ARBITRATION picks, then prints the staged
evidence provenance, arm state and M3 reader decision for each foil pick.

Inputs (frozen, read-only):
  repl20 worktree scratch/m123_ab_out_repl20/{trak_m123,trak_arb,trak_sham}.json
  repl20 worktree scratch/m123_ab_data_repl20/trak_<tag>/<item_id>/ stores
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.dirname(HERE)
for _p in (WT, os.path.join(WT, "scripts"),
           os.path.join(WT, "ravana", "src"),
           os.path.join(WT, "ravana_ml", "src"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import m123_preflight as pf                                    # noqa: E402
import m3_graded_probe as m3                                   # noqa: E402
import m123_combined_runner as runner                          # noqa: E402
from ravana.chat import durable_provenance as dp               # noqa: E402
from ravana.learn import subject_type_evidence as ste          # noqa: E402

REPL20 = "C:/Users/Likhith/Documents/projects/ravana_trak_arb_repl20"
ARM_DIR_BASE = os.path.join(REPL20, "scratch", "m123_ab_data_repl20")
OUT_DIR = os.path.join(REPL20, "scratch", "m123_ab_out_repl20")
MY_OUT = os.path.join(HERE, "trak_m123_f5_classify")
FOIL_ITEMS = ("tra_k_0180", "tra_k_0193", "tra_k_0025")
ARMS = (("M1+M2+M3", "m123"), ("ARBITRATION", "arb"), ("SHAM", "sham"))


def sha(path):
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as fh:
        raw = fh.read()
    return hashlib.sha256(raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")).hexdigest()


def tree_hashes(root):
    out = {}
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            p = os.path.join(dirpath, name)
            out[os.path.relpath(p, root).replace("\\", "/")] = sha(p)
    return out


def arm_state(tag):
    with open(os.path.join(OUT_DIR, "trak_%s.json" % tag), encoding="utf-8") as fh:
        rep = json.load(fh)
    return {
        "arm": rep["arm"], "tag": rep["tag"], "status": rep["status"],
        "scored": rep["scored"], "falsifiers_local": rep["falsifiers_local"],
        "flags": rep["config"]["arm_flags"],
        "arbitration_flag": rep["guard"]["arbitration"]["env_flag"],
        "flag_isolation_ok": rep["guard"]["arbitration"]["flag_isolation_ok"],
        "overlay_calls": rep["guard"]["arbitration"]["overlay_calls"],
        "module_decisions": rep["guard"]["arbitration"]["module_decisions"],
        "reject_probe": rep["guard"]["negation_control"]["reject_condition_probe"],
        "counters_picks": rep["counters"].get("picks"),
        "elapsed_s": rep["elapsed_s"],
    }


def read_item_store(arm_dir, item_id):
    p = os.path.join(arm_dir, item_id, "ravana_weights.pkl")
    with open(p, "rb") as fh:
        state = pickle.load(fh)
    graph = state.get("graph")
    views = [{"source": str(getattr(v, "source", "") or ""),
              "type_label": str(getattr(v, "type_label", "") or ""),
              "confidence": getattr(v, "confidence", 0.0),
              "edge_kind": str(getattr(v, "edge_kind", "") or ""),
              "relation_type": str(getattr(v, "relation_type", "") or "")}
             for v in runner.typed_slot_views_from_graph(graph)]
    ledger_obj = dp.DurableProvenanceStore(os.path.join(arm_dir, item_id)).load()
    records = [dict(v) for v in ledger_obj.to_dict().get("records", {}).values()]
    return views, records


def trace(arm, tag, item_id, cond):
    arm_dir = os.path.join(ARM_DIR_BASE, "trak_%s" % tag)
    views, ledger = read_item_store(arm_dir, item_id)
    # Select the same item objects the frozen runner selected (hash-seeded).
    all_items, _channel = pf.load_bank()
    items = runner.select_items("trak", runner.mtk, all_items, 20, True)
    it = next(i for i in items if i["item_id"] == item_id)
    q = runner.mtk.query_for(it, cond)
    subject = str(q["subject"])
    options = [str(c) for c in q["candidates"]]
    surfaces = runner.mtk.teaching_surfaces(it, it["k"], cond,
                                           runner.mtk.CHANNEL_ARM)
    negated = runner.negated_pairs(surfaces)
    if arm in ("ARBITRATION", "SHAM"):
        cnt_tmp = collections.Counter()
        if int(it.get("k") or 0) >= 1:
            scoped = runner.arbitrated_views(
                subject, runner.channel_source_facts(it), arm, cnt_tmp)
        else:
            scoped = []
        arb_trace = {"arbitrated_views": [dict(v) for v in scoped],
                     "arb_counters": dict(cnt_tmp)}
    else:
        scoped = [v for v in views
                  if str(v["source"]).strip().casefold() == subject.casefold()]
        arb_trace = {}
    snap, _ = ste.evidence_for_subject(subject, ste.load_snapshot())
    cnt = collections.Counter()
    bundle = pf.stage_arm_evidence(
        subject, options, ledger_records=ledger, graph_views=scoped,
        snapshot_evidence=snap, negated_pairs=negated, arm=arm, counters=cnt)
    trust = m3.wrong_tag_trust if arm == "SHAM" else None
    dec = m3.graded_probe_pick(subject, options, bundle, enabled=True,
                               counters=cnt,
                               **({} if trust is None else {"trust": trust}))
    return {
        "arm": arm, "tag": tag, "item": item_id, "condition": cond,
        "item_k": it.get("k"), "item_pool": it.get("pool"),
        "subject": subject, "options": options,
        "stored_graph_view_count": len(views),
        "stored_type_label_views": [v for v in views if v["type_label"]],
        "scoped_graph_views": scoped,
        "ledger_records": ledger,
        "snapshot_evidence": [
            {"source": str(getattr(e, "source", "")),
             "source_url": str(getattr(e, "source_url", "")),
             "type_name": str(getattr(e, "type_name", "")),
             "relation": str(getattr(e, "relation", "")),
             "confidence": getattr(e, "confidence", None)}
            for e in snap],
        "negated_pairs": sorted(negated),
        "staged_m1": [dict(r) for r in bundle.m1_records],
        "staged_m2": [dict(r) for r in bundle.m2_subject_evidence],
        "reader": {
            "pick": dec.pick, "reason": dec.reason, "margin": dec.margin,
            "scores": dec.scores, "vetoed": list(dec.vetoed),
            "admitted": list(dec.admitted), "source": dec.source,
            "subject": dec.subject, "options": list(dec.options),
        },
        "counters": dict(cnt),
        **arb_trace,
    }


def main():
    os.makedirs(MY_OUT, exist_ok=True)
    out = {"schema": "trak-m123-f5-classify-v1",
           "probe": "scratch/trak_m123_f5_classify_probe.py",
           "read_only": True, "engine_booted": False,
           "frozen_module_sha256_lf": {},
           "arm_states": {}, "reject_probe_replay": {}, "traces": []}
    for name in ("m123_preflight.py", "m3_graded_probe.py",
                 "m123_combined_runner.py"):
        out["frozen_module_sha256_lf"][name] = sha(
            os.path.join(HERE, name)) if os.path.isfile(os.path.join(HERE, name)) \
            else sha(os.path.join(REPL20, "scratch", name))
    for name in ("scripts/measure_tra_k.py", "scripts/tra_k_items.py",
                 "ravana/src/ravana/chat/durable_provenance.py",
                 "ravana/src/ravana/learn/subject_type_evidence.py",
                 "ravana/src/ravana/learn/source_arbitration.py"):
        out["frozen_module_sha256_lf"][name] = sha(os.path.join(WT, name))

    for arm, tag in ARMS:
        out["arm_states"][tag] = arm_state(tag)

    all_items, _ = pf.load_bank()
    items = runner.select_items("trak", runner.mtk, all_items, 20, True)
    # Hash only the touched item stores (full arm trees are ~3.7 GB each).
    before = {}
    for arm, tag in ARMS[:2]:
        for item_id in FOIL_ITEMS:
            p = os.path.join(ARM_DIR_BASE, "trak_%s" % tag, item_id)
            before[(tag, item_id)] = tree_hashes(p)
    for arm, tag in ARMS:
        print("REPLAY", tag, flush=True)
        out["reject_probe_replay"][tag] = runner.offline_reject_probe(
            items, arm, os.path.join(ARM_DIR_BASE, "trak_%s" % tag))
    for key, old in before.items():
        tag, item_id = key
        new = tree_hashes(os.path.join(ARM_DIR_BASE, "trak_%s" % tag, item_id))
        if old != new:
            raise SystemExit("READ-ONLY VIOLATION: %s/%s changed" % key)

    for item_id in FOIL_ITEMS:
        for arm, tag in ARMS[:2]:    # M123 + ARBITRATION; SHAM checked via replay
            for cond in ("foil", "negative", "unrelated"):
                out["traces"].append(trace(arm, tag, item_id, cond))

    path = os.path.join(MY_OUT, "classification.json")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
    print("WROTE", path)
    print("REPLAY", {k: (v["rows"], v["picks"]) for k, v in
                     out["reject_probe_replay"].items()})
    for t in out["traces"]:
        if t["condition"] == "foil":
            print(t["tag"], t["item"], "pick=", t["reader"]["pick"],
                  "reason=", t["reader"]["reason"],
                  "scores=", t["reader"]["scores"],
                  "margin=", t["reader"]["margin"])


if __name__ == "__main__":
    main()
