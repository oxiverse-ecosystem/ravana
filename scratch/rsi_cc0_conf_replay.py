#!/usr/bin/env python3
"""BOOT-FREE replay: does the CC0 confidence write drive the exact reader?

Read-only on a saved READ-arm store (no engine boot, no store write). For each
selected item and condition it applies the SAME write path, staging and reader
the live driver uses, and prints the per-condition decision so the graded
confidence is shown to reach the decision (skill 1: validate the probe).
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
from relation_general_session import apply_session_negation
from ravana.chat.schema_induction import typed_slot_views_from_graph

STORE = os.environ.get("CC0_REPLAY_STORE", os.path.join(
    os.path.dirname(os.path.dirname(HERE)), "ravana_rsi_relreader", "scratch",
    "rsi_cc0_relread_data", "m123", "rsi_m123", "ravana_weights.pkl"))


def main():
    with open(STORE, "rb") as fh:
        state = pickle.load(fh)
    base_graph = state.get("graph")
    items = runner.select_items("rsi", cc0, cc0.build_items(), 1)
    rows = []
    summary = collections.Counter()
    for it in items:
        for cond in ("near", "far", "foil", "negative"):
            q = it[cond]
            subject = str(q["subject"])
            options = [str(c) for c in q["candidates"]]
            # Fresh in-memory copy of the stored graph (read-only source).
            g = pickle.loads(pickle.dumps(base_graph))
            fake = type("E", (), {"graph": g})
            # Session negation: negative condition negates the counterexample.
            denied = ()
            demos = ()
            if cond == "negative":
                denied = ((subject, str(q.get("counterexample_target") or "")),)
                demos = ((subject, "not part of", q.get("counterexample_target")),)
            wc = {}
            cw.write_cc0_confidence(fake, subjects=[subject],
                                    negated_pairs=denied, counters=wc, enabled=True)
            views = [{k: getattr(v, k, "") for k in (
                "source", "relation_type", "target", "type_label", "edge_kind",
                "edge_source", "source_type", "confidence")}
                for v in typed_slot_views_from_graph(g)]
            snap = runner.cc0_relation_evidence(subject)
            bundle = pf.stage_arm_evidence(
                subject, options, ledger_records=[], graph_views=views,
                snapshot_evidence=snap, negated_pairs=denied,
                arm="M1+M2+M3", counters=collections.Counter())
            records = apply_session_negation(bundle.m2_subject_evidence, demos)
            bundle = rgr.RelationEvidenceBundle(tuple(bundle.m1_records), tuple(records))
            cr = rgr.new_counters()
            d = rgr.graded_relation_pick(subject, options, bundle,
                                          enabled=True, counters=cr)
            pick = None if d is None else d.pick
            conf = {r["label"]: round(float(r.get("confidence", 0.0)), 3)
                    for r in records}
            gold = q.get("gold_target")
            ok = (gold is None and pick is None) or (gold is not None and pick == gold)
            summary[cond] += 1
            summary[cond + "_ok"] += int(ok)
            rows.append({"item": it["item_id"], "pool": it["pool"], "cond": cond,
                         "subject": subject, "options": options, "gold": gold,
                         "pick": pick, "ok": ok,
                         "staged_conf": conf,
                         "reason": None if d is None else d.reason,
                         "write": wc})
    out = {"summary": {k: summary[k] for k in sorted(summary)}, "rows": rows}
    print(json.dumps(out, indent=1, default=str))
    with open(os.path.join(HERE, "rsi_cc0_conf_replay_results.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=str)


if __name__ == "__main__":
    main()
