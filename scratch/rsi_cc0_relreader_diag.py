#!/usr/bin/env python3
"""Read-only boot-free diagnostic of the live READ arm's saved store.

No engine boot, no store write, no answer-key field read. It replays the exact
staging + reader calls on the SAVED graph and the frozen CC0 snapshot, and
reports why the generalized reader admitted 192 records but emitted no pick.
"""
from __future__ import annotations
import collections
import json
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (HERE, os.path.join(REPO, "scripts"),
           os.path.join(REPO, "ravana", "src"),
           os.path.join(REPO, "ravana_ml", "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import m123_preflight as pf                 # noqa: E402
import m123_cc0_runner as runner            # noqa: E402
import measure_rsi_cc0 as cc0               # noqa: E402
import measure_tra_k as mtk                 # noqa: E402
import relation_general_reader as rgr       # noqa: E402

STORE = os.path.join(HERE, "rsi_cc0_relread_data", "m123", "rsi_m123",
                     "ravana_weights.pkl")


def main():
    with open(STORE, "rb") as fh:
        state = pickle.load(fh)
    views0 = runner.typed_slot_views_from_graph(state.get("graph"))
    views = [{k: getattr(v, k, "") for k in (
        "source", "relation_type", "target", "type_label", "edge_kind",
        "edge_source", "source_type", "confidence")} for v in views0]
    print(json.dumps({"store": os.path.relpath(STORE, REPO),
                      "graph_views": len(views)}, indent=1))

    items = cc0.build_items()
    items = runner.select_items("rsi", cc0, items, 1)
    summary = collections.Counter()
    reasons = collections.Counter()
    conf = collections.Counter()
    rows = []
    for it in items:
        for cond in ("near", "far", "foil", "negative"):
            q = it[cond]
            subject = str(q["subject"])
            options = [str(c) for c in q["candidates"]]
            snap = runner.cc0_relation_evidence(subject)
            denied = ()
            cnt = collections.Counter()
            bundle = pf.stage_arm_evidence(
                subject, options, ledger_records=[], graph_views=views,
                snapshot_evidence=snap, negated_pairs=denied,
                arm="M1+M2+M3", counters=cnt)
            recs = list(bundle.m2_subject_evidence)
            labels = [r["label"] for r in recs]
            conf.update(round(float(r.get("confidence", 0.0)), 3) for r in recs)
            summary["records"] += len(recs)
            summary["labels_in_options"] += sum(
                1 for lab in labels
                if lab.strip().casefold() in {o.strip().casefold() for o in options})
            summary["negated"] += sum(1 for r in recs if r.get("negated"))
            cnt2 = collections.Counter()
            d = rgr.graded_relation_pick(subject, options, bundle, enabled=True,
                                         counters=cnt2)
            reasons[str(getattr(d, "reason", "None"))] += 1
            summary["decisions"] += 1
            summary["picks"] += int(d is not None and d.pick is not None)
            rows.append({"item": it["item_id"], "pool": it["pool"],
                         "condition": cond, "subject": subject,
                         "options": options, "n_records": len(recs),
                         "labels": labels[:8],
                         "confidences": sorted({round(float(r.get("confidence", 0.0)), 3)
                                                for r in recs}),
                         "reason": getattr(d, "reason", None),
                         "scores": getattr(d, "scores", {}),
                         "counters": dict(cnt2)})
    print(json.dumps({"summary": dict(summary), "reasons": dict(reasons),
                      "staged_confidence_histogram": dict(conf),
                      "rows": rows}, indent=1, default=str))


if __name__ == "__main__":
    main()
