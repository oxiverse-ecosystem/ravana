#!/usr/bin/env python3
"""READ-ONLY boot-free probe: what do the stored CC0 edges actually look like?

No engine boot, no store write. Loads a saved pkl graph read-only, selects the
same 2 items the live A/B used, and prints the stored typed-slot views for the
query subjects plus the CC0 snapshot facts for those subjects.
"""
from __future__ import annotations
import os, sys, pickle, collections
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (HERE, os.path.join(REPO, "scripts"), os.path.join(REPO, "ravana", "src"),
           os.path.join(REPO, "ravana_ml", "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import m123_preflight as pf
import m123_cc0_runner as runner
import measure_rsi_cc0 as cc0
import ri_realchannel_probe as pb
from ravana.chat.schema_induction import typed_slot_views_from_graph

STORE = os.environ.get("CC0_PROBE_STORE", os.path.join(
    os.path.dirname(os.path.dirname(HERE)), "ravana_rsi_relreader", "scratch",
    "rsi_cc0_relread_data", "m123", "rsi_m123", "ravana_weights.pkl"))


def main():
    with open(STORE, "rb") as fh:
        state = pickle.load(fh)
    graph = state.get("graph")
    views = [{k: getattr(v, k, "") for k in (
        "source", "relation_type", "target", "type_label", "edge_kind",
        "edge_source", "source_type", "confidence")}
        for v in typed_slot_views_from_graph(graph)]
    items = runner.select_items("rsi", cc0, cc0.build_items(), 1)
    by_sub = collections.defaultdict(list)
    for v in views:
        by_sub[str(v["source"]).strip().casefold()].append(v)
    for it in items:
        for cond in ("near", "far"):
            q = it[cond]
            subj = str(q["subject"])
            opts = [str(c) for c in q["candidates"]]
            rows = by_sub.get(subj.strip().casefold(), [])
            conf = pf.view_confidence(views, subj, opts[0])
            facts = [(f.relation, f.target, f.rank, f.credibility)
                     for f in pb.BY_SUB.get(subj, [])]
            print("\nITEM", it["item_id"], it["pool"], cond, "subject", subj)
            print("  options", opts)
            print("  cc0_facts", facts)
            print("  n_stored_views_for_subject", len(rows), "view_conf(opt0)=", conf)
            for v in rows[:12]:
                print("    view", v)


if __name__ == "__main__":
    main()
