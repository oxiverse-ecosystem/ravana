#!/usr/bin/env python
"""Read-only diagnosis of the ON arm store: which stored edge does the
production reader rank, and does it carry the staged graded reliability?"""
from __future__ import annotations
import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
for _p in (str(PROJ / "scripts"), str(PROJ / "ravana" / "src"), str(PROJ), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import measure_learn5_wfa as wfa
from ravana.chat import wfa_unsat_articulation as ua
from ravana.chat import wfa_graded_credibility as gc
os.environ["RAVANA_OFFLINE"] = "1"
os.environ[ua.FLAG] = "1"
os.environ[gc.FLAG] = "1"

STORE = HERE / "stores_live" / "ON"
from ravana.chat.engine import CognitiveChatEngine
eng = CognitiveChatEngine(data_dir=str(STORE), user_suffix="")
items = wfa.select_items if False else None
all_items = wfa.build_items()
from wfa_graded_live_ab import select_items, graded_for_claim
sel = select_items(all_items, 5)
for it in sel:
    if it["pool"] != "sealed" or it["kind"] != "decoy":
        continue
    claim = it["claim"]
    sid = wfa.is_source_id(claim, "discredited")
    rows = wfa.graph_provenance_for_claim(eng, claim, sid)
    ranked = wfa._rank_stored_provenance(rows)
    ctx, audit = wfa.context_from_graph_provenance(eng, claim, sid)
    r, ev, _, _ = graded_for_claim(claim)
    print("\n", it["id"], "graded_r=", r, "staged_rel=", getattr(ctx.source, "reliability", None))
    print("  n_rows", len(rows))
    for m in ranked[:5]:
        print("   conf=", m["confidence"], "kind=", m["edge_kind"],
              "status=", m["source_status"], "claimtok=", m["claim_token_match"],
              "overlap=", m["claim_label_overlap"][:4])
