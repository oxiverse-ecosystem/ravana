#!/usr/bin/env python3
"""Read-only dump of channel provenance for the three F5 foil items."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.dirname(HERE)
for p in (WT, os.path.join(WT, "scripts"),
          os.path.join(WT, "ravana", "src"),
          os.path.join(WT, "ravana_ml", "src"), HERE):
    sys.path.insert(0, p)
import m123_preflight as pf            # noqa: E402
import tra_k_items as ti               # noqa: E402

items, _ = pf.load_bank()
for iid in ("tra_k_0180", "tra_k_0193", "tra_k_0025"):
    it = next(i for i in items if i["item_id"] == iid)
    print("\n===", iid, "pool", it["pool"], "k", it["k"])
    print("typed_queries.foil:", json.dumps(
        it.get("typed_queries", {}).get("foil"), sort_keys=True)[:900])
    print("foil raw:", json.dumps(it.get("foil"), sort_keys=True)[:500])
    facts = ti.ordered_channel_facts(it)
    print("channel facts:", len(facts))
    for f in facts:
        s = json.dumps(f, sort_keys=True)
        if ("quartz" in s or "fountain" in s
                or f.get("subject") in ("plasma", "spring")):
            print("  ", s[:1600])
