#!/usr/bin/env python3
"""Boot-free credibility check of the licensed source records for 3 F5 items."""
import json
import os
import sys
import hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.dirname(HERE)
for p in (WT, os.path.join(WT, "scripts"), os.path.join(WT, "ravana", "src"),
          os.path.join(WT, "ravana_ml", "src"), HERE):
    sys.path.insert(0, p)
import m123_preflight as pf                        # noqa: E402
import m123_combined_runner as runner              # noqa: E402
from ravana.learn import source_arbitration as sa  # noqa: E402

items, _ = pf.load_bank()
sel = runner.select_items("trak", runner.mtk, items, 20, True)
out = {}
for iid in ("tra_k_0180", "tra_k_0193", "tra_k_0025"):
    it = next(i for i in sel if i["item_id"] == iid)
    out[iid] = []
    for f in runner.channel_source_facts(it):
        if f.get("object") not in ("quartz", "fountain", "fluid environmental material",
                                   "feature type"):
            continue
        a = runner.as_assertion(f)
        out[iid].append({
            "label": f["object"], "sense": f["sense"],
            "evidence_kind": f["text_evidence_kind"],
            "role": f.get("evidence_role", "<projected away>"), "source_id": f["source_id"],
            "credibility": sa.source_credibility(a),
            "slot_confidence": round(0.5 + 0.5 * sa.source_credibility(a), 4),
            "separated_confidence": round(0.2 * sa.source_credibility(a), 4),
        })
payload = json.dumps(out, indent=1, sort_keys=True)
with open(os.path.join(HERE, "trak_m123_f5_classify", "credibility.json"),
          "w", encoding="utf-8", newline="\n") as fh:
    fh.write(payload + "\n")
print(payload)
