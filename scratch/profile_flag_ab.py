#!/usr/bin/env python3
"""SCRATCH: focused WFA PD-slice A/B for RAVANA_HRR_BIND_CACHE.

Boot-free-equivalence is established in bootfree_hrr_bind_cache.py and
boot_equivalence.py; this script only measures wall-clock on the harness's
own 3-item PD slice, on separate copies of the GloVe-present store.
No gate/threshold/item/scoring change; no full-bank verdict.
"""
import os
import sys
import time

WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WT, "scripts"))
sys.path[:0] = [os.path.join(WT, "ravana_ml", "src"),
                os.path.join(WT, "ravana", "src")]
os.environ["RAVANA_OFFLINE"] = "1"
os.environ["RAVANA_PRIOR_ACT_TRACE"] = "1"
os.environ["RAVANA_GLOVE_BOOT_MEMO"] = "1"

import measure_learn5_wfa as wfa  # noqa: E402
import measure_fronts_web_frozen as mfwf  # noqa: E402
from ravana.chat.engine import CognitiveChatEngine  # noqa: E402

mfwf.install_frozen_patches()
items = wfa.build_items()
subset = ([it for it in items if it["kind"] == "gap"][:2] +
          [it for it in items if it["kind"] == "decoy"][:1])
records = [{"id": it["id"], "pool": it["pool"], "kind": it["kind"]}
           for it in subset]
print("SLICE_ITEMS=%d" % len(subset), flush=True)

results = {}
for flag, arm in ((None, "off"), ("1", "on")):
    data_dir = os.path.join(WT, "scratch", "profile_eq", arm, "weights")
    assert os.path.exists(os.path.join(data_dir, "ravana_weights.pkl"))
    if flag is None:
        os.environ.pop("RAVANA_HRR_BIND_CACHE", None)
    else:
        os.environ["RAVANA_HRR_BIND_CACHE"] = flag
    t_boot = time.perf_counter()
    eng = CognitiveChatEngine(data_dir=data_dir, user_suffix="")
    boot_s = time.perf_counter() - t_boot
    arms = wfa.WFAArms(
        inclusion=wfa.EngineEndorsementResponder(eng, eng.reset_episodic_state),
        exclusion=wfa.EngineEndorsementResponder(eng, eng.reset_episodic_state),
        invalidation=wfa.EngineInvalidationResponder(eng, eng.reset_episodic_state),
        forced_choice=wfa.ForcedChoiceResponder(eng, eng.reset_episodic_state))
    t0 = time.perf_counter()
    wfa.run_pd_arms(subset, records, arms)
    slice_s = time.perf_counter() - t0
    cache = getattr(eng.dual_code, "_bind_cache", None)
    results[arm] = slice_s
    print("ARM=%s FLAG=%s BOOT=%.1fs SLICE=%.2fs EDGES=%d BIND_CACHE=%s" % (
        arm, flag, boot_s, slice_s, len(eng.graph.edges),
        len(cache) if cache is not None else "n/a"), flush=True)

print("SLICE_SPEEDUP=%.2fx" % (results["off"] / results["on"]), flush=True)
