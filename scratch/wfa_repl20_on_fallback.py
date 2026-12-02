#!/usr/bin/env python
"""RUNTIME-BLOCKED FALLBACK ON probe (not the pre-registered three-arm verdict).

The shipped adapter's ON arm crashed twice at n=20 with
``RuntimeError: dictionary changed size during iteration`` inside production
graph-read loops, both times while running the *invalidation* arm
(engine_memory._activate_from_input, measure_learn5_wfa._iter_graph_edges).
The engine's background web-learning thread mutates the graph concurrently.

This fallback keeps EVERYTHING else identical to the shipped adapter --
same module, same StagingProxy / StagedEndorsementResponder, same engine,
same copied store, same flag, same prompts, same production run_pd_arms /
process_dissociation / pd_quality_counters -- but calls run_pd_arms with
invalidation=None and forced_choice=None. Those are the two arms not needed
for I/E/R/F or the unparseable counter, and the invalidation arm is the one
that crashed. No gate, threshold, item, prompt, scorer or noise constant is
changed. The result is a bounded mechanism probe, NOT a full three-arm
verdict and NOT a substitute for the pre-registered L1-L7 decision.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import wfa_unsat_live_ab as ad  # shipped adapter, unmodified
wfa = ad.wfa
ua = ad.ua

OUT = HERE / "wfa_repl20_on_fallback.json"


def main():
    items = wfa.build_items()
    sel = ad.select_items(items, 20)
    os.environ[ua.FLAG] = "1"
    for k in ("RAVANA_SOURCE_EVAL", "RAVANA_DURABLE_PROVENANCE",
              "RAVANA_PRIOR_ACT_TRACE"):
        os.environ[k] = "0"
    store = ad.make_store_copy("ON_FALLBACK")
    from ravana.chat.engine import CognitiveChatEngine
    t0 = time.time()
    eng = CognitiveChatEngine(data_dir=str(store), user_suffix="")
    boot = round(time.time() - t0, 2)

    staging, audit_log = [], []
    orig = ua.apply_at_emission
    ua.apply_at_emission = ad._spy_apply
    ad._AUDIT_LOG.clear()
    try:
        inc = ad.StagedEndorsementResponder(eng, "inclusion", staging)
        exc = ad.StagedEndorsementResponder(eng, "exclusion", staging)
        arms = wfa.WFAArms(inclusion=inc, exclusion=exc, invalidation=None,
                           parametric=None, forced_choice=None)
        records = [{"id": it["id"], "pool": it["pool"], "kind": it["kind"]}
                   for it in sel]
        wfa.run_pd_arms(sel, records, arms)
        eps = {}
        for pool in ad.POOLS:
            eps[pool] = {}
            eps[pool].update(wfa.process_dissociation(records, pool))
            eps[pool].update(wfa.pd_quality_counters(records, pool))
        eps.update(wfa.pd_quality_counters(records))
        rows = [{k: r.get(k) for k in ("id", "pool", "kind",
                "pd_inclusion_text", "pd_inclusion_decision",
                "pd_inclusion_unparseable", "pd_exclusion_text",
                "pd_exclusion_decision", "pd_exclusion_unparseable")}
                for r in records]
    finally:
        ua.apply_at_emission = orig

    out = {
        "experiment": "wfa_unsat_live_repl20_on_fallback",
        "status": "runtime-blocked fallback, NOT the pre-registered 3-arm verdict",
        "reason": "ON arm crashed twice at n=20 in background-thread graph race "
                  "during invalidation turns; only R/E arms retained",
        "base_commit": ad.wfa_subprocess_head(),
        "manifest_sha256": wfa.item_manifest_hash(wfa.build_items()),
        "n_items": len(sel), "n_per_pool_per_kind": 20,
        "full_bank_verdict": False, "flag": ua.FLAG,
        "store": str(store), "boot_s": boot,
        "elapsed_s": round(time.time() - t0, 2),
        "endpoints": eps,
        "manipulation": {
            "boundary_calls": len(ad._AUDIT_LOG),
            "applied_calls": sum(1 for a in ad._AUDIT_LOG if a["applied"]),
            "modes": sorted({a.get("mode") for a in ad._AUDIT_LOG if a["applied"]}),
            "stored_confidence": sorted({a.get("stored_confidence")
                                         for a in ad._AUDIT_LOG if a["applied"]}),
        },
        "raw_rows": rows,
        "boundary_audit": ad._AUDIT_LOG,
    }
    OUT.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print("fallback ON written:", OUT)
    for p in ad.POOLS:
        ep = eps[p]
        print(p, {k: ep.get(k) for k in ("n_pd_gap", "n_pd_decoy", "I", "E",
               "R", "F", "E_credible", "pd_unparseable_rate", "exclusion_margin")})


if __name__ == "__main__":
    main()
