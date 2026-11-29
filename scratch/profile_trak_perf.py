#!/usr/bin/env python3
"""SCRATCH profiler for the TRA-K full-bank runner path (no production edits).

Runs ONE item through the shipped mtk.run_sweep + the runner's own ArmBackend,
with a fresh per-item store copy, and times: store copy, engine boots, sweep,
save/reload, plus a cProfilecumulative table. Optionally repeats with the
existing default-off GloVe boot memo enabled to measure its effect.

Usage:
  python scratch/profile_trak_perf.py --out <report.json> --profile
"""
from __future__ import annotations

import argparse
import cProfile
import hashlib
import io
import json
import os
import pstats
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.dirname(HERE)
for _p in (WT, os.path.join(WT, "scripts"), os.path.join(WT, "ravana", "src"),
           os.path.join(WT, "ravana_ml", "src"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import m123_preflight as pf  # noqa: E402
import measure_tra_k as mtk  # noqa: E402
import m123_combined_runner as r  # noqa: E402


def run_one(item, arm, tag, memo, do_profile, label, re_cache=0):
    for key in tuple(os.environ):
        if key in pf.CLEAR_FLAGS or key in ("RAVANA_DURABLE_PROVENANCE",
                                           "RAVANA_SUBJECT_TYPE_EVIDENCE",
                                           "RAVANA_M3_GRADED_PROBE",
                                           "RAVANA_GLOVE_BOOT_MEMO"):
            os.environ.pop(key, None)
    os.environ["RAVANA_OFFLINE"] = "1"
    for k, v in pf.ARM_FLAGS[arm].items():
        os.environ[k] = v
    os.environ["RAVANA_GLOVE_BOOT_MEMO"] = memo
    cache_info = r.install_re_cache(re_cache)

    base = os.path.join(HERE, "perf_data_" + label)
    t0 = time.perf_counter()
    hashes = r.seed_data_dir(base)
    copy_s = time.perf_counter() - t0

    counters = __import__("collections").Counter()
    backend = r.make_backend("trak", arm, base, counters)
    backend.reset_for_item(item)
    boot_times = []
    orig_boot = backend._boot

    def timed_boot():
        t = time.perf_counter()
        eng = orig_boot()
        dt = time.perf_counter() - t
        boot_times.append(round(dt, 3))
        print("  BOOT", len(boot_times), round(dt, 2), "s", flush=True)
        return eng

    backend._boot = timed_boot
    prof = cProfile.Profile() if do_profile else None
    t0 = time.perf_counter()
    if prof:
        prof.enable()
    rows = mtk.run_sweep([item], backend=backend)
    elapsed = time.perf_counter() - t0
    if prof:
        prof.disable()
    rows_digest = hashlib.sha256(
        json.dumps(rows, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    out = {
        "label": label, "arm": arm, "memo": memo, "re_cache": cache_info,
        "item_id": item["item_id"],
        "k": item["k"], "pool": item["pool"],
        "store_copy_s": round(copy_s, 3), "sweep_s": round(elapsed, 2),
        "boots": len(boot_times), "boot_times_s": boot_times,
        "boot_total_s": round(sum(boot_times), 2),
        "turns": getattr(backend, "api_calls", {}).get("process_turn"),
        "rows": len(rows),
        "rows_sha256": rows_digest,
        "verdict_counts": {str(v): sum(
            1 for r in rows if r.get("output", {}).get("verdict") == v)
            for v in ("match", "reject", "no_answer")},
        "api_error": getattr(backend, "api_error", None),
        "store_hashes": hashes,
    }
    if prof:
        s = io.StringIO()
        pstats.Stats(prof, stream=s).strip_dirs().sort_stats("cumulative").print_stats(30)
        out["profile_top"] = s.getvalue()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--arms", default="OFF", help="comma-separated arm names")
    ap.add_argument("--memos", default="0", help="comma-separated 0/1 per arm")
    ap.add_argument("--re-caches", default="0", help="comma-separated cache sizes")
    ap.add_argument("--max-per-pool", type=int, default=1)
    args = ap.parse_args()

    all_items, _channel = pf.load_bank()
    items = r.select_items("trak", mtk, all_items, args.max_per_pool, False)
    item = items[0]
    arms = args.arms.split(",")
    memos = args.memos.split(",")
    caches = [int(x) for x in args.re_caches.split(",")]
    report = {"item": item["item_id"], "k": item["k"], "arms": []}
    for i, arm in enumerate(arms):
        tag = pf.TAGS[arm]
        label = "%s_%s_memo%s_re%s" % (arm, item["item_id"], memos[i], caches[i])
        print("RUN", label, flush=True)
        report["arms"].append(run_one(item, arm, tag, memos[i],
                                      args.profile and i == 0, label, caches[i]))
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, default=str)
    print("PROFILE_DONE", args.out, flush=True)


if __name__ == "__main__":
    main()
