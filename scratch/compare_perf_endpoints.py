#!/usr/bin/env python3
"""Compare resumable-run endpoints with the frozen 20/pool ARBITRATION report."""
import json
import os

FROZEN = ("C:/Users/Likhith/Documents/projects/ravana/scratch/"
          "m123_ab_out_f5fix/trak_arb.json")
NEW = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "m123_perf_out", "trak_arb.json")


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


f = json.load(open(FROZEN, encoding="utf-8"))
n = json.load(open(NEW, encoding="utf-8"))
print("FROZEN status=%s scored=%s elapsed_s=%s" %
      (f.get("status"), f.get("scored"), f.get("elapsed_s")))
print("NEW    status=%s scored=%s elapsed_s=%s resume=%s memo=%s" %
      (n.get("status"), n.get("scored"), n.get("elapsed_s"),
       n.get("config", {}).get("resume"), n.get("config", {}).get("glove_memo")))
eq = canon(f["endpoints"]) == canon(n["endpoints"])
print("ENDPOINTS_BYTE_IDENTICAL=%s" % eq)
for pool in ("primary", "sealed"):
    fk, nk = f["endpoints"][pool], n["endpoints"][pool]
    diffs = {k: (fk.get(k), nk.get(k)) for k in set(fk) | set(nk)
             if fk.get(k) != nk.get(k)}
    print(" ", pool, "keys=%d diffs=%s" % (len(fk), diffs))
print("FROZEN_COUNTERS", {k: f["counters"].get(k) for k in (
    "turns", "process_turn", "boot", "reloaded", "emitted_picks", "arbitration_calls")})
print("NEW_COUNTERS   ", {k: n["counters"].get(k) for k in (
    "turns", "process_turn", "boot", "reloaded", "emitted_picks", "arbitration_calls")})
print("STORE_START_MATCH=%s" % (
    f["store"]["start"] == n["store"]["start"]))
print("GUARD_FAILED=%s NEW_GUARD_FAILED=%s" % (
    f.get("falsifiers_local"), n.get("falsifiers_local")))
