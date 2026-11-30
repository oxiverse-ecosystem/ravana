#!/usr/bin/env python3
"""Compare the frozen saturated run to the unsaturated-ladder live run.

Read-only. Reuses the PRE-REGISTERED repaired evaluator unchanged (evaluate()),
pointed at the new arm reports, and prints the endpoint delta plus the ladder
write counters. Writes only scratch/.../evaluator_live.json and comparison.json.
"""
from __future__ import annotations
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
import rsi_cc0_evaluator_repaired as ev

FROZEN = os.path.join(HERE, "rsi_cc0_conf_out")
LIVE = os.path.join(HERE, "rsi_cc0_unsat_out")


def main():
    live = ev.evaluate(LIVE)
    with open(os.path.join(LIVE, "evaluator_live.json"), "w",
              encoding="utf-8") as fh:
        json.dump(live, fh, indent=1, ensure_ascii=False, default=str)

    frozen = ev.evaluate(FROZEN)
    arms = {}
    for label, out in (("frozen", FROZEN), ("unsaturated", LIVE)):
        arms[label] = {}
        for t in ("m123", "sham", "off1"):
            d = json.load(open(os.path.join(out, "rsi_%s.json" % t),
                               encoding="utf-8"))
            arms[label][t] = {
                "endpoints": d["endpoints"],
                "counters": {k: d["counters"].get(k) for k in (
                    "picks", "emitted_picks", "veto_hits", "staged_m2",
                    "flag_on", "flag_off", "process_turn", "query_turns",
                    "hook_calls")},
                "g6": d["guard"]["g6_status"],
                "controls_ok": d["guard"]["controls_ok"],
                "status": d["status"],
                "confidence_write": d.get("confidence_write", {}),
                "unsat_ladder": d.get("unsat_ladder", {}),
            }
    result = {
        "frozen_evaluator": {"verdict": frozen["verdict"],
                             "fired": frozen["fired"]},
        "unsaturated_evaluator": {"verdict": live["verdict"],
                                  "fired": live["fired"]},
        "arms": arms,
        "endpoint_delta": {
            p: {k: (arms["unsaturated"]["m123"]["endpoints"][p][k]
                    - arms["frozen"]["m123"]["endpoints"][p][k])
                for k in ("near", "far", "foil", "negative")}
            for p in ("primary", "sealed")},
    }
    with open(os.path.join(LIVE, "comparison.json"), "w",
              encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, ensure_ascii=False, default=str)
    print(json.dumps({
        "frozen_verdict": frozen["verdict"],
        "unsaturated_verdict": live["verdict"],
        "unsaturated_fired": live["fired"],
        "endpoint_delta": result["endpoint_delta"],
        "near_far": live["near_far"],
        "correct_reject": live["correct_reject"],
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
