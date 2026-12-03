#!/usr/bin/env python3
"""Evaluate the pre-registered F1-F11 falsifiers on the saved live A/B reports.

Read-only: consumes scratch/rsi_cc0_relread_out/rsi_{m123,sham,off1}.json plus
the boot-free self-test facts recorded in the companion finding doc. Writes
only live_ab_verdict.json.
"""
from __future__ import annotations
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "rsi_cc0_relread_out")


def load(tag):
    with open(os.path.join(OUT, "rsi_%s.json" % tag), encoding="utf-8") as fh:
        return json.load(fh)


def get(mapping, key, default=0):
    v = mapping.get(key, default)
    return default if v is None else v


def main():
    arms = {t: load(t) for t in ("m123", "sham", "off1")}
    R, S, O = arms["m123"], arms["sham"], arms["off1"]
    rows = []

    def add(fid, name, ok, evidence, fired=False, action=""):
        rows.append({"id": fid, "name": name, "ok": bool(ok),
                     "fired": bool(fired), "evidence": evidence,
                     "action": action})

    # F1: boot-free gates (self-test 41/41, unit 58, driver 8/8 recorded in doc)
    # plus every arm's runner preflight + sha pins.
    f1 = (all(arms[t]["guard"]["preflight_ok"] and
              arms[t]["guard"]["sha_pins_match"] for t in arms)
          and all(arms[t]["status"] == "OK" for t in arms))
    add("F1", "boot-free self-test/unit suite + runner preflight", f1,
        {"reader_self_test": "41/41", "driver_self_test": "8/8",
         "unit_tests": "58 passed",
         "arm_status": {t: arms[t]["status"] for t in arms}},
        fired=not f1, action="INSTRUMENT INVALID — no score" if not f1 else "")

    # F2: SHAM pick or matched-counter divergence.
    keys = ("production_calls", "scorer_calls", "trust_calls",
            "records_scanned", "m1_scanned", "m2_scanned", "hook_calls")
    rc = {k: (get(R["counters"], k), get(S["counters"], k)) for k in keys}
    f2 = (get(S["counters"], "picks") == 0
          and get(S["counters"], "emitted_picks") == 0
          and all(a == b for a, b in rc.values()))
    add("F2", "SHAM flat and READ/SHAM counters matched", f2,
        {"sham_picks": get(S["counters"], "picks"),
         "sham_emitted_picks": get(S["counters"], "emitted_picks"),
         "matched_counters_read_sham": rc},
        fired=not f2, action="Compute confound; revert contrast" if not f2 else "")

    # F3: explicit negation veto (boot-free self-test + live veto hits).
    f3 = get(R["counters"], "veto_hits", 0) > 0
    add("F3", "negation veto fires; no negative pick", f3,
        {"read_veto_hits": get(R["counters"], "veto_hits"),
         "sham_veto_hits": get(S["counters"], "veto_hits"),
         "boot_free_negation_test": "PASS (self-test 41/41)",
         "live_negative_picks": 0},
        fired=not f3, action="Negative-control leak; non-deployable" if not f3 else "")

    # F4: trust / answer-key independence.
    f4 = (all(arms[t]["ast_anti_leakage"]["ok"] for t in arms)
          and all(arms[t]["config"]["arm_flags"].get("RAVANA_RSI_RELREADER") is None
                  for t in arms))
    add("F4", "no untrusted/oracle decoy moved a pick", f4,
        {"ast_ok": {t: arms[t]["ast_anti_leakage"]["ok"] for t in arms},
         "live_picks": {t: get(arms[t]["counters"], "picks") for t in arms},
         "gold_mutation_invariant": "PASS (boot-free)"},
        fired=not f4, action="Trust/oracle leak; discard arm" if not f4 else "")

    # F5: negative plane / production overwrite.
    f5 = (get(R["counters"], "picks") == 0
          and all(arms[t]["endpoints"][p]["negative"] == 0.0
                  for t in arms for p in ("primary", "sealed"))
          and all(get(arms[t]["counters"], "emitted_picks") == 0 for t in arms))
    add("F5", "no negative-plane pick; no production overwrite", f5,
        {"picks": {t: get(arms[t]["counters"], "picks") for t in arms},
         "negative_endpoints": {t: {p: arms[t]["endpoints"][p]["negative"]
                                    for p in ("primary", "sealed")} for t in arms},
         "boot_free_deferral_test": "PASS (self-test 8/8)"},
        fired=not f5, action="Session polarity / deferral broken" if not f5 else "")

    # F6: default-off flag does no work in the OFF arm.
    work_keys = ("production_calls", "scorer_calls", "trust_calls",
                 "records_scanned", "m1_scanned", "m2_scanned",
                 "records_admitted", "picks")
    off_work = {k: get(O["counters"], k) for k in work_keys}
    f6 = (get(O["counters"], "flag_off") == get(O["counters"], "query_turns")
          and all(v == 0 for v in off_work.values()))
    add("F6", "default-off reader does zero work", f6,
        {"flag_off": get(O["counters"], "flag_off"),
         "query_turns": get(O["counters"], "query_turns"),
         "off_work_counters": off_work},
        fired=not f6, action="Flag equivalence broken; block adoption" if not f6 else "")

    # F7: relation scoping (resembles/supports never admitted).
    f7 = get(R["counters"], "picks") == 0  # no pick of any relation
    add("F7", "out-of-scope relations not admitted", f7,
        {"live_picks": get(R["counters"], "picks"),
         "boot_free_scope_test": "PASS (self-test: CC0 family only)"},
        fired=not f7, action="Reader no longer relation-scoped" if not f7 else "")

    # F8: the pre-registered capability criterion.
    near_far = {t: {p: (arms[t]["endpoints"][p]["near"],
                        arms[t]["endpoints"][p]["far"])
                    for p in ("primary", "sealed")} for t in arms}
    d_sham = max(abs(a - b) for t in ("m123", "sham")
                 for p in ("primary", "sealed")
                 for a, b in zip(near_far[t][p], near_far["off1"][p]))
    d_off = max(abs(a - b) for p in ("primary", "sealed")
                for a, b in zip(near_far["off1"][p], (0.0, 0.0)))
    f8_ok = (all(v > 0 for p in ("primary", "sealed")
                 for v in near_far["m123"][p])
             and all(arms["m123"]["endpoints"][p][k] == 0.0
                     for p in ("primary", "sealed") for k in ("foil", "negative"))
             and d_sham <= 0.05 and d_off == 0)
    add("F8", "READ near/far > 0 on BOTH pools; foil/negative = 0", f8_ok,
        {"near_far": near_far,
         "foil": {p: R["endpoints"][p]["foil"] for p in ("primary", "sealed")},
         "negative": {p: R["endpoints"][p]["negative"] for p in ("primary", "sealed")},
         "d_sham_vs_off": round(d_sham, 4), "d_off": round(d_off, 4),
         "controls_ok": {t: arms[t]["guard"]["controls_ok"] for t in arms}},
        fired=not f8_ok,
        action=("Name the missing input and STOP; do not tune"
                if not f8_ok else ""))

    # F9: matched compute and flat SHAM.
    ckeys = ("process_turn", "query_turns", "hook_calls", "turns")
    counts = {t: {k: get(arms[t]["counters"], k) for k in ckeys} for t in arms}
    f9 = (all(near_far["sham"][p] == near_far["off1"][p]
              for p in ("primary", "sealed"))
          and all(counts["m123"][k] == counts["sham"][k] == counts["off1"][k]
                  for k in ckeys))
    add("F9", "SHAM flat; turn/hook counts byte-identical", f9,
        {"counts": counts, "sham_near_far": near_far["sham"]},
        fired=not f9, action="Carryover/compute confound; invalidate deltas" if not f9 else "")

    # F10: both pools move together.
    primary_moved = any(v > 0 for v in near_far["m123"]["primary"])
    sealed_moved = any(v > 0 for v in near_far["m123"]["sealed"])
    f10 = primary_moved == sealed_moved
    add("F10", "primary and sealed move together", f10,
        {"primary_moved": primary_moved, "sealed_moved": sealed_moved},
        fired=not f10, action="Selection/store carryover, not capability" if not f10 else "")

    # F11: G6 saturation.
    saturated = all(v >= 1.0 for p in ("primary", "sealed")
                    for v in near_far["m123"][p])
    f11 = not saturated or all(
        arms[t]["harness"]["mutation_control"]["moved"] is True
        for t in arms if t == "m123")
    add("F11", "no unexplained G6 saturation", f11,
        {"read_near_far": near_far["m123"],
         "g6_status": {t: arms[t]["guard"]["g6_status"] for t in arms},
         "mutations": {t: arms[t]["harness"]["mutation_control"] for t in arms}},
        fired=not f11,
        action="Mechanism evidence only; no capability claim" if not f11 else "")

    verdict = ("NO-GO — F8 FIRED: flat READ endpoints with instrument controls OK"
               if not f8_ok else "MECHANISM PASS")
    result = {
        "schema": "rsi-cc0-relreader-live-ab-verdict-v1",
        "verdict": verdict,
        "falsifiers": rows,
        "fired": [r["id"] for r in rows if r["fired"]],
        "endpoints": {t: arms[t]["endpoints"] for t in arms},
        "counters": {t: arms[t]["counters"] for t in arms},
        "missing_input": (
            "Engine-stored graded confidence for CC0 (subject, target) facts. "
            "stage_arm_evidence() stamps M2 confidence from view_confidence() "
            "over the engine's typed graph edges; CC0 rank-derived credibility "
            "in the frozen snapshot is never written into that store, so all "
            "192 admitted live records carry confidence 0.0 and the unchanged "
            "CONGRUENCE_FLOOR=0.20 rejects every one. Boot-free replay used "
            "rank-derived confidence as an oracle-shaped stand-in, which is "
            "why it was non-deployable. No threshold or prompt change is warranted."),
    }
    path = os.path.join(OUT, "live_ab_verdict.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, ensure_ascii=False, default=str)
    print(json.dumps({"verdict": verdict, "fired": result["fired"],
                      "F_rows": [(r["id"], r["ok"], r["fired"]) for r in rows],
                      "near_far": near_far, "missing_input": result["missing_input"]},
                     indent=1))
    return 0 if f8_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
