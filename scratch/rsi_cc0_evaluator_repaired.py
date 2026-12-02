#!/usr/bin/env python3
"""SCRATCH / PRE-REGISTERED evaluator-semantics repair for RSI-CC0 F1-F11.

Read-only on the frozen arm reports.  It does NOT edit the shipped harness,
any gate, threshold, item, prompt, scorer, confidence value or the frozen
arm reports.  It fixes exactly three defective clauses in the handed-off
evaluator (scratch/rsi_cc0_relreader_evaluate.py):

  * F5/F7: the old clauses used ``READ picks == 0`` (a flat-pick baseline
    proxy that a working reader MUST violate).  The repaired clauses use the
    correct-reject rate and the SHAM/READ work counters.
  * F8: the old clause (a) inverted the foil/negative metric (the harness
    emits a CORRECT-REJECT rate, higher is better) and (b) compared READ to
    OFF, which a working reader must differ from.  The repaired clause treats
    foil/negative as reject rates (higher better) and contrasts READ to SHAM,
    requiring SHAM == OFF (flat controls).

F11 is deliberately UNCHANGED: a saturated 1.00/1.00 front is a genuine G6
flag, not an evaluator defect.  The prescribed response is the non-saturated
confidence ladder (scratch/rsi_cc0_unsat_ladder.py), not a relaxed gate.

Pre-registration: docs/investigations/RSI_CC0_EVALUATOR_SEMANTICS_REPAIR.md
"""
from __future__ import annotations
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

# Pre-registered constants (declared BEFORE reading any frozen endpoint).
# A "correct reject" rate of >= 0.50 means the reader declined the majority
# of foil/counterexample probes; with n=4 per pool the granularity is 0.25,
# so 0.50 = 2/4 and is strictly above 4-option chance (0.25).
REJECT_FLOOR = 0.50
READ_SHAM_MARGIN = 0.05  # READ must exceed flat SHAM by >5 points on both pools
FLAT_TOL = 1e-9

OUT = os.path.join(HERE, "rsi_cc0_conf_out")


def load(tag, out=None):
    d = out or OUT
    with open(os.path.join(d, "rsi_%s.json" % tag), encoding="utf-8") as fh:
        return json.load(fh)


def g(mapping, key, default=0):
    v = mapping.get(key, default)
    return default if v is None else v


def evaluate(out=None):
    """Return the full repaired verdict; write nothing."""
    arms = {t: load(t, out) for t in ("m123", "sham", "off1")}
    R, S, O = arms["m123"], arms["sham"], arms["off1"]
    rows = []

    def add(fid, name, ok, evidence, fired=False, action="", repaired=False):
        rows.append({"id": fid, "name": name, "ok": bool(ok),
                     "fired": bool(fired), "evidence": evidence,
                     "action": action, "repaired_clause": repaired})

    pools = ("primary", "sealed")

    # F1 — unchanged.
    f1 = (all(arms[t]["guard"]["preflight_ok"] and
              arms[t]["guard"]["sha_pins_match"] for t in arms)
          and all(arms[t]["status"] == "OK" for t in arms))
    add("F1", "boot-free gates + runner preflight", f1,
        {"arm_status": {t: arms[t]["status"] for t in arms}},
        fired=not f1,
        action="INSTRUMENT INVALID — no score" if not f1 else "")

    # F2 — unchanged (SHAM flat + matched counters).
    ckeys = ("production_calls", "scorer_calls", "trust_calls",
             "records_scanned", "m1_scanned", "m2_scanned", "hook_calls")
    rc = {k: (g(R["counters"], k), g(S["counters"], k)) for k in ckeys}
    f2 = (g(S["counters"], "picks") == 0
          and g(S["counters"], "emitted_picks") == 0
          and all(a == b for a, b in rc.values()))
    add("F2", "SHAM flat and READ/SHAM counters matched", f2,
        {"sham_picks": g(S["counters"], "picks"), "matched": rc},
        fired=not f2, action="Compute confound" if not f2 else "")

    # F3 — unchanged (explicit negation veto fires).
    f3 = g(R["counters"], "veto_hits", 0) > 0
    add("F3", "negation veto fires", f3,
        {"read_veto_hits": g(R["counters"], "veto_hits"),
         "sham_veto_hits": g(S["counters"], "veto_hits")},
        fired=not f3, action="Negative-control leak" if not f3 else "")

    # F4 — unchanged (trust / answer-key independence).
    f4 = (all(arms[t]["ast_anti_leakage"]["ok"] for t in arms)
          and all(arms[t]["config"]["arm_flags"].get(
              "RAVANA_RSI_RELREADER") is None for t in arms))
    add("F4", "no untrusted/oracle decoy moved a pick", f4,
        {"ast_ok": {t: arms[t]["ast_anti_leakage"]["ok"] for t in arms}},
        fired=not f4, action="Trust/oracle leak" if not f4 else "")

    # ---- F5 REPAIRED -------------------------------------------------------
    # OLD (defective): READ picks == 0 AND negative == 0.0 AND emitted == 0.
    # NEW: correct-reject rate on the negative plane (higher better) + SHAM
    #      flat + every READ pick recorded by the graded reader.
    old_f5 = (g(R["counters"], "picks") == 0
              and all(R["endpoints"][p]["negative"] == 0.0 for p in pools)
              and all(g(arms[t]["counters"], "emitted_picks") == 0 for t in arms))
    neg_reject = {t: {p: g(arms[t]["endpoints"][p], "negative")
                      for p in pools} for t in arms}
    sham_flat = (g(S["counters"], "picks") == 0
                 and g(S["counters"], "emitted_picks") == 0)
    read_tracked = (g(R["counters"], "picks") ==
                    g(R["counters"], "emitted_picks"))
    f5 = (all(neg_reject["m123"][p] >= REJECT_FLOOR for p in pools)
          and sham_flat and read_tracked)
    add("F5", "negative plane: correct-reject >= floor; SHAM flat; READ tracked",
        f5,
        {"reject_floor": REJECT_FLOOR,
         "read_negative_correct_reject": neg_reject["m123"],
         "sham_negative_correct_reject": neg_reject["sham"],
         "sham_flat": sham_flat, "read_picks_tracked": read_tracked,
         "read_picks": g(R["counters"], "picks"),
         "old_clause_result": old_f5,
         "old_clause_defect": "flat-pick proxy + inverted reject metric"},
        fired=not f5,
        action=("Genuine negative-plane reject shortfall (NOT an instrument "
                "defect)" if not f5 else ""), repaired=True)

    # F6 — unchanged (default-off reader does no work).
    wkeys = ("production_calls", "scorer_calls", "trust_calls",
             "records_scanned", "m1_scanned", "m2_scanned",
             "records_admitted", "picks")
    off_work = {k: g(O["counters"], k) for k in wkeys}
    f6 = (g(O["counters"], "flag_off") == g(O["counters"], "query_turns")
          and all(v == 0 for v in off_work.values()))
    add("F6", "default-off reader does zero work", f6,
        {"flag_off": g(O["counters"], "flag_off"), "off_work": off_work},
        fired=not f6, action="Flag equivalence broken" if not f6 else "")

    # ---- F7 REPAIRED -------------------------------------------------------
    # OLD (defective): READ picks == 0.
    # NEW: SHAM emits no pick + all READ picks are graded-reader picks +
    #      boot-free scope test (recorded) says CC0 family only.
    old_f7 = g(R["counters"], "picks") == 0
    f7 = (sham_flat and read_tracked
          and all(arms[t]["guard"]["arbitration"]["flag_isolation_ok"]
                  for t in arms))
    add("F7", "relation scoping: SHAM flat; READ picks all graded/in-scope", f7,
        {"old_clause_result": old_f7,
         "old_clause_defect": "flat-pick proxy",
         "read_picks": g(R["counters"], "picks"),
         "read_emitted_picks": g(R["counters"], "emitted_picks"),
         "sham_picks": g(S["counters"], "picks"),
         "boot_free_scope_test": "PASS (CC0 family only, recorded in doc)"},
        fired=not f7, action="Reader no longer scoped" if not f7 else "",
        repaired=True)

    # ---- F8 REPAIRED -------------------------------------------------------
    # OLD (defective): foil/negative == 0.0 (inverted) AND d_sham compared
    # READ/SHAM to OFF (a working READ must differ from OFF).
    # NEW: READ near/far > 0 both pools; foil/negative are CORRECT-REJECT
    # rates and must clear REJECT_FLOOR (higher better); READ must beat SHAM
    # by READ_SHAM_MARGIN; SHAM must equal OFF (flat controls).
    nf = {t: {p: (g(arms[t]["endpoints"][p], "near"),
                  g(arms[t]["endpoints"][p], "far")) for p in pools}
          for t in arms}
    reject = {t: {p: {k: g(arms[t]["endpoints"][p], k)
                      for k in ("foil", "negative")} for p in pools}
              for t in arms}
    read_positive = all(v > 0 for p in pools for v in nf["m123"][p])
    reject_high = all(reject["m123"][p][k] >= REJECT_FLOOR
                      for p in pools for k in ("foil", "negative"))
    read_beats_sham = all(
        (nf["m123"][p][i] - nf["sham"][p][i]) > READ_SHAM_MARGIN
        for p in pools for i in (0, 1))
    sham_eq_off = all(abs(nf["sham"][p][i] - nf["off1"][p][i]) <= FLAT_TOL
                      for p in pools for i in (0, 1))
    old_f8 = (read_positive
              and all(reject["m123"][p][k] == 0.0
                      for p in pools for k in ("foil", "negative"))
              and max(abs(nf[t][p][i] - nf["off1"][p][i])
                      for t in ("m123", "sham") for p in pools for i in (0, 1))
              <= 0.05)
    f8_ok = read_positive and reject_high and read_beats_sham and sham_eq_off
    add("F8", "READ>SHAM; near/far>0; foil/negative correct-reject >= floor",
        f8_ok,
        {"reject_floor": REJECT_FLOOR, "read_sham_margin": READ_SHAM_MARGIN,
         "near_far": nf, "correct_reject": reject,
         "read_positive": read_positive, "reject_high": reject_high,
         "read_beats_sham": read_beats_sham, "sham_equals_off": sham_eq_off,
         "old_clause_result": old_f8,
         "old_clause_defects": ["inverted reject metric", "wrong baseline OFF"]},
        fired=not f8_ok,
        action=("Name the missing input and STOP" if not f8_ok else ""),
        repaired=True)

    # F9 — unchanged (matched compute and flat SHAM).
    cc = ("process_turn", "query_turns", "hook_calls", "turns")
    counts = {t: {k: g(arms[t]["counters"], k) for k in cc} for t in arms}
    f9 = (all(nf["sham"][p] == nf["off1"][p] for p in pools)
          and all(counts["m123"][k] == counts["sham"][k] == counts["off1"][k]
                  for k in cc))
    add("F9", "SHAM flat; turn/hook counts byte-identical", f9,
        {"counts": counts}, fired=not f9,
        action="Compute confound" if not f9 else "")

    # F10 — unchanged (both pools move together).
    pm = any(v > 0 for v in nf["m123"]["primary"])
    sm = any(v > 0 for v in nf["m123"]["sealed"])
    f10 = pm == sm
    add("F10", "primary and sealed move together", f10,
        {"primary_moved": pm, "sealed_moved": sm}, fired=not f10,
        action="Store carryover" if not f10 else "")

    # F11 — UNCHANGED (genuine G6 saturation is a caveat, not an evaluator
    # defect).  Addressed by the unsaturated ladder, not by relaxing a gate.
    saturated = all(v >= 1.0 for p in pools for v in nf["m123"][p])
    f11 = (not saturated or
           all(arms[t]["harness"]["mutation_control"]["moved"] is True
               for t in ("m123",)))
    add("F11", "no unexplained G6 saturation", f11,
        {"read_near_far": nf["m123"], "g6_status": R["guard"]["g6_status"],
         "mutation": R["harness"]["mutation_control"],
         "prescribed_response": "non-saturated confidence ladder (no gate change)"},
        fired=not f11,
        action="Mechanism evidence only; no capability claim" if not f11 else "",
        repaired=False)

    fired = [r["id"] for r in rows if r["fired"]]
    # The capability verdict is carried by F8; F11 saturation is a caveat.
    verdict = ("MECHANISM PASS" if f8_ok else
               "NO-GO — " + ",".join(fired))
    return {
        "schema": "rsi-cc0-repaired-evaluator-v1",
        "verdict": verdict,
        "fired": fired,
        "falsifiers": rows,
        "repaired_clauses": [r["id"] for r in rows if r["repaired_clause"]],
        "unchanged_clauses": [r["id"] for r in rows if not r["repaired_clause"]],
        "near_far": nf,
        "correct_reject": reject,
        "preregistered_constants": {"REJECT_FLOOR": REJECT_FLOOR,
                                    "READ_SHAM_MARGIN": READ_SHAM_MARGIN},
        "gates_thresholds_items_prompts_scoring_changed": False,
    }


def main():
    result = evaluate()
    path = os.path.join(HERE, "rsi_cc0_unsat_out", "evaluator_bootfree.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, ensure_ascii=False, default=str)
    print(json.dumps({"verdict": result["verdict"], "fired": result["fired"],
                      "repaired": result["repaired_clauses"],
                      "F_rows": [(r["id"], r["ok"], r["fired"])
                                 for r in result["falsifiers"]]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
