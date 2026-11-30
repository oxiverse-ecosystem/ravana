#!/usr/bin/env python3
"""Evaluate the rank-diversity run: FROZEN repaired F1-F11 + pre-registered B1-B4.

Reads ONLY the JSON arm reports; writes evaluator_ranked.json. No engine boot.
F1-F11 are the byte-identical clauses from scratch/rsi_cc0_evaluator_repaired.py
(F5/F7/F8 repaired, F11 unchanged). B1-B4 are instrument blockers for the two
scratch fixes and are defined in RSI_CC0_RANK_DIVERSITY_UNSAT_RUN.md section 5.
"""
from __future__ import annotations
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "rsi_cc0_rankdiv_out")
import rsi_cc0_evaluator_repaired as ev  # noqa: E402 (FROZEN, unmodified)


def g(m, k, d=0):
    v = (m or {}).get(k, d)
    return d if v is None else v


def blockers(arms):
    rows = []

    def add(bid, name, ok, evidence, fired=False):
        rows.append({"id": bid, "name": name, "ok": bool(ok), "fired": bool(fired),
                     "evidence": evidence})

    c = {t: arms[t].get("counters", {}) for t in arms}
    rd = {t: arms[t].get("rankdiv", {}) for t in arms}
    cw = {t: arms[t].get("confidence_write", {}) for t in arms}
    q = {t: g(c[t], "query_turns") for t in arms}
    writes = {t: g(rd[t].get("counters", {}), "scoped_writes") for t in arms}
    remapped = {t: g(cw[t], "values_remapped") for t in arms}
    b1 = all(writes[t] == q[t] and remapped[t] > 0 for t in arms)
    add("B1", "subject-scoped write fired every query turn", b1,
        {"scoped_writes": writes, "query_turns": q, "values_remapped": remapped},
        fired=not b1)

    emitted = {t: g(rd[t].get("counters", {}), "neg_reject_emitted") for t in arms}
    detected = {t: g(rd[t].get("counters", {}), "neg_veto_detected") for t in arms}
    b2 = (emitted["m123"] > 0 and emitted["sham"] > 0 and emitted["off1"] == 0
          and detected["m123"] > 0)
    add("B2", "negation articulation in READ/SHAM only", b2,
        {"emitted": emitted, "detected": detected}, fired=not b2)

    b3 = (g(c["m123"], "picks") == g(c["m123"], "emitted_picks"))
    add("B3", "articulation did not inflate pick counter", b3,
        {"picks": g(c["m123"], "picks"),
         "emitted_picks": g(c["m123"], "emitted_picks")}, fired=not b3)

    b4 = (g(c["sham"], "picks") == 0 and g(c["sham"], "emitted_picks") == 0
          and all(g(c["m123"], k) == g(c["sham"], k) == g(c["off1"], k)
                  for k in ("process_turn", "query_turns", "hook_calls", "turns")))
    add("B4", "SHAM flat; turn/hook counts matched", b4,
        {"sham_picks": g(c["sham"], "picks"),
         "sham_emitted": g(c["sham"], "emitted_picks")}, fired=not b4)
    return rows


def main():
    arms = {t: json.load(open(os.path.join(OUT, "rsi_%s.json" % t),
                              encoding="utf-8"))
            for t in ("m123", "sham", "off1")}
    repaired = ev.evaluate(out=OUT)  # FROZEN F1-F11, no edits
    b = blockers(arms)
    fired = list(repaired["fired"]) + [r["id"] for r in b if r["fired"]]
    verdict = repaired["verdict"] if repaired["verdict"] == "MECHANISM PASS" else repaired["verdict"]
    if any(r["fired"] for r in b):
        verdict = "NO-GO — INSTRUMENT INVALID: " + ",".join(
            r["id"] for r in b if r["fired"])
    result = {
        "schema": "rsi-cc0-rankdiv-eval-v1",
        "verdict": verdict,
        "repaired_f1_f11": repaired,
        "scratch_blockers": b,
        "fired": fired,
        "endpoints": {t: {p: {k: g(arms[t]["endpoints"][p], k) for k in
                              ("near", "far", "foil", "negative",
                               "negative_reject")}
                          for p in ("primary", "sealed")} for t in arms},
        "cover": json.load(open(os.path.join(
            HERE, "rsi_cc0_rankdiv_cover_checklist.json"), encoding="utf-8")),
    }
    p = os.path.join(OUT, "evaluator_ranked.json")
    json.dump(result, open(p, "w", encoding="utf-8"), indent=1, default=str)
    print(json.dumps({
        "verdict": verdict, "fired": fired,
        "repaired": repaired["verdict"],
        "F_rows": [(r["id"], r["ok"], r["fired"]) for r in repaired["falsifiers"]],
        "B_rows": [(r["id"], r["ok"], r["fired"]) for r in b],
        "endpoints": result["endpoints"],
    }, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
