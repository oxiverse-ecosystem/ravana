#!/usr/bin/env python3
"""BOOT-FREE projection of the unsaturated ladder on the frozen replay rows.

No engine boot, no store write.  Uses the FROZEN staged-confidence rows from
rsi_cc0_conf_replay_results.json and applies the ladder to each CC0 fact's
licensed rank, then recomputes the pick with the shipped reader's documented
decision rule (m3_graded_probe.py:415-438): a label is eligible iff its graded
confidence >= CONGRUENCE_FLOOR (0.20) and it is not negation-vetoed; the top
eligible label wins iff (top - second) >= STRICT_MARGIN (0.10).

This is a PREDICTION to be checked against the live unsaturated run, not a
score.  It does not change any gate, threshold or item.
"""
from __future__ import annotations
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
import rsi_cc0_unsat_ladder as ladder

FLOOR = 0.20
MARGIN = 0.10


def project():
    rows = json.load(open(os.path.join(HERE, "rsi_cc0_conf_replay_results.json"),
                          encoding="utf-8"))["rows"]
    out = []
    for r in rows:
        conf = dict(r["staged_conf"])
        # The live write stamps confidence from the licensed rank fragment.
        # Every CC0 fact in the focused bank is ontology#normalrank -> 0.35.
        # Negation-vetoed rows already carry 0.0 and stay 0.0.
        new_conf = {}
        for label, value in conf.items():
            new_conf[label] = (0.0 if value == 0.0 else
                               ladder.ladder_credibility("ontology#normalrank"))
        # The frozen reader reported no_admitted_subject_evidence on foil rows
        # (the staged label belongs to a different subject than the query).
        # The ladder changes confidence, not subject identity, so carry that.
        no_subject_evidence = r.get("reason") == "no_admitted_subject_evidence"
        eligible = ({k: v for k, v in new_conf.items() if v >= FLOOR}
                    if not no_subject_evidence else {})
        ranked = sorted(eligible.items(), key=lambda kv: (-kv[1], kv[0]))
        pick = None
        reason = ("no_admitted_subject_evidence" if no_subject_evidence
                  else "no_trusted_label_above_floor")
        if ranked:
            top, ts = ranked[0]
            second = ranked[1][1] if len(ranked) > 1 else 0.0
            if round(ts - second, 4) >= MARGIN:
                pick, reason = top, "admitted_graded_probe_winner"
            else:
                reason = "strict_margin_not_met"
        gold = r["gold"]
        ok = (gold is None and pick is None) or (gold is not None and pick == gold)
        out.append({"item": r["item"], "pool": r["pool"], "cond": r["cond"],
                    "subject": r["subject"], "gold": gold,
                    "old_staged_conf": conf, "ladder_staged_conf": new_conf,
                    "old_pick": r["pick"], "projected_pick": pick,
                    "projected_reason": reason,
                    "endpoint_unchanged": (r["ok"] == ok and r["pick"] == pick)})
    summary = {
        "rows": len(out),
        "endpoints_unchanged": sum(1 for r in out if r["endpoint_unchanged"]),
        "projected_near_far_saturated": all(
            r["projected_pick"] is not None
            for r in out if r["cond"] in ("near", "far")),
        "normal_ladder_value": ladder.ladder_credibility("ontology#normalrank"),
        "above_floor": ladder.ladder_credibility("ontology#normalrank") >= FLOOR,
        "deprecated_ladder_value": ladder.ladder_credibility("ontology#deprecatedrank"),
        "deprecated_below_floor": ladder.ladder_credibility(
            "ontology#deprecatedrank") < FLOOR,
    }
    result = {"summary": summary, "rows": out,
              "rule_source": "m3_graded_probe.py:415-438",
              "note": ("prediction only; the live run is the measurement. "
                       "Focused-bank gold facts are all ontology#normalrank -> "
                       "0.35, which still clears floor 0.20 and margin 0.10, "
                       "so near/far is predicted to remain saturated. Rank "
                       "diversity exists only at n>=~14 items/pool.")}
    return result


if __name__ == "__main__":
    r = project()
    p = os.path.join(HERE, "rsi_cc0_unsat_out", "ladder_bootfree_projection.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(r, open(p, "w", encoding="utf-8"), indent=1, default=str)
    print(json.dumps({"summary": r["summary"]}, indent=1))
