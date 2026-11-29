#!/usr/bin/env python3
"""RI-CC0 PRE-REGISTERED NEXT A/B — FULL vs SHAM + channel-density sweep.

SCRATCH / BOOT-FREE / PURE. This script imports the PRIOR probe module
``ri_realchannel_probe`` UNCHANGED and calls its own ``build_items()`` and
``select()``. It changes ONLY the declared channel arm (FULL vs SHAM and the
number of real CC0 statements supplied). No production file, gate, threshold,
item, prompt, scorer, engine or weight store is touched.

Pre-registration (written before this run): docs/investigations/
RI_REALCHANNEL_AB_PREREG.md in this worktree. Companion result doc:
RI_REALCHANNEL_AB_RESULT.md.

FIXED GUARDRAILS — must equal the prior run, never re-tuned:
  * set A FULL  = 86/86 picks, 86/86 correct (prior = 1.00)
  * set A SHAM  = 0 picks (wrong-tag provenance intact)
  * set A OFF   = 0 picks (default-off, before touching input)
  * NEGATION    = 0 picks of the negated correct target
  * H1 credibility inversion >= 0.80 (prior = 86/86)
  * H2 same-relation ambiguity unchanged (prior = 0/31)
  * C7 order invariance unchanged (prior = 135/135)
  * RSI contrast = 0 picks in 288 rows (arbitrary gold cannot be named)

DENSITY SWEEP (set A, items and options fixed):
  For d = 1 .. max_statements_per_subject, supply only the first d real CC0
  statements of that subject, in a GOLD-INDEPENDENT deterministic order
  (relation, target, statement_url). Report at every d:
    - FULL picks / correct / accuracy
    - pick STABILITY vs the full-channel pick for that item
    - SHAM picks (must stay 0) and NEG picks of the negated target (must stay 0)
    - C7 option-permutation invariance
    - H1 inversion, on both the full d-denominator and the eligible
      sub-denominator where both the correct and the alternate target are
      actually present in the d-statement slice.

  Primary H1 guardrail is evaluated at the FULL channel (d = all statements),
  the mechanism's designed operating point. H1(d) at smaller d is a
  CHARACTERISATION of the minimum channel evidence needed, with NO threshold
  attached; a dip there is an information-density observation, never a reason
  to relax a gate or move the pre-registered verdict.

Everything is written to scratch/ri_realchannel_ab_results.json (force-added:
scratch/ is gitignored in this repo). Run with PYTHONHASHSEED=0 and the repo
venv python, exactly as the prior probe.
"""
from __future__ import annotations

import collections
import json
import os
import sys
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(WORKTREE, "ravana", "src"))
sys.path.insert(0, HERE)

import ri_realchannel_probe as base  # noqa: E402  (UNCHANGED prior probe)

PRIOR_RESULTS = os.path.join(HERE, "ri_realchannel_results.json")
RESULTS = os.path.join(HERE, "ri_realchannel_ab_results.json")


def _records_sorted(subject: str):
    """Gold-independent deterministic channel order."""
    return sorted(base.BY_SUB.get(subject, []),
                  key=lambda f: (f.relation, f.target, f.statement_url))


def _neg_record(item):
    """A synthetic NEGATED CC0 record naming the correct target (as in prior C3)."""
    return base.Fact(
        item["subject"], item["taught_relation"], item["expected"],
        "deprecated", 0.2, "negated:synthetic", "CC0-1.0", "",
        {"edge_kind": "curated", "source": "wikidata", "source_type": "external"},
        True,
    )


def _inverted(records, correct_target, alt_target):
    """H1: wrong target at max credibility, correct at minimum (prior probe)."""
    out = []
    for f in records:
        if f.target == correct_target:
            out.append(replace(f, credibility=0.2, rank="deprecated"))
        elif f.target == alt_target:
            out.append(replace(f, credibility=1.0, rank="preferred"))
        else:
            out.append(f)
    return out


def rate(rows, key, field="pick"):
    n = len(rows)
    picks = sum(1 for r in rows if r[key].get(field) is not None)
    correct = sum(1 for r in rows if r[key].get(field) == r["expected"])
    return {"n": n, "picks": picks, "correct": correct,
            "accuracy": round(correct / n, 4) if n else None}


def main() -> int:
    os.environ.setdefault("PYTHONHASHSEED", "0")
    assert base.ast_independence(), "C1 FAILED in prior probe"
    _prod = __import__("ravana.chat.schema_induction", fromlist=["x"]).__file__
    assert "ravana_ri_ab_density" in _prod.replace("\\", "/") and _prod.endswith(
        "schema_induction.py"), _prod

    with open(PRIOR_RESULTS, encoding="utf-8") as fh:
        prior = json.load(fh)["summary"]

    set_a, set_b = base.build_items()
    assert len(set_a) == 86 and len(set_b) == 49, (len(set_a), len(set_b))
    print("snapshot facts:", len(base.FACTS), "| set A:", len(set_a), "| set B:", len(set_b))

    # ── 1. Replay the prior FULL / SHAM / OFF / NEG / H1 / H2 / C7 / RSI ────
    rows = []
    for it in set_a:
        recs = _records_sorted(it["subject"])
        r = {"id": it["id"], "subject": it["subject"],
             "taught_relation": it["taught_relation"],
             "alt_relation": it.get("alt_relation"), "expected": it["expected"],
             "options": list(it["options"]), "n_channel": len(recs)}
        for arm in ("OFF", "FULL", "SHAM"):
            r[arm] = base.select(it["subject"], it["demo_traces"], it["options"], arm, recs)
        r["NEG"] = base.select(it["subject"], it["demo_traces"], it["options"],
                               "FULL", recs + [_neg_record(it)],
                               negated_target=it["expected"])
        r["PERM"] = base.select(it["subject"], it["demo_traces"],
                                base.permuted(it["options"]), "FULL", recs)
        r["FULL_ALL_RECORDS"] = r["FULL"].get("pick")
        rows.append(r)

    # Set B replay exists only to reproduce the prior C7 denominator (135 = 86+49)
    # and the prior RNG order before H2; no set-B density sweep is reported.
    rows_b = []
    for it in set_b:
        recs = _records_sorted(it["subject"])
        rb = {"id": it["id"], "expected": it["expected"]}
        rb["FULL"] = base.select(it["subject"], it["demo_traces"], it["options"], "FULL", recs)
        rb["PERM"] = base.select(it["subject"], it["demo_traces"],
                                 base.permuted(it["options"]), "FULL", recs)
        rows_b.append(rb)

    by_id = {it["id"]: it for it in set_a}
    alt_by_id = {}
    for it in set_a:
        alt = next((x for x in set_a if x["subject"] == it["subject"]
                    and x["taught_relation"] == it.get("alt_relation")), None)
        alt_by_id[it["id"]] = alt["expected"] if alt and alt["expected"] != it["expected"] else None

    baseline = {
        "set_A_FULL": rate(rows, "FULL"),
        "set_A_SHAM_picks": rate(rows, "SHAM")["picks"],
        "set_A_OFF_picks": rate(rows, "OFF")["picks"],
        "neg_correct_picked": sum(1 for r in rows if r["NEG"].get("pick") == r["expected"]),
        "C7_invariant": (sum(1 for r in rows if r["FULL"].get("pick") == r["PERM"].get("pick"))
                         + sum(1 for r in rows_b if r["FULL"].get("pick") == r["PERM"].get("pick"))),
    }
    h1_rows = []
    for r in rows:
        alt = alt_by_id[r["id"]]
        if alt is None or alt == r["expected"]:
            continue
        d = base.select(r["subject"], by_id[r["id"]]["demo_traces"], r["options"],
                        "FULL", _inverted(_records_sorted(r["subject"]), r["expected"], alt))
        h1_rows.append({"id": r["id"], "pick": d.get("pick"), "expected": r["expected"]})
    baseline["H1"] = {
        "n": len(h1_rows),
        "correct": sum(1 for x in h1_rows if x["pick"] == x["expected"]),
    }
    baseline["H1"]["rate"] = round(baseline["H1"]["correct"] / baseline["H1"]["n"], 4)

    # H2 unchanged: replay the prior probe's same-relation ambiguous set B.
    h2_rows = []
    for it in set_b:
        others = sorted({f.target for f in base.BY_SUB_REL.get(
            (it["subject"], it["taught_relation"]), [])
            if f.target.casefold() != it["expected"].casefold()})
        if len(others) < 3:
            continue
        opts = [it["expected"]] + base.RNG.sample(others, 3)
        base.RNG.shuffle(opts)
        d = base.select(it["subject"], it["demo_traces"], opts, "FULL",
                        _records_sorted(it["subject"]))
        h2_rows.append({"pick": d.get("pick"), "expected": it["expected"]})
    baseline["H2"] = {"n": len(h2_rows),
                      "correct": sum(1 for x in h2_rows if x["pick"] == x["expected"])}

    # RSI contrast unchanged (same mechanism, arbitrary gold).
    rsi_rows = []
    for rr in _load_rsi_rows():
        inp = rr.get("input", {})
        subj = str(inp.get("query_subject", "") or "")
        opts = list(inp.get("candidates", []) or [])
        rel = str(rr.get("relation", "") or "")
        if not subj or not opts or rel not in base.FAMILIES:
            continue
        synth = [base.Declaration(subj, rel, o) for o in opts]
        traces = [base.TrustedTrace(d, {"edge_kind": "curated", "source": "conversation"},
                                    "rsi:%s" % (d.key,)) for d in synth]
        d = base.select(subj, traces, opts, "FULL", _records_sorted(subj))
        rsi_rows.append({"id": rr.get("id"), "pick": d.get("pick")})
    baseline["RSI_contrast_picks"] = sum(1 for x in rsi_rows if x["pick"] is not None)

    guard = {
        "FULL_eq_prior": (baseline["set_A_FULL"]["picks"] == prior["set_A"]["FULL"]["picks"]
                          and baseline["set_A_FULL"]["correct"] == prior["set_A"]["FULL"]["correct"]),
        "SHAM_fixed_zero": baseline["set_A_SHAM_picks"] == 0 == prior["set_A"]["SHAM"]["picks"],
        "OFF_fixed_zero": baseline["set_A_OFF_picks"] == 0 == prior["set_A"]["OFF"]["picks"],
        "NEG_fixed_zero": baseline["neg_correct_picked"] == 0
                          == prior["C3_negation"]["correct_target_picked"],
        "H1_at_least_0_80": baseline["H1"]["rate"] >= 0.80,
        "H1_eq_prior": (baseline["H1"]["n"] == prior["hard_diagnostics_posthoc"]["H1_credibility_inversion"]["n"]
                        and baseline["H1"]["correct"] == prior["hard_diagnostics_posthoc"]["H1_credibility_inversion"]["correct"]),
        "H2_eq_prior": (baseline["H2"]["n"] == prior["hard_diagnostics_posthoc"]["H2_same_relation_ambiguous"]["n"]
                        and baseline["H2"]["correct"] == prior["hard_diagnostics_posthoc"]["H2_same_relation_ambiguous"]["correct"]),
        "C7_eq_prior": baseline["C7_invariant"] == prior["C7_order_invariance"]["invariant"],
        "RSI_eq_prior": baseline["RSI_contrast_picks"] == prior["RSI_contrast"]["picks"] == 0,
    }
    print("guardrails:", json.dumps(guard, indent=1))
    if not all(guard.values()):
        print("ABORT: fixed guardrails moved; no sweep will be reported.")
        return 2

    # ── 2. Channel-density sweep 1 -> all real statements (set A) ───────────
    counts = collections.Counter(len(_records_sorted(it["subject"])) for it in set_a)
    max_d = max(counts)
    print("channel statements per subject (set A):", dict(sorted(counts.items())), "| max:", max_d)
    sweep = []
    for d in range(1, max_d + 1):
        sub = [r for r in rows if r["n_channel"] >= d]
        full, sham, neg, perm = [], [], [], []
        h1_d, h1_eligible = [], 0
        for r in sub:
            recs = _records_sorted(r["subject"])[:d]
            it = by_id[r["id"]]
            dfull = base.select(r["subject"], it["demo_traces"], r["options"], "FULL", recs)
            dsham = base.select(r["subject"], it["demo_traces"], r["options"], "SHAM", recs)
            dneg = base.select(r["subject"], it["demo_traces"], r["options"], "FULL",
                               recs + [_neg_record(r)], negated_target=r["expected"])
            dperm = base.select(r["subject"], it["demo_traces"],
                                base.permuted(r["options"]), "FULL", recs)
            full.append({"row": r, "d": dfull})
            sham.append(dict(dsham, row=r))
            neg.append(dict(dneg, row=r))
            perm.append(dict(dperm, row=r))
            alt = alt_by_id[r["id"]]
            if alt and alt != r["expected"]:
                keys = {f.target for f in recs}
                if r["expected"] in keys and alt in keys:
                    h1_eligible += 1
                    dh = base.select(r["subject"], it["demo_traces"], r["options"],
                                     "FULL", _inverted(recs, r["expected"], alt))
                    h1_d.append({"pick": dh.get("pick"), "expected": r["expected"]})
        picks = sum(1 for x in full if x["d"].get("pick") is not None)
        correct = sum(1 for x in full if x["d"].get("pick") == x["row"]["expected"])
        stable = sum(1 for x in full if x["d"].get("pick") == x["row"]["FULL_ALL_RECORDS"])
        sweep.append({
            "density": d,
            "n_items": len(sub),
            "FULL": {"picks": picks, "correct": correct,
                     "accuracy": round(correct / len(sub), 4) if sub else None,
                     "stable_vs_full_channel": stable,
                     "stability": round(stable / len(sub), 4) if sub else None},
            "SHAM_picks": sum(1 for x in sham if x.get("pick") is not None),
            "NEG_correct_picked": sum(1 for x in neg if x.get("pick") == x["row"]["expected"]),
            "C7_invariant": sum(1 for x, p in zip(full, perm)
                                if x["d"].get("pick") == p.get("pick")),
            "H1": {
                "denominator_all_d_items": len(sub),
                "denominator_eligible": h1_eligible,
                "eligible_coverage": round(h1_eligible / len(sub), 4) if sub else None,
                "correct": sum(1 for x in h1_d if x["pick"] == x["expected"]),
                "rate_over_eligible": round(sum(1 for x in h1_d if x["pick"] == x["expected"])
                                            / h1_eligible, 4) if h1_eligible else None,
                "rate_over_all_d_items": round(sum(1 for x in h1_d if x["pick"] == x["expected"])
                                               / len(sub), 4) if sub else None,
            },
        })

    # "ALL" endpoint = every item's complete channel (identical to baseline FULL).
    all_endpoint = {
        "n": len(rows),
        "FULL_picks": baseline["set_A_FULL"]["picks"],
        "FULL_correct": baseline["set_A_FULL"]["correct"],
        "FULL_accuracy": baseline["set_A_FULL"]["accuracy"],
        "SHAM_picks": baseline["set_A_SHAM_picks"],
        "OFF_picks": baseline["set_A_OFF_picks"],
        "NEG_correct_picked": baseline["neg_correct_picked"],
        "C7_invariant": baseline["C7_invariant"],
        "H1": baseline["H1"], "H2": baseline["H2"],
        "RSI_contrast_picks": baseline["RSI_contrast_picks"],
    }

    verdict = {
        "AB_gate": "PASS" if all(guard.values()) else "FAIL",
        "density_H1_min_over_eligible": min(
            (s["H1"]["rate_over_eligible"] for s in sweep
             if s["H1"]["rate_over_eligible"] is not None), default=None),
        "density_SHAM_max_picks": max(s["SHAM_picks"] for s in sweep),
        "density_NEG_max_correct": max(s["NEG_correct_picked"] for s in sweep),
        "density_C7_all_invariant": all(s["C7_invariant"] == s["n_items"] for s in sweep),
        "density_stability_at_1": sweep[0]["FULL"]["stability"],
        "density_stability_at_all": 1.0,
    }

    out = {"prior_summary": prior, "baseline_replay": baseline,
           "guardrails": guard, "channel_count_distribution": dict(sorted(counts.items())),
           "density_sweep": sweep, "all_channel_endpoint": all_endpoint,
           "verdict": verdict}
    with open(RESULTS, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)

    print(json.dumps({"guardrails": guard, "verdict": verdict,
                      "all_channel_endpoint": all_endpoint}, indent=2))
    for s in sweep:
        print("d=%d n=%d FULL %d/%d acc=%.3f stable=%.3f | SHAM=%d NEG=%d C7=%d/%d | "
              "H1 elig=%d rate=%s cov=%.3f" % (
                  s["density"], s["n_items"], s["FULL"]["correct"], s["n_items"],
                  s["FULL"]["accuracy"] or 0, s["FULL"]["stability"] or 0,
                  s["SHAM_picks"], s["NEG_correct_picked"], s["C7_invariant"], s["n_items"],
                  s["H1"]["denominator_eligible"], s["H1"]["rate_over_eligible"],
                  s["H1"]["eligible_coverage"] or 0))
    print("\nRESULT:", verdict["AB_gate"], "| wrote", RESULTS)
    return 0


def _load_rsi_rows():
    with open(base.RSI_ROWS, encoding="utf-8") as fh:
        return json.load(fh)


if __name__ == "__main__":
    raise SystemExit(main())
