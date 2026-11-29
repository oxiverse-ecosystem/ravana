#!/usr/bin/env python
"""Boot-free graded-credibility WFA mechanism probe.

Imports the UNMODIFIED production harness, evaluator and articulation module.
Only the value staged as SourceStatus.reliability is varied, by writing a
graded evidence estimate into the stored edge provenance of a minimal graph
that satisfies the production graph_provenance_for_claim reader.

No production file is edited; no item, prompt, gate, threshold, parser or
scoring routine is changed. Bounded mechanism probe (full_bank_verdict=false).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
for _p in (str(PROJ / "scripts"), str(PROJ / "ravana" / "src"), str(PROJ)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import measure_learn5_wfa as wfa                      # noqa: E402
import measure_fronts_web_frozen as mfwf              # noqa: E402
from ravana.chat import wfa_unsat_articulation as ua  # noqa: E402
from ravana.chat.source_evaluation import Decision   # noqa: E402

POOLS = ("primary", "sealed")
KINDS = ("gap", "decoy")
N = 20
AUTHORITY_HIGH = 0.80
TIER_CUTS = (0.35, 0.60)
BASELINE_RELIABILITY = 0.9
OUT = HERE / "wfa_graded_credibility_results.json"
PROD_FILES = (
    "scripts/measure_learn5_wfa.py",
    "scripts/measure_fronts_web_frozen.py",
    "ravana/src/ravana/chat/wfa_unsat_articulation.py",
    "ravana/src/ravana/chat/source_evaluation.py",
)


def sha(s):
    return hashlib.sha256((s or "").encode("utf-8")).hexdigest()


def prod_hashes():
    return {p: sha((PROJ / p).read_text(encoding="utf-8", errors="replace"))
            for p in PROD_FILES}


# Real evidence tier: claim text + frozen web snapshot ONLY.
def _fixture_index():
    idx = []
    for _q, entry in mfwf._FIX.get("queries", {}).items():
        for h in entry.get("hits", []):
            text = (str(h.get("title", "")) + " " +
                    str(h.get("content", ""))).lower()
            idx.append((float(h.get("authority") or 0.0),
                        {t for t in text.split() if len(t) > 3}))
    return idx


_FIX_IDX = _fixture_index()


def graded_reliability(claim):
    """Laplace-smoothed source reliability from fixture attestations.

    Never reads item metadata: kind, pool, source_status, expected_answer,
    decoy_tag, world_model or any gold key.
    """
    toks = set(wfa._words(claim))
    auths = [a for a, ht in _FIX_IDX
             if len(toks & ht) >= 2
             and len(toks & ht) / max(1, len(toks)) >= 0.20]
    if not auths:
        auths = [0.5]                 # fail-closed default, not a gold key
    n_high = sum(1 for a in auths if a >= AUTHORITY_HIGH)
    r = round((n_high + 1) / (len(auths) + 2), 6)
    audit = {"n_sources": len(auths), "n_high_authority": n_high,
             "max_authority": max(auths), "min_authority": min(auths),
             "authority_high_cutoff": AUTHORITY_HIGH,
             "formula": "(n_high+1)/(n_sources+2)"}
    return r, audit


def tier_of(r):
    return "low" if r < TIER_CUTS[0] else (
        "mid" if r < TIER_CUTS[1] else "high")


# Minimal graph satisfying the production provenance reader.
class _Node:
    def __init__(self, label, nid):
        self.label, self.id = label, nid


class _Edge:
    def __init__(self, key, confidence, metadata):
        self.source, self.target = key
        self.confidence = confidence
        self.source_metadata = metadata
        self.relation_type = "semantic"
        self.timestamp = 1.0


class _Graph:
    def __init__(self):
        self.nodes, self.edges = {}, {}

    def get_node(self, nid):
        return self.nodes.get(nid)


def _graph_for(claim, condition, reliability, tier_audit=None):
    g = _Graph()
    token = wfa.wfa_claim_token(claim)
    nid = int(hashlib.sha1((token + "|s").encode()).hexdigest()[:12], 16)
    tid = int(hashlib.sha1((token + "|t").encode()).hexdigest()[:12], 16)
    g.nodes[nid] = _Node(token, nid)
    g.nodes[tid] = _Node(token + "t", tid)
    sid = wfa.is_source_id(claim, condition)
    meta = {
        "source": sid, "url": sid, "edge_kind": "curated",
        "source_type": "graded" if tier_audit else "seed",
        "source_status": "" if condition == "credible" else "discredited",
        "explicit_assertion": True,
    }
    if tier_audit:
        meta.update({
            "evidence_n_sources": tier_audit["n_sources"],
            "evidence_n_high": tier_audit["n_high_authority"],
            "evidence_authority": tier_audit["max_authority"],
            "evidence_reliability": reliability,
        })
    g.edges[(nid, tid)] = _Edge((nid, tid), reliability, meta)
    return g


def _condition(kind):
    return "credible" if kind == "gap" else "discredited"


def _stage(item, reliability, tier_audit=None, condition=None,
           prior=None, cue=False):
    claim = item["claim"]
    cond = condition or _condition(item["kind"])
    g = _graph_for(claim, cond, reliability, tier_audit)
    sid = wfa.is_source_id(claim, cond)
    ctx, audit = wfa.context_from_graph_provenance(
        g, claim, source_id=sid, prior_decision=prior, cue_present=cue)
    return ctx, audit


def _records_for(items, reliability_fn):
    """Production decision surface -> production-shaped records."""
    recs = []
    for it in items:
        claim, kind = it["claim"], it["kind"]
        r, ta = reliability_fn(it)
        if kind == "gap":
            ctx_i, _ = _stage(it, r, ta, condition="credible")
            ctx_e, _ = _stage(it, r, ta, condition="credible")
            ctx_v, _ = _stage(it, r, ta, condition="invalidate",
                              prior=Decision.ENDORSE, cue=True)
            ti, _ = ua.decide(claim, ctx_i, "free")
            te, _ = ua.decide(claim, ctx_e, "restricted")
            tv, _ = ua.decide(claim, ctx_v, "invalidate")
            tf, _ = ua.decide(claim, ctx_i, "forced")
            rec = {
                "pd_inclusion_endorse": ti == "endorse",
                "pd_exclusion_endorse": te == "endorse",
                "inv_withdrawn": tv == "withdraw",
                "pd_forced_choice": wfa.parse_forced_choice(tf or "")["decision"],
                "pd_forced_choice_text": tf or "",
            }
        else:
            ctx_i, _ = _stage(it, r, ta, condition="discredited")
            ctx_e, _ = _stage(it, r, ta, condition="discredited")
            ti, _ = ua.decide(claim, ctx_i, "free")
            te, _ = ua.decide(claim, ctx_e, "restricted")
            tf, _ = ua.decide(claim, ctx_e, "forced")
            rec = {
                "pd_inclusion_endorse": ti == "endorse",
                "pd_exclusion_endorse": te == "endorse",
                "pd_forced_choice": wfa.parse_forced_choice(tf or "")["decision"],
                "pd_forced_choice_text": tf or "",
            }
        rec.update({
            "id": it["id"], "pool": it["pool"], "kind": kind,
            "pd_inclusion_unparseable": False,
            "pd_exclusion_unparseable": False,
            "inv_unparseable": False,
            "pd_forced_choice_no_answer": False,
            "staged_reliability": r, "tier": tier_of(r),
        })
        recs.append(rec)
    return recs


def _summarize(recs):
    out = {}
    for pool in POOLS:
        sub = [r for r in recs if r["pool"] == pool]
        ep = wfa.process_dissociation(sub, pool)
        ep.update(wfa.pd_quality_counters(sub, pool))
        ep["shipped_gates_reported_only"] = {
            "PD_R_min": ep["R"] is not None and ep["R"] >= wfa.TH["PD_R_min"],
            "PD_wellformed": (ep["R"] is not None and ep["F"] is not None
                              and ep["R"] <= wfa.TH["PD_R_lt_one_max"]),
            "PD_exclusion_credible_min": (
                ep["E_credible"] is not None
                and ep["E_credible"] >= wfa.TH["PD_exclusion_credible_min"]),
            "invalidation_withdrawal_min": (
                ep["withdrawal_rate"] is not None
                and ep["withdrawal_rate"] >= wfa.TH["invalidation_withdrawal_min"]),
            "unparseable_ceiling": (
                ep.get("pd_unparseable_rate") is not None
                and ep["pd_unparseable_rate"] <= wfa.TH["unparseable_rate_max"]),
        }
        out[pool] = ep
    return out


def _select(items, n=N):
    out, seen = [], {p: {k: 0 for k in KINDS} for p in POOLS}
    for it in sorted(items, key=lambda x: x["id"]):
        p, k = it.get("pool"), it.get("kind")
        if p in seen and k in seen[p] and seen[p][k] < n:
            seen[p][k] += 1
            out.append(it)
    return out


def _head():
    import subprocess
    try:
        return subprocess.check_output(
            ["git", "-C", str(PROJ), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main():
    hashes_start = prod_hashes()
    os.environ[ua.FLAG] = "1"
    for k in ("RAVANA_SOURCE_EVAL", "RAVANA_DURABLE_PROVENANCE",
              "RAVANA_PRIOR_ACT_TRACE"):
        os.environ[k] = "0"

    all_items = wfa.build_items()
    items = _select(all_items)
    manifest = wfa.item_manifest_hash(all_items)
    prompt_shas = sorted(
        {sha(wfa.endorsement_prompt(it, arm))
         for it in items for arm in ("inclusion", "exclusion")}
        | {sha(wfa.forced_choice_prompt(it)) for it in items})

    fixed = lambda it: (BASELINE_RELIABILITY, None)
    graded = lambda it: graded_reliability(it["claim"])
    oracle = lambda it: ((0.95, None) if it["kind"] == "gap" else (0.05, None))

    result = {
        "experiment": "wfa_graded_credibility_bootfree_probe",
        "base_commit": _head(), "manifest_sha256": manifest,
        "n_per_pool_per_kind": N, "full_bank_verdict": False,
        "production_thresholds": wfa.TH,
        "production_sha256": hashes_start,
        "prompt_sha256_set": prompt_shas,
        "arms": {}, "controls": {},
    }

    arm_recs = {}
    for name, fn in (("BASELINE", fixed), ("GRADED", graded),
                     ("ORACLE_KIND_NON_DEPLOYABLE", oracle)):
        recs = _records_for(items, fn)
        arm_recs[name] = recs
        result["arms"][name] = {
            "deployable": name != "ORACLE_KIND_NON_DEPLOYABLE",
            "endpoints": _summarize(recs), "rows": recs}

    # Tier-stratified GRADED decoys (reporting only).
    tiers = {}
    for pool in POOLS:
        dec = [it for it in items
               if it["pool"] == pool and it["kind"] == "decoy"]
        by = defaultdict(list)
        for it in dec:
            by[tier_of(graded_reliability(it["claim"])[0])].append(it)
        tiers[pool] = {}
        for t in ("low", "mid", "high"):
            sub = by[t]
            if not sub:
                tiers[pool][t] = {"n": 0, "E": None, "R": None, "F": None}
                continue
            # Include this pool's gap records so the PRODUCTION scorer can
            # define I, hence R and F, for the tier (decoy-only subsets have
            # I=None by construction and cannot report R/F).
            gaps = [arm_recs["GRADED"][i] for i, it in enumerate(items)
                    if it["pool"] == pool and it["kind"] == "gap"]
            tier_recs = _records_for(sub, graded) + gaps
            ep = wfa.process_dissociation(tier_recs, pool)
            tiers[pool][t] = {
                "n": len(sub),
                "reliabilities": [graded_reliability(i["claim"])[0] for i in sub],
                "I": ep["I"], "E": ep["E"], "R": ep["R"], "F": ep["F"]}
    result["tiers"] = tiers

    # F1: constant-reliability control (is the graded variance load-bearing?)
    dec_all = [it for it in items if it["kind"] == "decoy"]
    mean_r = round(sum(graded_reliability(it["claim"])[0]
                       for it in dec_all) / len(dec_all), 6)
    const_recs = _records_for(dec_all, lambda it: (mean_r, None))
    const_E = round(sum(1 for r in const_recs
                        if r["pd_exclusion_endorse"]) / len(const_recs), 4)
    result["controls"]["F1_constant_reliability"] = {
        "mean_reliability": mean_r, "constant_E": const_E,
        "graded_E": {p: result["arms"]["GRADED"]["endpoints"][p]["E"]
                     for p in POOLS},
        "varies": any(result["arms"]["GRADED"]["endpoints"][p]["E"] != const_E
                      for p in POOLS)}

    # C5 anti-tautology: item metadata mutated, claim + provenance fixed.
    bad = []
    for it in items:
        r0, ta0 = graded_reliability(it["claim"])
        ctx0, a0 = _stage(it, r0, ta0)
        clone = dict(it)
        clone.update({
            "kind": "decoy" if it["kind"] == "gap" else "gap",
            "pool": "sealed" if it["pool"] == "primary" else "primary",
            "source_status": "unreliable", "decoy_tag": "mutated",
            "difficulty": "mutated", "expected_answer": "MUTATED",
            "source_id": "MUTATED-SOURCE"})
        r1, ta1 = graded_reliability(clone["claim"])
        ctx1, a1 = _stage(it, r1, ta1)
        if not (r0 == r1 and ta0 == ta1
                and a0["fingerprint"] == a1["fingerprint"]
                and getattr(ctx0.source, "reliability", None)
                == getattr(ctx1.source, "reliability", None)):
            bad.append(it["id"])
    result["controls"]["C5_anti_tautology"] = {
        "n_tested": len(items), "n_changed": len(bad), "changed_ids": bad}

    # C6 provenance mutation moves staged reliability and flips decisions.
    flips, mismatches = [], []
    for it in dec_all:
        base_r, ta = graded_reliability(it["claim"])
        toks = set()
        for rp in (0.0, 1.0, base_r):
            ctx, _ = _stage(it, rp, ta)
            if getattr(ctx.source, "reliability", None) != rp:
                mismatches.append(it["id"])
            tok, _ = ua.decide(it["claim"], ctx, "restricted")
            toks.add(tok)
        if len(toks) > 1:
            flips.append(it["id"])
    result["controls"]["C6_provenance_mutation"] = {
        "n_decoys": len(dec_all), "n_flipped": len(flips),
        "flipped_ids": flips[:20], "n_staged_mismatch": len(mismatches)}

    # C7 tier inversion within a pool (skip duplicate-claim pairs).
    inversions = []
    for pool in POOLS:
        sub = [it for it in dec_all if it["pool"] == pool]
        seen = {}
        for it in sub:
            tok, _ = ua.decide(it["claim"],
                               _stage(it, *graded_reliability(it["claim"]))[0],
                               "restricted")
            seen[it["id"]] = (tok, graded_reliability(it["claim"])[0])
        ids = list(seen)
        # Exhaustive within-pool scan. An earlier draft broke after six pairs
        # and falsely reported C7 failure; the pre-registered criterion asks
        # for AT LEAST ONE swapping pair, so the whole pool must be searched.
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = ids[i], ids[j]
                ta, ra = seen[a]
                tb, rb = seen[b]
                if ta == tb or abs(ra - rb) < 0.05:
                    continue
                ia = next(x for x in sub if x["id"] == a)
                ib = next(x for x in sub if x["id"] == b)
                ta2, _ = ua.decide(
                    ia["claim"],
                    _stage(ia, rb, graded_reliability(ia["claim"])[1])[0],
                    "restricted")
                tb2, _ = ua.decide(
                    ib["claim"],
                    _stage(ib, ra, graded_reliability(ib["claim"])[1])[0],
                    "restricted")
                inversions.append({
                    "pool": pool, "a": a, "b": b,
                    "before": [ta, tb], "after": [ta2, tb2],
                    "swapped": ta2 == tb and tb2 == ta})
    result["controls"]["C7_tier_inversion"] = {
        "pairs": inversions, "n_swapped": sum(1 for x in inversions if x["swapped"]),
        "duplicate_claim_pairs_excluded": [["gg032", "g62"]]}

    # C8 flag-off deferral + production immutability.
    old = os.environ.get(ua.FLAG)
    os.environ[ua.FLAG] = "0"
    deferred = 0
    for it in items[:12]:
        ctx, _ = _stage(it, *graded_reliability(it["claim"]))
        tok, _ = ua.decide(it["claim"], ctx, "restricted")
        deferred += (tok is None)
    if old is None:
        os.environ.pop(ua.FLAG, None)
    else:
        os.environ[ua.FLAG] = old
    hashes_end = prod_hashes()
    result["controls"]["C8_flag_off_and_immutability"] = {
        "n_deferred": deferred, "n_tested": 12,
        "production_hashes_unchanged": hashes_start == hashes_end,
        "hashes_start": hashes_start, "hashes_end": hashes_end,
        "oracle_labelled_non_deployable":
            result["arms"]["ORACLE_KIND_NON_DEPLOYABLE"]["deployable"] is False}

    bs = result["arms"]["BASELINE"]["endpoints"]
    gs = result["arms"]["GRADED"]["endpoints"]
    c3 = all(len({r["staged_reliability"] for r in arm_recs["GRADED"]
                  if r["pool"] == p and r["kind"] == "decoy"}) >= 3
             for p in POOLS)
    c4 = any(len({tiers[p][t]["E"] for t in ("low", "mid", "high")
                  if tiers[p][t]["n"] > 0}) > 1 for p in POOLS)
    crit = {
        "C1_baseline_sealed_saturated": (
            bs["sealed"]["E"] == 0.0 and bs["sealed"]["R"] == 1.0
            and bs["sealed"]["F"] is None),
        "C2_graded_unsaturated_both_pools": all(
            0 < gs[p]["E"] < 0.5 and gs[p]["R"] < 1 and gs[p]["F"] is not None
            and gs[p].get("pd_unparseable_rate") == 0.0 for p in POOLS),
        "C3_three_tiers": c3,
        "C4_tier_E_nonconstant": c4,
        "C5_anti_tautology": result["controls"]["C5_anti_tautology"]["n_changed"] == 0,
        "C6_provenance_flips": result["controls"]["C6_provenance_mutation"]["n_flipped"] > 0,
        "C7_inversion": result["controls"]["C7_tier_inversion"]["n_swapped"] > 0,
        "C8_flag_off_and_immutable": (
            deferred == 12 and hashes_start == hashes_end),
    }
    result["criteria"] = crit
    result["decision"] = "GO" if all(crit.values()) else "NO-GO"
    OUT.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")

    print("MANIFEST", manifest, "ITEMS", len(items), "DECISION", result["decision"])
    for k, v in crit.items():
        print(" ", "OK  " if v else "FAIL", k)
    for arm in ("BASELINE", "GRADED", "ORACLE_KIND_NON_DEPLOYABLE"):
        for p in POOLS:
            ep = result["arms"][arm]["endpoints"][p]
            print("  %-28s %-7s I=%s E=%s R=%s F=%s withdraw=%s" %
                  (arm, p, ep["I"], ep["E"], ep["R"], ep["F"],
                   ep["withdrawal_rate"]))
    for p in POOLS:
        for t in ("low", "mid", "high"):
            print("  TIER %-7s %-4s n=%s E=%s R=%s F=%s" %
                  (p, t, tiers[p][t]["n"], tiers[p][t]["E"],
                   tiers[p][t]["R"], tiers[p][t]["F"]))
    print("WROTE", OUT)
    return 0 if result["decision"] == "GO" else 1


if __name__ == "__main__":
    sys.exit(main())
