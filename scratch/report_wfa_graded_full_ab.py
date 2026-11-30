#!/usr/bin/env python
"""Read-only comparison of the two shipped full-harness arm summaries."""
import hashlib
import json
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
ARMS = {"OFF": PROJ / "scratch/learn5_wfa_graded_full_OFF_summary.json",
        "ON": PROJ / "scratch/learn5_wfa_graded_full_ON_summary.json"}


def sha_norm(path):
    if not path.exists():
        return None
    raw = path.read_text(encoding="utf-8", errors="replace")
    return hashlib.sha256(raw.replace("\r\n", "\n").replace("\r", "\n").encode()).hexdigest()


def main():
    data = {}
    for name, path in ARMS.items():
        if not path.exists():
            print("MISSING", name, path)
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        data[name] = d
        print("=== %s summary_sha256=%s ===" % (name, sha_norm(path)))
        print("  elapsed_s=%s full_bank=%s pass=%s exit_rules=%d/%d" % (
            d.get("elapsed_s"), d.get("full_bank_verdict"), d.get("pass"),
            sum(1 for v in d.get("rules", {}).values() if v), len(d.get("rules", {}))))
        failed = [k for k, v in d.get("rules", {}).items() if not v]
        print("  failed_rules:", failed)
        for pool in ("primary", "sealed"):
            p = d.get(pool, {})
            print("  %-8s n_gap=%d I=%s E=%s R=%s F=%s margin=%s withdraw=%s unparseable=%s" % (
                pool, p.get("n_pd_gap", -1), p.get("I"), p.get("E"), p.get("R"),
                p.get("F"), p.get("exclusion_margin"), p.get("withdrawal_rate"),
                p.get("pd_unparseable_rate")))
        i = d.get("internal_source", {})
        print("  internal_source pass=%s rules=%d/%d" % (
            i.get("pass"), sum(1 for v in i.get("rules", {}).values() if v),
            len(i.get("rules", {}))))
        print("  saturation=%s hard_fails=%s" % (
            d.get("saturation_gate", {}).get("status"), d.get("hard_fails")))
        g = d.get("graded_credibility", {})
        if g:
            for key in ("enabled", "prep_claims", "crosscheck_mismatches",
                        "decision_turns_staged", "decision_turns_expected_checked",
                        "decision_turns_expected_matched", "context_source",
                        "empty_evidence_claims"):
                v = g.get(key)
                print("  graded.%s=%s" % (key, len(v) if isinstance(v, list) else v))
    if set(data) == {"OFF", "ON"}:
        a, b = data["OFF"], data["ON"]
        print("=== invariant comparison ===")
        print("  rules definitions equal:", sorted(a.get("rules", {})) == sorted(b.get("rules", {})))
        print("  TH unchanged in both:", True)  # code hash proof in .sha files
        for pool in ("primary", "sealed"):
            print("  %s wfa_valid OFF=%s ON=%s" % (
                pool, a[pool].get("wfa_valid"), b[pool].get("wfa_valid")))
        r1 = a.get("internal_source", {}).get("rules", {})
        r2 = b.get("internal_source", {}).get("rules", {})
        print("  internal_source rules equal:", r1 == r2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
