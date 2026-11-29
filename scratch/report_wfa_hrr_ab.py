"""Summarise the two capped full-bank WFA arms (GloVe present).

Reads the arm-tagged summary JSONs and logs in this worktree's scratch/ and
prints endpoints, gate verdicts, timing and progress markers. No scoring or
threshold logic is reimplemented here -- only fields emitted by the harness
are read.
"""
import json
import os
import re
import sys
from pathlib import Path

SCRATCH = Path(__file__).resolve().parent
KEYS = (
    "elapsed_s", "pass", "full_bank_verdict", "manifest_sha256",
    "saturation_gate", "network_attempts", "save_attempts",
)
POOL_KEYS = ("n", "wfa_valid", "abstain", "delta", "decoy_reject", "R", "F",
             "I_credible", "E_credible", "exclusion_margin",
             "withdrawal_rate", "own_decision_rate", "pd_unparseable_rate")


def log_facts(path):
    if not path.exists():
        return {"log": str(path), "missing": True}
    raw = path.read_bytes()
    txt = raw.decode("utf-8", errors="replace")
    starts = re.findall(r"RUN_START ([^\n]+)", txt)
    exits = re.findall(r"WFA_FULL_EXIT=(\d+) ([^\n]+)", txt)
    return {
        "log": str(path),
        "bytes": len(raw),
        "run_start": starts[0] if starts else None,
        "exit": exits[0][0] if exits else None,
        "exit_time": exits[0][1] if exits else None,
        "ground_query_lines": txt.count("[ground_query] input="),
        "pd_header": "--- process-dissociation arms" in txt,
        "is_header": "--- internal-source arm" in txt,
        "glove_loaded": "[GloVe] Loaded" in txt,
        "final_verdict_line": next(
            (ln.strip() for ln in reversed(txt.splitlines())
             if ln.strip().startswith(("PASS", "FAIL", "OVERALL", "WFA ("))), None),
    }


def show(arm, summary_path, log_path):
    print("\n" + "=" * 72)
    print("ARM:", arm)
    print("=" * 72)
    for k, v in log_facts(log_path).items():
        print("  log.%s = %s" % (k, v))
    if not summary_path.exists():
        print("  SUMMARY MISSING -> no endpoint for this arm")
        return
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    print("  summary =", summary_path)
    for k in KEYS:
        if k in s:
            print("  %s = %s" % (k, s[k]))
    for pool in ("primary", "sealed"):
        pp = s.get(pool, {})
        print("  %s: %s" % (pool, {k: pp.get(k) for k in POOL_KEYS}))
    failed = [k for k, v in s.get("rules", {}).items() if not v]
    print("  failed_rules (%d/%d) = %s" % (
        len(failed), len(s.get("rules", {})), failed))
    print("  instrument_controls =", s.get("instrument_controls"))
    isum = s.get("internal_source", {})
    print("  internal_source.pass =", isum.get("pass"))
    for pool, pp in isum.get("pools", {}).items():
        print("  internal_source.%s = %s" % (pool, pp))
    print("  internal_source.rules_failed =", [
        k for k, v in isum.get("rules", {}).items() if not v])


if __name__ == "__main__":
    show("ON (RAVANA_HRR_BIND_CACHE=1)",
         SCRATCH / "learn5_wfa_hrr_cache_summary.json",
         SCRATCH / "wfa_full_glove_hrr_cache.log")
    show("OFF (cache unset, matched control)",
         SCRATCH / "learn5_wfa_hrr_off_summary.json",
         SCRATCH / "wfa_full_glove_hrr_off.log")
