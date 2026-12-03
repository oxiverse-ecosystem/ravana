"""Read out the 5 h-cap GloVe-present WFA arms without reimplementing scoring.

Only fields emitted by scripts/measure_learn5_wfa.py and the runner's own
progress markers are read. Written before the run; no threshold is touched.
"""
import json
import re
import sys
from pathlib import Path

SCRATCH = Path(__file__).resolve().parent
POOL_KEYS = ("n", "wfa_valid", "abstain", "delta", "decoy_reject", "R", "F",
             "I_credible", "E_credible", "exclusion_margin",
             "withdrawal_rate", "own_decision_rate", "pd_unparseable_rate")


def facts(log_path):
    if not log_path.exists():
        return {"log": str(log_path), "missing": True}
    txt = log_path.read_bytes().decode("utf-8", errors="replace")
    starts = re.findall(r"RUN_START ([^\n]+)", txt)
    exits = re.findall(r"WFA_FULL_EXIT=(\d+) ([^\n]+)", txt)
    return {
        "log": str(log_path),
        "bytes": len(txt.encode("utf-8")),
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


def progress(status_path):
    if not status_path.exists():
        return []
    return [ln.strip() for ln in status_path.read_text(
        encoding="utf-8", errors="replace").splitlines() if ln.strip()]


def show(arm, log_path, summary_path, status_path):
    print("\n" + "=" * 72)
    print("ARM:", arm)
    print("=" * 72)
    for k, v in facts(log_path).items():
        print("  log.%s = %s" % (k, v))
    p = progress(status_path)
    print("  progress.markers =", len(p))
    for ln in p[:3] + (["..."] if len(p) > 6 else []) + p[-3:]:
        print("   ", ln)
    if not summary_path.exists():
        print("  SUMMARY MISSING -> no endpoint for this arm")
        return
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    print("  summary =", summary_path)
    for k in ("elapsed_s", "pass", "full_bank_verdict", "manifest_sha256",
              "saturation_gate", "network_attempts", "save_attempts",
              "arm_call_counts"):
        if k in s:
            print("  %s = %s" % (k, s[k]))
    for pool in ("primary", "sealed"):
        pp = s.get(pool, {})
        print("  %s: %s" % (pool, {k: pp.get(k) for k in POOL_KEYS}))
    failed = [k for k, v in s.get("rules", {}).items() if not v]
    print("  failed_rules (%d/%d) = %s" % (
        len(failed), len(s.get("rules", {})), failed))
    isum = s.get("internal_source", {})
    print("  internal_source.pass =", isum.get("pass"))
    for pool, pp in isum.get("pools", {}).items():
        print("  internal_source.%s = %s" % (pool, pp))
    print("  internal_source.rules_failed =", [
        k for k, v in isum.get("rules", {}).items() if not v])


if __name__ == "__main__":
    on = SCRATCH / "wfa_full_glove_hrr_cache_5h.log"
    on_status = SCRATCH / "wfa_5h_on_progress.log"
    on_sum = SCRATCH / "learn5_wfa_hrr_cache_5h_summary.json"
    show("ON (RAVANA_HRR_BIND_CACHE=1, cap 18000 s)", on, on_sum, on_status)
    off = Path(str(SCRATCH).replace("ravana_hrr_encode", "ravana_hrr_wfa_off"))
    if "ravana_hrr_encode" in str(SCRATCH):
        show("OFF (cache unset, cap 18000 s)",
             off / "wfa_full_glove_hrr_off_5h.log",
             off / "learn5_wfa_hrr_off_5h_summary.json",
             off / "wfa_5h_off_progress.log")
