#!/usr/bin/env python3
"""Read a benchmark trace and report WHAT answered each case and WHY.

Stage-0 instrument (docs/PLAN_LOCOMO_GAP.md §5). A trace records the strategy
label; this turns the recorded evidence into the two numbers every stage needs:

  1. the branch that produced each answer, and its hit rate — proof that a new
     stage FIRES, not merely that it was wired;
  2. the accept-margin distribution for `participant_recall`, which is the rule
     Stage 1 replaces (today one shared stem can win with no separation).

Usage:
  python scripts/measure_branch_calls.py reports/traces/<run>/cases.jsonl
  python scripts/measure_branch_calls.py <run> --json out.json
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics


def load(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", help="cases.jsonl from reports/traces/<run>/")
    ap.add_argument("--json", default="", help="write the summary here")
    args = ap.parse_args()

    rows = load(args.trace)
    if not rows:
        print("no rows")
        return 1
    has_ev = sum(1 for r in rows if r.get("recall"))
    print(f"rows={len(rows)}  with recorded evidence={has_ev} "
          f"({100.0 * has_ev / len(rows):.1f}%)")
    if not has_ev:
        print("  NO EVIDENCE RECORDED — this trace predates Stage 0; re-run to attribute misses.")

    # what answered: strategy, and the deeper branch when present
    strat = collections.Counter(r.get("strategy") or "-" for r in rows)
    print("\n== strategy ==")
    for k, v in strat.most_common():
        hits = sum(1 for r in rows if (r.get("strategy") or "-") == k and r.get("exact") == 1.0)
        print(f"  {k:22s} n={v:3d}  exact={hits / v:.3f}")

    br = collections.Counter()
    br_hit = collections.Counter()
    for r in rows:
        ev = r.get("recall") or {}
        b = ev.get("branch") or ("(" + (r.get("strategy") or "none") + ")")
        br[b] += 1
        if r.get("exact") == 1.0:
            br_hit[b] += 1
    print("\n== branch (from recall.branch; strategy name in parens when absent) ==")
    for k, v in br.most_common():
        print(f"  {k:18s} n={v:3d}  exact={br_hit[k] / v:.3f}")

    margins = [r["recall"]["margin"] for r in rows
               if (r.get("recall") or {}).get("margin") is not None]
    if margins:
        margins.sort()
        print(f"\n== accept margin (participant_recall) ==\n  n={len(margins)} "
              f"median={statistics.median(margins):.3f} "
              f"p10={margins[int(0.10 * (len(margins) - 1))]:.3f} "
              f"max={margins[-1]:.3f}")
        zero = sum(1 for m in margins if m <= 0.0)
        print(f"  zero/negative margin (a tie admitted a record): {zero} "
              f"({100.0 * zero / len(margins):.1f}%)")

    # set path: what blocked extra members (Stage 2 measures this)
    blocked = collections.Counter()
    for r in rows:
        ev = r.get("recall") or {}
        if str(ev.get("branch") or "").startswith("set_"):
            blocked[str(ev.get("blocked_by") or "-")] += 1
    if blocked:
        print("\n== set path, blocking condition ==")
        for k, v in blocked.most_common():
            print(f"  {k:18s} {v}")

    if args.json:
        out = {
            "rows": len(rows),
            "with_evidence": has_ev,
            "strategy": dict(strat),
            "branch": dict(br),
            "branch_hits": dict(br_hit),
            "margin_n": len(margins),
            "margin_median": statistics.median(margins) if margins else None,
            "set_blocked": dict(blocked),
        }
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
