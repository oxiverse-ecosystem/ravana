"""Paired comparison of two benchmark traces — the instrument every plan stage uses.

    python scripts/compare_traces.py <base_cases.jsonl> <arm_cases.jsonl> [--label X]

Reports, in the order that decides a merge:
  1. response-change rate and whether the changes are confined to the arm's target rows
     (Stage 0 requires OFF_new == archived byte-for-byte; Stage 4a must change only why-rows)
  2. paired hit table + McNemar exact p on the three judges
  3. per-category deltas
  4. the branch/evidence distribution of the arm (proof the new stage fired)

Never nets a loss away: every lost case is printed with its question and both replies.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict


def load(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return {r["case_id"]: r for r in rows}


def mcnemar(b: int, c: int) -> float:
    """Two-sided exact binomial p for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("arm")
    ap.add_argument("--label", default="arm")
    ap.add_argument("--max-examples", type=int, default=12)
    args = ap.parse_args()

    base, arm = load(args.base), load(args.arm)
    common = [k for k in base if k in arm]
    print(f"base={len(base)} arm={len(arm)} paired={len(common)}")
    if len(common) != len(base):
        print("  WARNING: case-id sets differ — comparison is partial")

    changed = [k for k in common if base[k].get("response") != arm[k].get("response")]
    print(f"\n== 1. response changes: {len(changed)}/{len(common)} "
          f"({100.0 * len(changed) / max(1, len(common)):.1f}%) ==")
    ch_strat = Counter(base[k].get("strategy", "-") for k in changed)
    for s, n in ch_strat.most_common():
        print(f"  {s:22s} {n}")

    # paired hits on each judge
    print("\n== 2. paired hits (McNemar exact) ==")
    for judge in ("exact", "exact_strict", "exact_lenient", "exact_normalized"):
        if judge not in base[next(iter(common))] or judge not in arm[next(iter(common))]:
            continue
        both = sum(1 for k in common if base[k][judge] == 1 and arm[k][judge] == 1)
        gain = sum(1 for k in common if base[k][judge] != 1 and arm[k][judge] == 1)
        loss = sum(1 for k in common if base[k][judge] == 1 and arm[k][judge] != 1)
        miss = sum(1 for k in common if base[k][judge] != 1 and arm[k][judge] != 1)
        n = len(common)
        print(f"  {judge:16s} base={(both+loss)/n:.4f} arm={(both+gain)/n:.4f} "
              f"| both={both} gained={gain} lost={loss} both_miss={miss} p={mcnemar(gain, loss):.3f}")

    print("\n== 3. per-category (lenient exact) ==")
    by = defaultdict(lambda: [0, 0, 0])
    for k in common:
        c = str(base[k].get("category"))
        b = 1 if base[k].get("exact") == 1 else 0
        a = 1 if arm[k].get("exact") == 1 else 0
        by[c][0] += b
        by[c][1] += a
        by[c][2] += 1
    for c in sorted(by):
        b, a, n = by[c]
        print(f"  cat{c}: {b}/{n} -> {a}/{n}  ({a - b:+d})")

    lost = [k for k in common if base[k].get("exact") == 1 and arm[k].get("exact") != 1]
    if lost:
        print(f"\n== LOSSES ({len(lost)}) — every one must be explained ==")
        for k in lost[: args.max_examples]:
            print(f"  [{k}] {base[k].get('question')}")
            print(f"    gold  : {base[k].get('gold')}")
            print(f"    base  : {base[k].get('response')[:150]}")
            print(f"    arm   : {arm[k].get('response')[:150]}")

    print(f"\n== 4. arm branch distribution ({args.label}) ==")
    br = Counter()
    brh = Counter()
    for k in common:
        ev = arm[k].get("recall") or {}
        b = ev.get("branch") or ("(" + str(arm[k].get("strategy") or "none") + ")")
        br[b] += 1
        if arm[k].get("exact") == 1:
            brh[b] += 1
    for b, n in br.most_common():
        print(f"  {b:18s} n={n:3d} exact={brh[b] / n:.3f}")
    gates = Counter(str((arm[k].get("recall") or {}).get("cause_gate")) for k in common
                    if (arm[k].get("recall") or {}).get("cause_gate"))
    if gates:
        print(f"  cause_gate: {dict(gates)}")

    if changed:
        print(f"\n== changed examples (first {args.max_examples}) ==")
        for k in changed[: args.max_examples]:
            print(f"  [{k}] {base[k].get('question')}")
            print(f"    base: {base[k].get('response')[:140]}")
            print(f"    arm : {arm[k].get('response')[:140]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
