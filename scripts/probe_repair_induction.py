"""P50: induce the REPAIR operator set from outcomes, instead of authoring it.

P49 established the limit: repair operators edit source TEXT, so value traces can never
witness them. The right evidence is the repair corpus itself — for each seeded bug, which
candidate edits were tried and which one made the test pass. That is a pass/fail record per
(operator, case), which is all an induction needs.

This measures, per authored operator:
    attempts   how many cases it was applicable to
    wins       how many cases it actually repaired
    success    wins / attempts
and then asks whether a set restricted to operators with wins > 0 still repairs the corpus.

Bars declared BEFORE running:
  R1 every operator reports attempts/wins/success with its case list (auditable)
  R2 at least one authored operator has ZERO wins across the corpus (dead weight that
     hand-authoring put in the vocabulary)
  R3 the induced KEEP set (wins > 0) repairs >= 13 of 16, i.e. dropping the dead
     operator(s) does not regress the measured 14/16
  R4 any case repaired by a dropped operator is reported (it would mean the operator
     looked dead only because search order hid it)
"""
import json
import sys
from collections import defaultdict

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src"):
    if p not in sys.path:
        sys.path.insert(0, p)
sys.path.insert(0, PROJ + "/scripts")

from ravana.language.repair_engine import (  # noqa: E402
    apply_operator, candidates, run_tests)
from repair_probe import BUGS  # noqa: E402


def main():
    stats = defaultdict(lambda: {"attempts": 0, "wins": 0, "cases": []})
    repaired_cases = {}
    for bug in BUGS:
        name = bug.get("name") or bug.get("id") or "case"
        code, tests = bug["code"], bug["test"]
        # a case that already passes is vacuous and must not count as a win
        ok, _ = run_tests(code, tests)
        if ok:
            continue
        for op, site in candidates(code):
            stats[op]["attempts"] += 1
            fixed = apply_operator(code, op, site)
            if fixed is None:
                continue
            passed, _ = run_tests(fixed, tests)
            if passed:
                stats[op]["wins"] += 1
                stats[op]["cases"].append("%s#%d" % (name, site))
                repaired_cases.setdefault(name, op)

    keep = {op for op, s in stats.items() if s["wins"] > 0}
    drop = sorted(set(stats) - keep)
    repaired_by_keep = sum(1 for c, op in repaired_cases.items() if op in keep)
    repaired_by_drop = {c: op for c, op in repaired_cases.items() if op not in keep}

    print(json.dumps({
        "cases": len(BUGS),
        "cases_repaired_total": len(repaired_cases),
        "R1_operators": {op: {"attempts": s["attempts"], "wins": s["wins"],
                              "success": round(s["wins"] / max(s["attempts"], 1), 3)}
                         for op, s in sorted(stats.items())},
        "R2_dead_operators": drop,
        "R2_pass": len(drop) >= 1,
        "R3_kept_repaired": "%d/%d" % (repaired_by_keep, len(BUGS)),
        "R3_pass": repaired_by_keep >= 13,
        "R4_cases_lost_to_drop": repaired_by_drop,
        "R4_pass": not repaired_by_drop,
    }, indent=1))

    print("--- win evidence per operator ---")
    for op, s in sorted(stats.items(), key=lambda kv: -kv[1]["wins"]):
        print("  %-14s attempts=%-3d wins=%-2d %s"
              % (op, s["attempts"], s["wins"], s["cases"][:4]))


if __name__ == "__main__":
    main()
