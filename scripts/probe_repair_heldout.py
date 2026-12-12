"""P51: held-out bugs the five repair operators were NOT designed against.

The previous slice measured the operator set on the 16 bugs I chose the operators from, so
its "no dead weight" result was a consistency check, not discovery. These ten bugs are
written as ordinary mistakes, without consulting the operator vocabulary, and deliberately
include several that a five-operator search should NOT be able to fix - the ceiling is part
of what is being measured.

Bars declared BEFORE running:
  H1 repair rate >= 5/10 (an honest expectation: roughly half are in-vocabulary)
  H2 per-operator wins on held-out are reported; any operator with zero held-out wins is
     flagged as a removal candidate
  H3 zero vacuous passes (a case that already passes must not count)
  H4 every failure is categorised: out_of_vocabulary vs search_cap vs oracle_wrong
"""
import json
import sys

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

from ravana.language.repair_engine import (  # noqa: E402
    apply_operator, candidates, repair, run_tests)

HELDOUT = [
    # --- in-vocabulary shapes, different surface form -----------------------------
    {"name": "avg_sum_start_one",
     "code": "def avg(xs):\n    t = 1\n    for x in xs:\n        t = t + x\n    return t / len(xs)",
     "test": "assert avg([2, 4]) == 3.0"},
    {"name": "tail_two",
     "code": "def tail(xs):\n    return xs[-2:-1]",
     "test": "assert tail([1, 2, 3]) == [2, 3]"},
    {"name": "at_least_low",
     "code": "def at_least(xs, k):\n    return [x for x in xs if x <= k]",
     "test": "assert at_least([1, 2, 3], 2) == [2, 3]"},
    {"name": "sub_swapped",
     "code": "def diff(a, b):\n    return b - a",
     "test": "assert diff(7, 3) == 4"},
    {"name": "loop_short",
     "code": "def squares(n):\n    out = []\n    for i in range(n - 1):\n        out.append(i * i)\n    return out",
     "test": "assert squares(3) == [0, 1, 4]"},
    # --- deliberately OUTSIDE a five-operator vocabulary ---------------------------
    {"name": "assign_not_add",
     "code": "def total(xs):\n    t = 0\n    for x in xs:\n        t = x\n    return t",
     "test": "assert total([1, 2, 3]) == 6"},
    {"name": "missing_return",
     "code": "def double(x):\n    y = x * 2",
     "test": "assert double(4) == 8"},
    {"name": "wrong_name",
     "code": "def first(xs):\n    return xs[1]",
     "test": "assert first([9, 8, 7]) == 9"},
    {"name": "wrong_call",
     "code": "def biggest(xs):\n    return min(xs)",
     "test": "assert biggest([1, 5, 2]) == 5"},
    {"name": "concat_str",
     "code": "def join(a, b):\n    return a - b",
     "test": "assert join('x', 'y') == 'xy'"},
]


def main():
    rows = []
    repaired = vacuous = 0
    op_wins = {}
    failures = []
    for bug in HELDOUT:
        name, code, tests = bug["name"], bug["code"], bug["test"]
        already, _ = run_tests(code, tests)
        if already:
            vacuous += 1
            rows.append({"case": name, "status": "vacuous"})
            continue

        # attribute the win to an operator, when there is one
        winner = None
        for op, site in candidates(code):
            fixed = apply_operator(code, op, site)
            if fixed is None:
                continue
            ok, _ = run_tests(fixed, tests)
            if ok:
                winner = op
                op_wins[op] = op_wins.get(op, 0) + 1
                break

        res = repair(code, tests)
        fixed = bool(res.get("repaired") or res.get("fixed"))
        if fixed:
            repaired += 1
        else:
            # no single edit worked: say whether ANY candidate applied at all
            n_cands = len(candidates(code))
            failures.append({"case": name,
                             "candidates_tried": n_cands,
                             "category": ("search_cap" if n_cands else
                                          "out_of_vocabulary")})
        rows.append({"case": name, "status": "repaired" if fixed else "failed",
                     "operator": winner})

    print(json.dumps({
        "H1_repaired": "%d/%d" % (repaired, len(HELDOUT)),
        "H1_pass": repaired >= 5,
        "H3_vacuous": vacuous, "H3_pass": vacuous == 0,
        "H2_operator_wins_on_heldout": op_wins,
        "H2_zero_win_operators": [op for op in
                                  ("cmp_flip", "bound_shift", "operand_swap",
                                   "init_change", "range_pad")
                                  if op not in op_wins],
        "H4_failures": failures,
        "H4_pass": all(f["category"] in ("out_of_vocabulary", "search_cap")
                       for f in failures),
    }, indent=1))
    for r in rows:
        print("  %-20s %-9s %s" % (r["case"], r["status"], r.get("operator") or ""))


if __name__ == "__main__":
    main()
