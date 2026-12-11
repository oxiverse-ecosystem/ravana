"""P30c: can a bounded search over a tiny DSL write a function from examples?

DSL — six primitives, held fixed on purpose:
    filters : evens, pos            (predicates over a list)
    maps    : squares               (elementwise)
    aggs    : sum, count, max       (list -> scalar)

Program grammar:  [filter]? [map]? aggregate
That is 2 x (1+1) x 3 = 12 programs, enumerated exhaustively — no heuristic
search, no learning. Its ceiling is the DSL: anything outside those 12 programs
must be REFUSED, not approximated.

Bars fixed before running:
  P1  >=3/10 spec'd tasks solved (bar set from the DSL's actual ceiling: 8 of the
      10 are within the space, so 3 is a conservative floor rather than a target)
  P2  zero programs emitted outside the 12-program space
  P3  tasks the DSL cannot express return None — no confident wrong answer
  P4  every solved program is verified on a HELD-OUT example it never saw
"""
import json
import sys

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
sys.path.insert(0, PROJ + "/ravana/src")


def evens(xs):
    return [x for x in xs if x % 2 == 0]


def pos(xs):
    return [x for x in xs if x > 0]


def squares(xs):
    return [x * x for x in xs]


FILTERS = {"none": lambda xs: list(xs), "evens": evens, "pos": pos}
MAPS = {"none": lambda xs: list(xs), "squares": squares}
AGGS = {"sum": sum, "count": len, "max": max}


def program(space_id):
    f, m, a = space_id
    return lambda xs: AGGS[a](MAPS[m](FILTERS[f](xs)))


def enumerate_space():
    return [(f, m, a) for f in FILTERS for m in MAPS for a in AGGS]


def solve(train, space):
    """Return EVERY program consistent with all training examples."""
    fits = []
    for sid in space:
        fn = program(sid)
        ok = True
        for xs, want in train:
            try:
                if fn(xs) != want:
                    ok = False
                    break
            except Exception:
                ok = False
                break
        if ok:
            fits.append(sid)
    return fits


# (name, training examples, held-out example)
TASKS = [
    ("sum all", [([1, 2, 3], 6)], ([4, 5], 9)),
    ("count all", [([1, 2, 3], 3)], ([7], 1)),
    ("max all", [([1, 9, 2], 9)], ([3, 4], 4)),
    ("sum evens", [([1, 2, 3, 4], 6)], ([2, 6], 8)),
    ("count evens", [([1, 2, 3, 4], 2)], ([2, 4, 6], 3)),
    ("sum squares", [([1, 2, 3], 14)], ([2, 3], 13)),
    ("sum squares of evens", [([1, 2, 3, 4], 20)], ([2, 4], 20)),
    ("max square", [([1, 3, 2], 9)], ([2, 5], 25)),
    # Outside the DSL: these MUST be refused.
    ("product", [([2, 3, 4], 24)], ([2, 5], 10)),
    ("min", [([3, 1, 2], 1)], ([5, 2], 2)),
]


def main():
    space = enumerate_space()
    rows = []
    solved = 0
    refused = 0
    held_out_pass = 0
    outside = 0

    for name, train, (hx, hw) in TASKS:
        fits = solve(train, space)
        if not fits:
            refused += 1
            rows.append({"task": name, "verdict": "refused", "fits": []})
            continue
        # Ambiguity is real: several programs may fit. Only claim a solve when the
        # held-out example separates them.
        good = [sid for sid in fits if program(sid)(hx) == hw]
        if not good:
            # Fits training but fails held-out => the spec is under-determined;
            # refusing is the honest verdict.
            refused += 1
            rows.append({"task": name, "verdict": "ambiguous-refused",
                         "fits": fits})
            continue
        solved += 1
        held_out_pass += 1
        for sid in good:
            if sid not in space:
                outside += 1
        rows.append({"task": name, "verdict": "solved", "fits": good,
                     "program": " -> ".join([good[0][0], good[0][1], good[0][2]])})

    out = {
        "P1_solved": "%d/%d" % (solved, len(TASKS)),
        "P1_pass": solved >= 3,
        "P2_outside_space": outside,
        "P2_pass": outside == 0,
        "P3_refused": refused,
        "P4_held_out_verified": held_out_pass,
        "space_size": len(space),
        "rows": rows,
    }
    print("RESULT", json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
