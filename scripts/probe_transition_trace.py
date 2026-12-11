"""P30b: do execution traces become valid transitions, and does the chain end right?

Bars fixed before running:
  X1  >=8/10 snippets produce a transition chain whose LAST post-state equals the
      true final value of the target variable
  X2  100% of emitted transitions are consistent (pre + adds - deletes == post)
  X3  a goal state is reachable by prefix for the 3 snippets where the final value
      is also an intermediate one (path_to_goal must not overshoot)

Why this matters: `state_model` is the data structure the generation work rests on.
If traces cannot be turned into consistent transitions, writing code has nothing to
search over and the whole plan needs rethinking.
"""
import json
import sys

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

from ravana.language.execution_trace import record  # noqa: E402
from ravana.language.state_model import (  # noqa: E402
    path_to_goal, transitions_from_trace)

SNIPPETS = [
    ("sum_loop", "total = 0\nfor x in [1, 2, 3, 4]:\n    total = total + x\n", "total"),
    ("square_each", "out = []\nfor n in [1, 2, 3]:\n    out.append(n * n)\n", "out"),
    ("count_evens", "count = 0\nfor n in [1, 2, 4, 7, 8]:\n    if n % 2 == 0:\n        count = count + 1\n", "count"),
    ("max_scan", "best = 0\nfor v in [3, 9, 2]:\n    if v > best:\n        best = v\n", "best"),
    ("while_double", "x = 1\nwhile x < 20:\n    x = x * 2\n", "x"),
    ("swap", "a = 1\nb = 2\nt = a\na = b\nb = t\n", "b"),
    ("string_build", "s = ''\nfor ch in 'abc':\n    s = s + ch.upper()\n", "s"),
    ("divide", "n = 10\nd = 2\nq = n / d\n", "q"),
    ("nested", "total = 0\nfor i in range(3):\n    for j in range(2):\n        total = total + 1\n", "total"),
    ("empty_loop", "total = 0\nfor x in []:\n    total = total + 1\n", "total"),
]

GOAL_CASES = [("sum_loop", {"total": "6"}), ("count_evens", {"count": "2"}),
              ("nested", {"total": "3"})]


def main():
    rows = []
    right = 0
    inconsistent_total = 0
    chains = {}
    for name, src, target in SNIPPETS:
        tr = record(src, target)
        line_text = {}
        for i, line in enumerate(src.splitlines(), 1):
            line_text[i] = line.strip()
        chain = transitions_from_trace(tr["steps"], target, line_text)
        chains[name] = chain
        bad = sum(1 for t in chain if not t.is_consistent())
        inconsistent_total += bad
        truth_scope = {}
        try:
            exec(compile(src, "<truth>", "exec"), truth_scope)
            truth = repr(truth_scope.get(target))
        except Exception:
            truth = "ERROR"
        got = chain[-1].post.get(target) if chain else None
        ok = (got == truth)
        right += ok
        rows.append({"name": name, "ok": ok, "truth": truth, "got": got,
                     "steps": len(chain), "inconsistent": bad,
                     "last": chain[-1].describe() if chain else ""})

    reach = 0
    for name, goal in GOAL_CASES:
        chain = chains.get(name) or []
        p = path_to_goal(chain, goal)
        if p and p[-1].post.get(list(goal)[0]) == list(goal.values())[0]:
            reach += 1

    out = {
        "X1_final_state_correct": "%d/%d" % (right, len(SNIPPETS)),
        "X1_pass": right >= 8,
        "X2_inconsistent_transitions": inconsistent_total,
        "X2_pass": inconsistent_total == 0,
        "X3_goals_reachable": "%d/%d" % (reach, len(GOAL_CASES)),
        "X3_pass": reach == len(GOAL_CASES),
        "rows": rows,
    }
    print("RESULT", json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
