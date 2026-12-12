"""P49: can operators be INDUCED from traces rather than authored?

Bars declared before running:
  O1 >=3 operator candidates with support from >=2 independent snippets
  O2 induced set explains >=0.80 of observed change deltas
  O3 every candidate carries an auditable example (snippet, variable, before -> after)
  O4 at least 2 of the 5 hand-written repair operators correspond to an induced shape
     - if a hand-written operator has NO supporting shape in execution data, that is
       evidence it was authored from intuition rather than observation
"""
import json
import sys

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

from ravana.language.execution_trace import record                # noqa: E402
from ravana.language.operator_induction import (                 # noqa: E402
    authored_signatures_found, coverage, induce)
from ravana.language.state_model import transitions_from_trace   # noqa: E402

SNIPPETS = {
    "sum_loop": ("total = 0\nfor x in [1,2,3,4]:\n    total = total + x\n", "total"),
    "square_each": ("out = []\nfor n in [1,2,3]:\n    out.append(n*n)\n", "out"),
    "count_evens": ("c = 0\nfor n in [1,2,4,7,8]:\n    if n % 2 == 0:\n        c = c + 1\n", "c"),
    "max_scan": ("best = 0\nfor v in [3,9,2]:\n    if v > best:\n        best = v\n", "best"),
    "while_double": ("x = 1\nwhile x < 20:\n    x = x * 2\n", "x"),
    "string_build": ("s = ''\nfor ch in 'abc':\n    s = s + ch.upper()\n", "s"),
    "nested": ("total = 0\nfor i in range(3):\n    for j in range(2):\n        total = total + 1\n", "total"),
    "swap": ("a = 1\nb = 2\nt = a\na = b\nb = t\n", "b"),
    "divide": ("n = 10\nd = 2\nq = n / d\n", "q"),
    "empty_loop": ("total = 0\nfor x in []:\n    total = total + 1\n", "total"),
}


def main():
    traces = {}
    for name, (src, target) in SNIPPETS.items():
        tr = record(src, target)
        line_text = {i: ln.strip() for i, ln in enumerate(src.splitlines(), 1)}
        chain = transitions_from_trace(tr["steps"], target, line_text)
        traces[name] = [{"action": t.action, "pre": t.pre, "post": t.post}
                        for t in chain]

    ops = induce(traces)
    cov = coverage(traces, ops)
    found = authored_signatures_found(ops)

    print(json.dumps({
        "O1_candidates": len(ops),
        "O1_pass": len(ops) >= 3,
        "O2_coverage": cov["rate"],
        "O2_pass": cov["rate"] >= 0.80,
        "O3_all_have_examples": all("example" in v for v in ops.values()),
        "O4_authored_found": found,
        "O4_pass": sum(found.values()) >= 2,
        "unexplained": cov["unexplained"],
    }, indent=1))
    print("--- induced operators (support = independent snippets) ---")
    for key, meta in sorted(ops.items(), key=lambda kv: -len(kv[1]["support_snippets"])):
        name, var, before, after = meta["example"]
        print("  %-22s snippets=%-2d count=%-3d e.g. %s: %s=%r -> %r"
              % (key, len(meta["support_snippets"]), meta["count"], name, var,
                 before, after))


if __name__ == "__main__":
    main()
