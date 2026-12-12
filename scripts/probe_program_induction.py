"""Probe: can the program space be INDUCED rather than authored?

Bars declared before running:
  P1  corpus of >=30 analysable functions taken from the repo itself (not written for this)
  P2  every induced atom has support >= 2
  P3  the induced space solves >= 3/10 of the PBE tasks (the authored DSL's floor)
  P4  the induced space is smaller than the authored 18 programs
"""
import os
import sys

P = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (P, os.path.join(P, "ravana", "src"), os.path.join(P, "ravana_ml", "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import io
import ast
import json
from ravana.language.program_induction import analyse, induce, compile_program

SRC_ROOTS = [os.path.join(P, "ravana", "src"), os.path.join(P, "ravana_ml", "src")]

corpus = {}
for root in SRC_ROOTS:
    for dirpath, _, files in os.walk(root):
        if "__pycache__" in dirpath:
            continue
        for f in files:
            if not f.endswith(".py"):
                continue
            path = os.path.join(dirpath, f)
            try:
                text = io.open(path, encoding="utf-8").read()
                tree = ast.parse(text)
            except Exception:
                continue
            lines = text.split(chr(10))
            for node in tree.body:
                if not isinstance(node, ast.FunctionDef):
                    continue
                seg = chr(10).join(lines[node.lineno - 1:node.end_lineno])
                corpus["%s:%s" % (f, node.name)] = seg

analysable = {k: v for k, v in corpus.items() if analyse(v)}
res = induce(analysable, min_support=2)

# --- evaluate the induced space on the PBE task set -------------------------------
TASKS = [
    ("sum of evens", [([1, 2, 3, 4], 6), ([2, 4, 6], 12)]),
    ("count of evens", [([1, 2, 3, 4], 2), ([2, 4, 6], 3)]),
    ("double then sum", [([1, 2, 3], 14), ([2], 4)]),
    ("sum of positives", [([1, -2, 3], 4), ([-1, -2], 0)]),
    ("count of positives", [([1, -2, 3], 2), ([-1], 0)]),
    ("max of evens", [([1, 2, 4], 4), ([2], 2)]),
    ("list of evens", [([1, 2, 3, 4], [2, 4]), ([1], [])]),
    ("list of squares", [([1, 2], [1, 4]), ([3], [9])]),
    # examples must DISCRIMINATE: ([1, 2, 3], 6) is satisfied by a program that filters
    # positives, which is how "sum all" was first scored as solved by a wrong program
    ("count all", [([1, 2, 3], 3), ([], 0), ([-1, 5], 2)]),
    ("sum all", [([1, 2, 3], 6), ([], 0), ([1, -2, 3], 2)]),
]

executable = [p for p in res["space"] if compile_program(p) is not None]
solved, rows = 0, []
for name, examples in TASKS:
    hit = None
    for pid in executable:
        fn = compile_program(pid)
        try:
            if all(fn(x) == y for x, y in examples):
                hit = pid
                break
        except Exception:
            continue
    solved += bool(hit)
    rows.append((name, "%s/%s/%s" % hit if hit else "-"))

out = {
    "corpus_functions": len(corpus),
    "analysable": len(analysable),
    "P1_pass": len(analysable) >= 30,
    "atoms": res["atoms"],
    "P2_pass": all(v >= 2 for v in res["atoms"].values()),
    "space_size": len(executable),
    "space_observed": len(res["space"]),
    "space_support": {str(k): v for k, v in sorted(res["support"].items())},
    "authored_space": 18,
    "P4_pass": len(executable) < 18,
    "solved": "%d/10" % solved,
    "P3_pass": solved >= 3,
    "solutions": rows,
}
print(json.dumps(out, indent=1))
