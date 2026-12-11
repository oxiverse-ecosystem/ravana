"""Does the chat path explain a pasted snippet correctly — and only when allowed?

Bars fixed before running:
  C1  with RAVANA_CODE_SANDBOX=1, the final value of the target variable is named
      correctly for >= 3/4 snippets
  C2  with the flag OFF, the sandbox path never fires (0/4) — pasted code must not
      execute merely because it was pasted
  C3  a non-code "explain" question is unchanged (no trace strategy, answer still
      substantive)

Measurement isolation: fresh user_suffix, and eng.save() is never called.
"""
import contextlib
import io
import json
import os
import sys
import uuid

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src", PROJ + "/ravana-v2/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

CASES = [
    ("what does this code do?\n```python\ntotal = 0\nfor x in [1, 2, 3, 4]:\n    total = total + x\n```", "10"),
    ("explain what this does\n```python\nn = 5\nacc = 1\nfor i in range(1, n + 1):\n    acc = acc * i\n```", "120"),
    ("what does this print?\n```python\nxs = [3, 1, 2]\nbest = 0\nfor v in xs:\n    if v > best:\n        best = v\n```", "3"),
    ("run this and tell me the output\n```python\ns = ''\nfor ch in 'abc':\n    s = s + ch.upper()\n```", "ABC"),
]

from ravana.chat.engine import CognitiveChatEngine  # noqa: E402


def ask(eng, q):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        a = (eng.process_turn(q) or "").strip()
    return a, getattr(eng, "_last_strategy", "")


def run_arm(flag: str):
    os.environ["RAVANA_CODE_SANDBOX"] = flag
    with contextlib.redirect_stdout(io.StringIO()):
        eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                                 user_suffix="sandbox_" + uuid.uuid4().hex[:8])
    rows = []
    for q, expect in CASES:
        a, strat = ask(eng, q)
        rows.append([expect in a, strat == "code_sandbox_trace", expect, a[:80]])
    a, strat = ask(eng, "explain what a for loop does")
    noncode_ok = strat != "code_sandbox_trace" and len(a) > 20
    return rows, noncode_ok, a


on_rows, on_noncode, on_answer = run_arm("1")
off_rows, off_noncode, _ = run_arm("0")

out = {
    "C1_final_value_on": "%d/%d" % (sum(r[0] for r in on_rows), len(CASES)),
    "C2_fired_when_off": "%d/%d" % (sum(r[1] for r in off_rows), len(CASES)),
    "C3_noncode_unchanged": on_noncode,
}
print("RESULT", json.dumps(out, indent=1))
print(" non-code answer:", on_answer[:80])
for hit, fired, expect, said in on_rows:
    print("  %s fired=%s expect=%s | %s" % ("HIT " if hit else "miss", fired, expect, said))
