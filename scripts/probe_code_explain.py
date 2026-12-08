"""P4 probe: code explanation route (preregistered in BRAIN_GAP_PLAN.md).

Bars:
  (a) teach a snippet defining zorblat(x, y) that calls double and
      returns an expression -> "what does zorblat do?" yields a generated
      explanation naming params, callee and return;
  (b) unknown function -> honest refusal, no confabulated explanation;
  (c) ordinary chat not hijacked ("what does a car do?", "what does water
      do when it freezes?") -> code pre-pass returns None.
"""
import contextlib
import io
import os
import sys

os.environ.setdefault("RAVANA_OFFLINE", "1")
PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src",
          PROJ + "/ravana-v2/src"):
    if p not in sys.path:
        sys.path.insert(0, p)
from ravana.chat.engine import CognitiveChatEngine  # noqa: E402

SNIPPET = '''\
def double(n):
    return n * 2


def zorblat(x, y):
    """Blend two values into a scaled total."""
    total = double(x) + y
    return total * 2
'''

res = {}
with contextlib.redirect_stdout(io.StringIO()):
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix="p4probe")

with contextlib.redirect_stdout(io.StringIO()):
    _learn = eng._maybe_code_learn_or_generate(
        "here is my code\n\n" + SNIPPET)

# graph state
lg = getattr(eng, "_code_learner", None)
res["learned_ack"] = bool(_learn and "new code symbols" in _learn)
res["known_fns"] = lg.known_functions() if lg else None
if lg:
    res["returns_edges"] = lg.graph.neighbors("zorblat", "returns")
    res["calls_edges"] = lg.graph.neighbors("zorblat", "calls")

# --- Bar (a): explanation -------------------------------------------------
with contextlib.redirect_stdout(io.StringIO()):
    a = eng._maybe_code_learn_or_generate("what does zorblat do?")
res["a_explain"] = a
res["a_pass"] = bool(a and "zorblat" in a.lower() and "x" in a
                     and "double" in a and "return" in a.lower())

# --- Bar (b): unknown function -------------------------------------------
with contextlib.redirect_stdout(io.StringIO()):
    b = eng._maybe_code_learn_or_generate("what does qwzxv do?")
res["b_unknown_reply"] = b
res["b_pass"] = b is None  # pre-pass declines; caller routes to honest refusal

# --- Bar (c): ordinary chat not hijacked ---------------------------------
with contextlib.redirect_stdout(io.StringIO()):
    c1 = eng._maybe_code_learn_or_generate("what does a car do?")
    c2 = eng._maybe_code_learn_or_generate(
        "what does water do when it freezes?")
res["c_car"] = c1
res["c_water"] = c2
res["c_pass"] = (c1 is None and c2 is None)

print("RESULT " + repr(res))
