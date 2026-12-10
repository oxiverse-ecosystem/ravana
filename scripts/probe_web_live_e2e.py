"""P3-d LIVE web end-to-end, counted by an external logging proxy.

Measurement design: RAVANA points at http://localhost:4100/search?q={} (the
counting proxy, which forwards to the real gateway on :4001 and appends one log
line per request). Search counts are read off the PROXY LOG, not off
instrumentation patched into RAVANA — two attempts at in-process counting hung
the engine, and a counter that silently fails to install makes the bars vacuous
(which is exactly what happened on the first run of this probe).

Bars, fixed before running:
  (a) first ask: >=1 new proxy hit AND a real definitional answer
      (no "couldn't verify" refusal);
  (b) same question again on the same engine: 0 new hits, non-empty answer;
  (c) after save + fresh engine (same user_suffix): 0 new hits, non-empty answer;
  (d) no snippet artefacts in any answer.
"""
import contextlib
import io
import os
import sys

os.environ.pop("RAVANA_OFFLINE", None)
os.environ["RAVANA_INTENTFORGE_URL"] = "http://localhost:4100/search?q={}"

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
HITS = PROJ + "/scratch/proxy_hits.log"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src",
          PROJ + "/ravana-v2/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

from ravana.chat.engine import CognitiveChatEngine  # noqa: E402

Q = "what is obsidian"
# Fresh subject and fresh suffix: "basalt" was already learned under the earlier
# suffix, so the engine answered from storage and bar (a) could never fire —
# a measurement-design flaw caught by watching the proxy log stay flat.
SUFFIX = "p3live8"


def hits():
    try:
        with open(HITS, encoding="utf-8") as fh:
            return sum(1 for _ in fh)
    except FileNotFoundError:
        return 0


def ask(eng):
    with contextlib.redirect_stdout(io.StringIO()):
        return (eng.process_turn(Q) or "").strip()


res = {}
with contextlib.redirect_stdout(io.StringIO()):
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix=SUFFIX)

h0 = hits()
a1 = ask(eng)
h1 = hits()
res.update(a_hits=h1 - h0, a_answer=a1[:200],
           a_no_refusal=not any(s in a1.lower() for s in
                                ("couldn't verify", "can't verify")),
           a_has_content=len(a1) > 40)

a2 = ask(eng)
h2 = hits()
res.update(b_hits=h2 - h1, b_answer=a2[:200],
           b_no_new_search=(h2 - h1) == 0, b_nonempty=len(a2) > 40)

try:
    with contextlib.redirect_stdout(io.StringIO()):
        eng.save()
    res["saved"] = True
except Exception as e:
    res["saved"] = "error: %s" % e

with contextlib.redirect_stdout(io.StringIO()):
    eng2 = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                               user_suffix=SUFFIX)
a3 = ask(eng2)
h3 = hits()
res.update(c_hits=h3 - h2, c_answer=a3[:200],
           c_no_new_search=(h3 - h2) == 0, c_nonempty=len(a3) > 40)

res["d_no_artifacts"] = all(
    bad not in (a1 + a2 + a3) for bad in ("Read more", "[1]", "http://", "https://"))
res["PASS"] = bool(res["a_hits"] >= 1 and res["a_no_refusal"] and res["a_has_content"]
                   and res["b_no_new_search"] and res["b_nonempty"]
                   and res["c_no_new_search"] and res["c_nonempty"]
                   and res["d_no_artifacts"])

import json
print("RESULT", json.dumps(res, indent=1))
