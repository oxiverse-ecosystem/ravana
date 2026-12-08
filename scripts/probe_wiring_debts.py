"""P5 probe: wiring debts (preregistered in BRAIN_GAP_PLAN.md).

Bars:
  (a) _walk_chain returns without raising, and yields a path when one exists
  (b) _prefrontal_buffer non-empty after a turn, bounded at 4
  (c) VSA realization used only as a fallback (primary sentence preserved)
  (d) grounding battery 0 diffs (run separately)
  (e) suites (run separately)
"""
import contextlib
import io
import os
import sys

os.environ.setdefault("RAVANA_OFFLINE", "1")
P = "C:/Users/Likhith/Documents/projects/ravana"
for p in (P, P + "/ravana/src", P + "/ravana_ml/src", P + "/ravana-v2/src"):
    if p not in sys.path:
        sys.path.insert(0, p)
from ravana.chat.engine import CognitiveChatEngine  # noqa: E402

res = {}
with contextlib.redirect_stdout(io.StringIO()):
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix="p5probe")

for name in ("_classify_triple", "_thalamic_gate",
             "_apply_activation_fatigue", "_prefrontal_gate_candidates"):
    res["has" + name] = hasattr(eng, name)

# --- Bar (a): walk no longer raises --------------------------------------
try:
    with contextlib.redirect_stdout(io.StringIO()):
        path = eng._walk_chain("ocean", set(), 3)
    res["a_raised"] = False
    res["a_path"] = path
except Exception as exc:  # noqa: BLE001
    res["a_raised"] = repr(exc)
res["a_pass"] = ("a_raised" in res and res["a_raised"] is False)

# --- Bar (b): buffer fed at the point of use + bounded -------------------
try:
    with contextlib.redirect_stdout(io.StringIO()):
        eng._walk_chain("ocean", set(), 3)
    res["b_after_walk"] = list(getattr(eng, "_prefrontal_buffer", []) or [])
    res["b_seeded_by_walk"] = bool(res["b_after_walk"])
except Exception as exc:  # noqa: BLE001
    res["b_seeded_by_walk"] = False
    res["b_err"] = repr(exc)
with contextlib.redirect_stdout(io.StringIO()):
    eng._extract_topic("what is rain", None)
res["b_grounding_write"] = "rain" in [str(x) for x in
                                      (getattr(eng, "_prefrontal_buffer", []) or [])]
# bounded: force 6 appends
for q in ("gravity", "memory", "water", "time", "light", "heat"):
    with contextlib.redirect_stdout(io.StringIO()):
        eng._extract_topic(q, None)
res["b_bounded"] = len(getattr(eng, "_prefrontal_buffer", []) or []) <= 4
res["b_pass"] = bool(res.get("b_seeded_by_walk") and res["b_grounding_write"]
                     and res["b_bounded"])

# --- Bar (c): VSA is a fallback only ------------------------------------
_src = open(os.path.join(P, "ravana/src/ravana/chat/engine_generation.py"),
            encoding="utf-8", errors="ignore").read()
res["c_rule"] = 'if vsa_sentence and not str(sentence or "").strip():' in _src
res["c_pass"] = bool(res["c_rule"])

print("RESULT " + repr(res))
