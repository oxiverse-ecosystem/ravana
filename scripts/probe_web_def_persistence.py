"""P3 probe: web store unification (preregistered in BRAIN_GAP_PLAN.md).

Bars:
  (a) a stubbed successful web answer mirrors the snippet into
      `_definitions` AND `consult_internal(subject)` returns a
      definition-kind hit;
  (b) a plural subject hits a singular BeliefStore key;
  (c) CognitiveDB save_metadata/load_metadata round-trip carries the
      definition dict (durability without a full engine restart).

Live end-to-end (real search + real restart) is blocked: the IntentForge
gateway at :4000 is down and RAVANA_OFFLINE disables the live path. That
half is reported as BLOCKED, never as passed.
"""
import contextlib
import io
import os
import sys
import tempfile

os.environ.setdefault("RAVANA_OFFLINE", "1")
PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src",
          PROJ + "/ravana-v2/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

from ravana.chat.brain_regions import consult_internal  # noqa: E402
from ravana.chat.engine import CognitiveChatEngine  # noqa: E402

SUBJ = "basalt"
SNIP = ("Basalt is a dark fine-grained volcanic rock that forms from "
        "rapid cooling of lava at the surface.")

results = {}

with contextlib.redirect_stdout(io.StringIO()):
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix="p3probe")

# --- Bar (a): mirror write + consult hit ---------------------------------
eng._definitions.pop(SUBJ, None)
eng._trace_enabled = False
wrote = eng._store_web_definition(SUBJ, SNIP)
stored = eng._definitions.get(SUBJ)
ans = consult_internal(SUBJ, eng)
results["a_write"] = bool(wrote and stored and SNIP[:40] in stored)
results["a_consult"] = bool(ans is not None
                            and getattr(ans, "source", "") == "definition")
results["a_consult_kind"] = getattr(ans, "source", None) if ans else None

# quality guard: a worse definition must NOT replace the stored one
worse = "Basalt is a thing."
wrote_worse = eng._store_web_definition(SUBJ, worse)
results["a_no_degrade"] = (wrote_worse is False
                          and eng._definitions.get(SUBJ) == stored)

# --- Bar (b): plural subject resolves a singular belief key --------------
try:
    eng.belief_store.assert_belief("rain", "def",
                                   "water falling from clouds", confidence=0.5)
    bel_ans = consult_internal("rains", eng)
    results["b_belief_singular"] = bool(
        bel_ans is not None and getattr(bel_ans, "source", "") == "belief")
    results["b_kind"] = getattr(bel_ans, "source", None) if bel_ans else None
except Exception as exc:  # noqa: BLE001
    results["b_belief_singular"] = False
    results["b_error"] = repr(exc)

# --- Bar (c): durable mirror round-trip ----------------------------------
db = getattr(eng, "db", None)
if db is None:
    results["c_durable"] = False
    results["c_note"] = "no db handle"
else:
    db.save_metadata("definitions", eng._definitions)
    back = db.load_metadata("definitions") or {}
    results["c_durable"] = SNIP[:40] in str(back.get(SUBJ, ""))
    results["c_keys"] = len(back)

results["blocked"] = "live web e2e (gateway :4000 down; RAVANA_OFFLINE)"
print("RESULT " + repr(results))
