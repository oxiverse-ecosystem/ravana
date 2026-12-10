"""Does the decline for untaught subjects depend on the corpus?

Run three times: corpora present, corpora absent, and with web forced off
(RAVANA_OFFLINE=1, as tests/conftest.py does). Bar (fixed before running):
  G1  every untaught probe declines in ALL three conditions (identical verdicts)
  G2  no KNOWN probe declines in any condition (no over-decline)
"""
import contextlib, io, json, os, sys

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src", PROJ + "/ravana-v2/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

UNTAUGHT = ["flibbertigibbet", "zorblat", "quindlewick", "brimbletap"]
KNOWN = ["water", "gravity", "sun"]

from ravana.chat.engine import CognitiveChatEngine  # noqa: E402

rows = []
with contextlib.redirect_stdout(io.StringIO()):
    eng = CognitiveChatEngine(data_dir=os.path.join(PROJ, "weights"),
                              user_suffix="unkgate")
defs = len(getattr(eng, "_definitions", {}) or {})
for w in UNTAUGHT:
    with contextlib.redirect_stdout(io.StringIO()):
        out = (eng.process_turn("use the word %s in a sentence" % w) or "").strip()
    rows.append(["untaught", w, not out.lower().startswith(w + " "), out[:60]])
for w in KNOWN:
    with contextlib.redirect_stdout(io.StringIO()):
        out = (eng.process_turn("what is %s" % w) or "").strip()
    rows.append(["known", w, "declined" not in out.lower() and len(out) > 25, out[:60]])

print("RESULT", json.dumps({"definitions": defs,
                            "offline": os.environ.get("RAVANA_OFFLINE"),
                            "rows": rows}, indent=1))
