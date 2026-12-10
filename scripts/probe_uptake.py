"""P16: is uptake OFFERED by content, or emitted at random?

Before: `random.random() < 0.5` appended a question to every definition answer
regardless of what was said — the signature of emitted rather than addressed
output (Clark & Carlson 1982; Clark & Brennan 1991).

Bars fixed before running:
  U1 thin answers end with an uptake offer  >= 0.60
  U2 solid answers end with an uptake offer <= 0.20
  U3 no answer's tail is decided by RNG (checked by code inspection + variance:
     the same query twice in one process must give the same tail)
"""
import contextlib, io, json, os, sys

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src", PROJ + "/ravana-v2/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

THIN = ["what is obsidian", "what is basalt", "describe basalt"]
SOLID = ["what is water", "what is gravity", "what is a cat", "what is language",
         "what is carbon"]

from ravana.chat.engine import CognitiveChatEngine  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True, user_suffix="uptake1")

def ask(q):
    with contextlib.redirect_stdout(io.StringIO()):
        return (eng.process_turn(q) or "").strip()

rows = []
for label, qs in (("thin", THIN), ("solid", SOLID)):
    for q in qs:
        a = ask(q)
        rows.append([label, q, a.rstrip().endswith("?"), a[-45:]])

# U3: determinism of the tail within a process
a1, a2 = ask("describe basalt"), ask("describe basalt")
det = a1 == a2

def rate(label):
    rs = [r for r in rows if r[0] == label]
    return round(sum(1 for r in rs if r[2]) / len(rs), 3) if rs else 0.0

out = {"U1_thin_uptake": rate("thin"), "U2_solid_uptake": rate("solid"),
       "U3_tail_deterministic": det, "rows": rows}
print("RESULT", json.dumps(out, indent=1))
