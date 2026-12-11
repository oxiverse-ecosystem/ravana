"""Does a reply admit it when two sources disagree?

Bars fixed before running:
  D1  two conflicting facts about a fresh subject -> the answer names BOTH targets
      and says they disagree (1/1)
  D2  six clean subjects with no conflicts get NO disagreement clause (0 fabricated)
  D3  after retracting one branch, the clause stops

Measurement isolation: fresh user_suffix, eng.save() never called, fresh invented
subject so nothing can be inherited.
"""
import contextlib, io, json, os, random, sys, uuid
PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src", PROJ + "/ravana-v2/src"):
    if p not in sys.path: sys.path.insert(0, p)
os.environ.setdefault("RAVANA_COMPOSE_ANSWERS", "1")
from ravana.chat.engine import CognitiveChatEngine

TOK = random.choice(("vok","tarn","pell","mund")) + random.choice(("grath","siph","durn"))
SUBJ = "thrander" + TOK
with contextlib.redirect_stdout(io.StringIO()):
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True, user_suffix="dis_"+uuid.uuid4().hex[:8])

def ask(q):
    with contextlib.redirect_stdout(io.StringIO()):
        return (eng.process_turn(q) or "").strip()

ask("a %s is found in the deep ocean" % SUBJ)
ask("a %s is found in shallow lakes" % SUBJ)
a1 = ask("what is %s" % SUBJ)
low = a1.lower()
D1 = ("disagree" in low) and ("deep ocean" in low) and ("shallow lakes" in low)

clean = ["water", "language", "carbon", "gravity", "a book", "time"]
D2 = 0
for s in clean:
    if "disagree" in ask("what is %s" % s).lower():
        D2 += 1

store = getattr(eng, "_learned_props", None)
if store:
    store.retract(SUBJ, "located_in", "deep ocean", reason="probe: pick one")
if getattr(eng, "_prop_composer", None):
    eng._prop_composer.refresh()
a2 = ask("what is %s" % SUBJ)
D3 = "disagree" not in a2.lower()

print("RESULT", json.dumps({
    "D1_pass": D1, "D1_answer": a1[:160],
    "D2_fabricated": D2, "D2_pass": D2 == 0,
    "D3_pass": D3, "D3_answer": a2[:120],
}, indent=1))
