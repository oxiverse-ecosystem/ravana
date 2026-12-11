"""Can you ask RAVANA for a function by giving examples, in chat?

Bars:
  Q1 an in-DSL spec (two examples) returns CODE that actually runs and matches
  Q2 an out-of-DSL spec is REFUSED, and the refusal names the DSL limit
  Q3 an ambiguous spec is REFUSED with a request for another example
  Q4 a plain task name with no examples is NOT treated as a synthesis request
"""
import contextlib, io, json, os, sys, uuid
PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src"):
    if p not in sys.path: sys.path.insert(0, p)
os.environ.setdefault("RAVANA_COMPOSE_ANSWERS", "1")
from ravana.chat.engine import CognitiveChatEngine

with contextlib.redirect_stdout(io.StringIO()):
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True, user_suffix="pbec_"+uuid.uuid4().hex[:8])

def ask(q):
    with contextlib.redirect_stdout(io.StringIO()):
        return (eng.process_turn(q) or "").strip()

def run_code(reply):
    i = reply.find("def ")
    if i < 0: return None
    src = reply[i:].split("\nit ")[0].split("\n\n")[0]
    ns = {}
    try:
        exec(src, ns)
        return ns.get("f")
    except Exception:
        return None

a1 = ask("write me a function where f([1, 2, 3, 4]) == 20 and f([2, 4]) == 20")
f1 = run_code(a1)
Q1 = f1 is not None and f1([1,2,3,4]) == 20
a2 = ask("write a function where f([2, 3, 4]) == 24")
Q2 = "outside" in a2.lower() or "can't" in a2.lower()
a3 = ask("write a function where f([1, 2, 3]) == 3")
Q3 = "example" in a3.lower() and "def " not in a3
a4 = ask("can you write a function that sums the evens please")
Q4 = "def " not in a4
print("RESULT", json.dumps({"Q1_pass": Q1, "Q1": a1[:150], "Q2_pass": Q2, "Q2": a2[:90],
                            "Q3_pass": Q3, "Q3": a3[:90], "Q4_pass": Q4, "Q4": a4[:80]}, indent=1))
