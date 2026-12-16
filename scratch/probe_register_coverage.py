"""Phase 18 pre-flight: is there a listener-side vocabulary for the code words?

The self-report says "i hold N propositions", "offline consolidation: 7 queued,
0 replayed, 0 schemas promoted". Before building a register projection, measure
whether the system's OWN store offers a hypernym for each internal unit. If it
does not, the honest options are (a) drop the counter, (b) drop the unit, and
neither may invent a synonym table.
"""
import os, sys, tempfile

ROOT = r"C:\Users\Likhith\Documents\projects\ravana"
sys.path.insert(0, os.path.join(ROOT, "ravana", "src"))
sys.path.insert(0, os.path.join(ROOT, "ravana-v2", "src"))
sys.path.insert(0, os.path.join(ROOT, "ravana_ml", "src"))
os.environ["RAVANA_DATA_DIR"] = tempfile.mkdtemp(prefix="ravana_reg_")

from ravana.chat.engine import CognitiveChatEngine

eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True, user_suffix="_reg_probe")

UNITS = ["proposition", "concept", "schema", "consolidation", "replay",
         "episode", "edge", "node", "embedding", "graph"]

print("\n=== store coverage for internal units ===")
for w in UNITS:
    d = ""
    try:
        d = (eng._definitions.get(w) or "")
    except Exception:
        pass
    kw = ""
    try:
        kw = bool((eng._concept_keywords or {}).get(w))
    except Exception:
        pass
    hyp = ""
    try:
        hp = getattr(eng, "_hypernym_path", None)
        if hp is not None:
            hyp = " > ".join(hp(w) or [])
    except Exception as e:
        hyp = f"<err {e}>"
    print(f"  {w:14s} definition={d[:70]!r:74s} graph_node={kw} hypernyms={hyp!r}")

print("\n=== the three self-report turns (before) ===")
for q in ["what are you?", "do you dream?", "how many things do you know?",
          "how are you doing?"]:
    print(f"U: {q}\nA: {eng.process_turn(q)}\n")
