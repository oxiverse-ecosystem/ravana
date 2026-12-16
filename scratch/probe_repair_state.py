"""What does the engine actually know about the previous turn at a repair?

Prints the discourse state available BEFORE any grounding of the repair turn:
episodic transcript records, _last_subject, and the learned-prop subjects.
"""
import os, sys, tempfile

ROOT = r"C:\Users\Likhith\Documents\projects\ravana"
sys.path.insert(0, os.path.join(ROOT, "ravana", "src"))
sys.path.insert(0, os.path.join(ROOT, "ravana-v2", "src"))
sys.path.insert(0, os.path.join(ROOT, "ravana_ml", "src"))
os.environ["RAVANA_DATA_DIR"] = tempfile.mkdtemp(prefix="ravana_repair_")

from ravana.chat.engine import CognitiveChatEngine

e = CognitiveChatEngine(dim=64, seed=42, baby_mode=True, user_suffix="_repair_probe")

for t in ["what do bees eat?",
          "that is wrong, bees eat honey not nectar",
          "sorry, i mean they make honey from nectar"]:
    a = e.process_turn(t)
    print(f"\nU: {t}\nA: {a}")
    print("   _last_subject =", repr(getattr(e, "_last_subject", None)))
    print("   transcript tail:")
    for rec in e._episodic_transcript[-3:]:
        print("     ", {k: rec.get(k) for k in ("text", "topic", "facts")})
    lp = getattr(e, "_learned_props", None)
    if lp is not None:
        try:
            print("   prop subjects:", list(lp._rows.keys())[-8:] if hasattr(lp, "_rows") else "n/a")
        except Exception as ex:
            print("   prop introspect failed:", ex)

print("\nU: what do bees eat?\nA:", e.process_turn("what do bees eat?"))
