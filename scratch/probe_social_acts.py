"""Probe: does the social-act prototype generalise to UNSEEN closings?

Uses the live PFC path (`_detect_question_type`), so this measures what the
engine actually routes, not the classifier in isolation. Controls:
  - unseen farewells must classify farewell
  - information questions must NOT (even with a social token in front)
  - statements must NOT
"""
import os, sys, tempfile

ROOT = r"C:\Users\Likhith\Documents\projects\ravana"
sys.path.insert(0, os.path.join(ROOT, "ravana", "src"))
sys.path.insert(0, os.path.join(ROOT, "ravana-v2", "src"))
sys.path.insert(0, os.path.join(ROOT, "ravana_ml", "src"))

tmp = tempfile.mkdtemp(prefix="ravana_social_")
os.environ["RAVANA_DATA_DIR"] = tmp

from ravana.chat.engine import CognitiveChatEngine

eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True, user_suffix="_social_probe")
pfc = eng.pfc_workspace
sac = pfc._sac or __import__("ravana.language.prefrontal_workspace", fromlist=["x"]).SpeechActClassifier(vector_fn=eng._glove_vector)

CASES = [
    # unseen farewells (not strings in any rule)
    ("catch you later!", "farewell"),
    ("peace out", "farewell"),
    ("talk soon", "farewell"),
    ("i'm off now", "farewell"),
    ("alright, i gotta run", "farewell"),
    ("until next time", "farewell"),
    # unseen thanks/apology (generalisation beyond farewell)
    ("cheers, that helps", "thanks"),
    ("my bad", "apology"),
    # controls: must NOT be social
    ("what is a river?", "NOT"),
    ("thanks, but what is a river?", "NOT"),
    ("i think you are wrong about that", "NOT"),
    ("where do bees live?", "NOT"),
    ("the weather changed suddenly", "NOT"),
    ("bees eat honey", "NOT"),
    ("the exam got moved up a week", "NOT"),
    ("i gotta run", "farewell"),
    ("how are you?", "NOT"),
]

print("\n=== classifier (joint store, relative decision) ===")
ok = 0
for text, want in CASES:
    act, raw = sac.classify_social(text)
    raw_s = ' '.join(f'{k}={v:.2f}' for k, v in sorted(raw.items(), key=lambda kv: -kv[1])[:4])
    got = act if act != "ABSTAIN" else "NOT"
    good = (got == want)
    ok += good
    print(f"{'OK ' if good else 'BAD'} {text!r:38s} -> {act:14s} want {want:7s} | {raw_s}")
print(f"\n{ok}/{len(CASES)} correct")

print("\n=== routed question type via PFC ===")
for text, _ in CASES:
    qt, _parts = pfc.detect_question_type(text)
    print(f"{text!r:45s} -> {qt}")
