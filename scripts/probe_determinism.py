"""Bar for Priority 1: 5 boots x N queries must be byte-identical."""
import contextlib
import io
import sys

P = "C:/Users/Likhith/Documents/projects/ravana"
for p in (P, P + "/ravana/src", P + "/ravana_ml/src", P + "/ravana-v2/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

from ravana.chat.engine import CognitiveChatEngine  # noqa: E402

QUERIES = [
    "what causes tornado",
    "what causes frost",
    "how does a fan cool the air",
    "what is rain",
    "why is the ocean salty",
]

for q in QUERIES:
    outs = set()
    for i in range(5):
        with contextlib.redirect_stdout(io.StringIO()):
            eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                                      user_suffix=f"det{i}")
            r = (eng.process_turn(q) or "").strip()
        outs.add(r)
    print(f"{q!r}: distinct={len(outs)} {'PASS' if len(outs)==1 else 'FAIL'}")
    if len(outs) > 1:
        for o in list(outs)[:3]:
            print("    ", o[:100])
