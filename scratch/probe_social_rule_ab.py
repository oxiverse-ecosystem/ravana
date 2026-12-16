"""Compare two decision rules on the SAME centred social store.

rule A (current): argmax cos, accept if social and cos_best - cos_bg > 0
rule B (memo §4.5): argmax z = (cos - mu)/sigma, accept if z > 0 AND social
                    AND cos_best - cos_bg > 0
Both on mean-centred vectors. Reports per-case outcomes so the difference is
visible, not just the totals.
"""
import os, sys, tempfile
import numpy as np

ROOT = r"C:\Users\Likhith\Documents\projects\ravana"
sys.path.insert(0, os.path.join(ROOT, "ravana", "src"))
sys.path.insert(0, os.path.join(ROOT, "ravana-v2", "src"))
sys.path.insert(0, os.path.join(ROOT, "ravana_ml", "src"))
os.environ["RAVANA_DATA_DIR"] = tempfile.mkdtemp(prefix="ravana_rule_")

from ravana.chat.engine import CognitiveChatEngine
from ravana.language.prefrontal_workspace import SpeechActClassifier

eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True, user_suffix="_rule_probe")
vec = eng._glove_vector
sac = SpeechActClassifier(vector_fn=vec)

store = sac._social_store()
mean = sac._social_mean
bg = sac._social_bg


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n else v


def decide(text):
    sv = sac._sentence_vector(text)
    if sv is None:
        return None, None, {}
    sv = unit(sv - mean)
    cos = {}
    z = {}
    for cls, st in store.items():
        c = st["centroid"]
        cos[cls] = float(sv @ c)
        z[cls] = (cos[cls] - st["mu"]) / (st["sigma"] or 1e-3)
    bgc = float(sv @ bg) if bg is not None else 0.0
    a_best = max(cos, key=cos.get)
    a = a_best if (a_best in sac.SOCIAL_PROTOTYPES and cos[a_best] - bgc > 0) else "ABSTAIN"
    b_best = max(z, key=z.get)
    b = (b_best if (b_best in sac.SOCIAL_PROTOTYPES and z[b_best] > 0
                    and cos[b_best] - bgc > 0) else "ABSTAIN")
    # C: social must also beat the STATEMENT class (a proposition is not an act)
    c_best = max((k for k in cos if k in sac.SOCIAL_PROTOTYPES), key=lambda k: cos[k])
    c = (c_best if (cos[c_best] - bgc > 0 and cos[c_best] > cos.get("statement", -9))
         else "ABSTAIN")
    return a, b, {"c": c, "cos_best": a_best, "z_best": b_best,
                  "margin": cos[a_best] - bgc, "st": cos.get("statement")}


CASES = [
    ("catch you later!", "farewell"), ("peace out", "farewell"),
    ("talk soon", "farewell"), ("i'm off now", "farewell"),
    ("alright, i gotta run", "farewell"), ("until next time", "farewell"),
    ("have a good one", "farewell"), ("i'll let you go", "farewell"),
    ("hey there", "greeting"), ("good morning", "greeting"),
    ("thanks a lot", "thanks"), ("appreciate it", "thanks"),
    ("my apologies", "apology"), ("sorry about that", "apology"),
    ("what is a river?", "NOT"), ("thanks, but what is a river?", "NOT"),
    ("where do bees live?", "NOT"), ("how are you?", "NOT"),
    ("i think you are wrong about that", "NOT"),
    ("the weather changed suddenly", "NOT"),
    ("the exam got moved up a week", "NOT"),
    ("bees eat honey", "NOT"),
]

oa = ob = 0
print(f"{'case':40s} {'A(cos)':12s} {'B(z+bg)':12s} want")
for t, want in CASES:
    a, b, info = decide(t)
    c = info["c"]
    ga = "ABSTAIN" if a == "ABSTAIN" else a
    gb = "ABSTAIN" if b == "ABSTAIN" else b
    okc = (c == want) or (want == "NOT" and c == "ABSTAIN")
    oka = (ga == want) or (want == "NOT" and ga == "ABSTAIN")
    okb = (gb == want) or (want == "NOT" and gb == "ABSTAIN")
    oa += oka; ob += okb; globals()['oc'] = globals().get('oc', 0) + okc
    print(f"{t!r:40s} {ga:12s} {gb:12s} {c:12s} {want:8s} {'A' if oka else ' '}{'B' if okb else ' '}{'C' if okc else ' '}")
print(f"\nA (cos+bg): {oa}/{len(CASES)}   B (z+bg): {ob}/{len(CASES)}   C (A + beats statement): {oc}/{len(CASES)}")
