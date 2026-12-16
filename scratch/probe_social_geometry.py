"""Diagnose the geometry before tuning: are the social prototypes separable?

Measured on the live 64-D projected GloVe space, mean-pooled sentence vectors.
Compares three representations:
  raw            -- mean-pool, unit norm (what classify_social used)
  mean-centered  -- subtract the global mean of all exemplar vectors
                    (anisotropy correction; Mu & Viswanath 2018,
                     Ethayarajh 2019)
  all-but-top-1  -- additionally remove the first principal component
"""
import os, sys, tempfile
import numpy as np

ROOT = r"C:\Users\Likhith\Documents\projects\ravana"
sys.path.insert(0, os.path.join(ROOT, "ravana", "src"))
sys.path.insert(0, os.path.join(ROOT, "ravana-v2", "src"))
sys.path.insert(0, os.path.join(ROOT, "ravana_ml", "src"))
os.environ["RAVANA_DATA_DIR"] = tempfile.mkdtemp(prefix="ravana_geom_")

from ravana.chat.engine import CognitiveChatEngine
from ravana.language.prefrontal_workspace import SpeechActClassifier

eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True, user_suffix="_geom_probe")
vec = eng._glove_vector


def sent_vec(text):
    vs = [vec(w) for w in text.lower().split() if vec(w) is not None]
    if not vs:
        return None
    a = np.stack(vs).mean(axis=0)
    return a


ex = {}
for cls in ("greeting", "farewell", "thanks", "apology", "acknowledgment"):
    ex[cls] = list(SpeechActClassifier.SOCIAL_PROTOTYPES[cls])
ex["question"] = list(SpeechActClassifier.PROTOTYPES["question"])
ex["statement"] = list(SpeechActClassifier.PROTOTYPES["statement"])

allv = [sent_vec(t) for ts in ex.values() for t in ts]
allv = [v for v in allv if v is not None]
M = np.stack(allv)
mean = M.mean(axis=0)
Mc = M - mean
# top-1 PC
U, S, Vt = np.linalg.svd(Mc, full_matrices=False)
pc1 = Vt[0]


def rep(text, mode):
    v = sent_vec(text)
    if v is None:
        return None
    if mode == "raw":
        pass
    elif mode == "center":
        v = v - mean
    else:
        v = (v - mean) - np.dot(v - mean, pc1) * pc1
    n = np.linalg.norm(v)
    return v / n if n else v


def centroids(mode):
    out = {}
    for cls, ts in ex.items():
        vs = [rep(t, mode) for t in ts]
        vs = [v for v in vs if v is not None]
        c = np.stack(vs).mean(axis=0)
        out[cls] = c / (np.linalg.norm(c) or 1)
    return out


for mode in ("center",):
    C = centroids(mode)
    names = list(C)
    print(f"\n=== {mode}: centroid pairwise cosine ===")
    sims = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            sims.append(float(C[names[i]] @ C[names[j]]))
    print(f"  mean pairwise cos = {np.mean(sims):.3f}  max = {max(sims):.3f}  min = {min(sims):.3f}")

    tests = [
        ("catch you later!", "farewell"), ("peace out", "farewell"),
        ("talk soon", "farewell"), ("i'm off now", "farewell"),
        ("alright, i gotta run", "farewell"), ("until next time", "farewell"),
        ("hey there", "greeting"), ("good morning", "greeting"),
        ("thanks a lot", "thanks"), ("appreciate it", "thanks"),
        ("my apologies", "apology"), ("sorry about that", "apology"),
        # controls -- must NOT be social (want one of question/statement)
        ("what is a river?", "NOT"), ("thanks, but what is a river?", "NOT"),
        ("where do bees live?", "NOT"), ("how are you?", "NOT"),
        ("i think you are wrong about that", "NOT"),
        ("the weather changed suddenly", "NOT"),
    ]
    # Background model: centroid of ALL exemplars is "generic utterance".
    # A class must beat the background (positive margin) to count as recognised
    # -- a zero boundary, not a tuned constant.
    bg = np.stack([rep(t, mode) for ts in ex.values() for t in ts
                   if rep(t, mode) is not None]).mean(axis=0)
    bg = bg / (np.linalg.norm(bg) or 1)
    ok = 0
    for t, want in tests:
        v = rep(t, mode)
        if v is None:
            print(f"  OOV {t}")
            continue
        sims2 = sorted(((float(v @ c), k) for k, c in C.items()), reverse=True)
        best, second = sims2[0], sims2[1]
        margin = best[0] - float(v @ bg)
        got = best[1] if (best[1] not in ("question", "statement") and margin > 0) else "NOT"
        good = got == want
        ok += good
        print(f"  {'OK ' if good else 'BAD'} {t!r:36s} -> {got:13s} best={best[1]}:{best[0]:.2f} margin={margin:+.2f} want {want}")
    print(f"  -> {ok}/{len(tests)}")
