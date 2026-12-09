"""Reservoir validity test (Dominey 2013 / Legenstein & Maass 2007).

Dominey's corticostriatal model works because a FIXED recurrent reservoir
produces states from which a simple linear readout can recover the target
structure. If a linear readout cannot decode the next word from OUR GRU
states, the reservoir — not the readout rule — is the invalid component.

Method: teacher-force the corpus, collect hidden states h_t, fit ridge
regression h_t -> one-hot(next word), evaluate on held-out sentences with
exact top-1 / top-5 / CE. No training of the reservoir (it is frozen).
"""
import contextlib
import io
import sys

import numpy as np

P = "C:/Users/Likhith/Documents/projects/ravana"
for p in (P, P + "/ravana/src", P + "/ravana_ml/src", P + "/ravana-v2/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

from ravana.chat.engine import CognitiveChatEngine  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix="resv")
nd = eng.neural_decoder
w2i = eng._decoder_word_to_idx
dw = eng._decoder_word_to_embed
bos = w2i.get("<bos>", 0)
eos = w2i.get("<eos>", 2)

seqs = []
with open(P + "/data/corpora/grounded_descriptions.txt", encoding="utf-8") as fh:
    for line in fh:
        if "\t" not in line:
            continue
        c, d = line.rstrip("\n").split("\t", 1)
        ws = [w.lower().strip(".,!?").strip("'") for w in d.split() if len(w) >= 2]
        ids = [w2i.get(w, 1) for w in ws]
        gv = dw.get(c.strip().lower())
        if len(ids) >= 3 and gv is not None:
            seqs.append((np.asarray(gv, dtype=np.float32).reshape(1, -1), ids))
        if len(seqs) >= 300:
            break

rng = np.random.RandomState(0)
order = rng.permutation(len(seqs))
train = [seqs[i] for i in order[:240]]
test = [seqs[i] for i in order[240:]]


def collect(pairs):
    H, Y = [], []
    for cond, ids in pairs:
        seq = [bos] + ids + [eos]
        with contextlib.redirect_stdout(io.StringIO()):
            logits, _ = nd.forward(cond, np.asarray(seq[:-1], dtype=np.intp))
        # hidden states are not returned by forward; recompute via traced pass
        h = np.zeros(nd.hidden_dim, dtype=np.float32)
        embs = nd.word_embedding.embed_batch_raw(np.asarray(seq[:-1], dtype=np.intp))
        proj = nd.condition_proj.forward_raw(embs)
        self_attn = nd.attention.forward_raw(
            nd.condition_proj.forward_raw(cond)) if hasattr(nd.attention, "forward_raw") else None
        for t in range(len(seq) - 1):
            h = np.asarray(nd.gru.forward_traced(proj[t], h))
            H.append(h.copy())
            Y.append(seq[t + 1])
    return np.asarray(H, dtype=np.float64), np.asarray(Y, dtype=np.int64)


Htr, Ytr = collect(train)
Hte, Yte = collect(test)
print(f"states: train={Htr.shape} test={Hte.shape} vocab={nd.vocab_size}")

# ridge regression to one-hot targets, solved in the dual/primal form
lam = 1.0
X = Htr
XtX = X.T @ X + lam * np.eye(X.shape[1])
Y1 = np.zeros((len(Ytr), nd.vocab_size), dtype=np.float64)
Y1[np.arange(len(Ytr)), Ytr] = 1.0
XtY = X.T @ Y1
W = np.linalg.solve(XtX, XtY)          # (hidden, vocab)
logits_te = Hte @ W

top1 = float((logits_te.argmax(1) == Yte).mean())
top5 = float(np.mean([Yte[i] in np.argpartition(-logits_te[i], 5)[:5]
                      for i in range(len(Yte))]))
# exact CE
mx = logits_te.max(1, keepdims=True)
p = np.exp(logits_te - mx)
p /= p.sum(1, keepdims=True)
ce = float(-np.log(np.maximum(p[np.arange(len(Yte)), Yte], 1e-12)).mean())
major = float((Yte == np.bincount(Ytr).argmax()).mean())
print(f"linear readout: top1={top1:.4f} top5={top5:.4f} CE={ce:.3f} "
      f"| majority-class top1={major:.4f} | uniform CE={np.log(nd.vocab_size):.2f}")

# how much of the state is explained by position alone?
print(f"state norm mean={np.linalg.norm(Hte,axis=1).mean():.3f} "
      f"std={np.linalg.norm(Hte,axis=1).std():.3f}")

# ── Baseline: does the reservoir beat a plain bigram? ────────────────────
from collections import defaultdict
counts = defaultdict(lambda: defaultdict(int))
for cond, ids in train:
    seq = [bos] + ids + [eos]
    for t in range(len(seq) - 1):
        counts[seq[t]][seq[t + 1]] += 1
V = nd.vocab_size
tot = 0.0
n = 0
for cond, ids in test:
    seq = [bos] + ids + [eos]
    for t in range(len(seq) - 1):
        row = counts.get(seq[t]) or {}
        s = sum(row.values())
        p = ((row.get(seq[t + 1], 0) + 0.5) / (s + 0.5 * V)) if s else 1.0 / V
        tot += -np.log(p)
        n += 1
print(f"bigram baseline: CE={tot/max(n,1):.3f}  (reservoir linear readout CE={ce:.3f})")
