"""S1 precondition (DECODER_NEURO_BASIS_AUDIT.md §5): can a LINEAR readout
recover coarse grammatical structure (closed- vs open-class token) from the
frozen reservoir states, as Dominey's corticostriatal readout recovers roles?

Bars (preregistered in the audit): role-class top-1 must exceed the
majority-class rate by >= 10 points AND beat a bigram on the same labels.
Otherwise S2 (replace the reservoir) is mandatory.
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

FUNC = set("""a an the is are was were be been being have has had do does did will
would could should may might shall can not no nor so if then than too very just
about also into over after before between through during because while which who
whom what when where why how all each every both few more most some any this that
these those it its they them their we our you your he she him her his i me my
myself am of to for with from at by as on in and but or""".split())

with contextlib.redirect_stdout(io.StringIO()):
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True, user_suffix="role")
nd = eng.neural_decoder
w2i = eng._decoder_word_to_idx
i2w = eng._decoder_idx_to_word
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
            seqs.append((np.asarray(gv, dtype=np.float32), ids, ws))
        if len(seqs) >= 300:
            break

rng = np.random.RandomState(0)
order = rng.permutation(len(seqs))
train = [seqs[i] for i in order[:240]]
test = [seqs[i] for i in order[240:]]


def collect(pairs):
    H, Y = [], []
    for cond, ids, ws in pairs:
        seq = [bos] + ids + [eos]
        words = ["<bos>"] + ws + ["<eos>"]
        h = np.zeros(nd.hidden_dim, dtype=np.float32)
        proj = nd.condition_proj.forward_raw(
            nd.word_embedding.embed_batch_raw(np.asarray(seq[:-1], dtype=np.intp)))
        for t in range(len(seq) - 1):
            h = np.asarray(nd.gru.forward_traced(proj[t], h))
            nxt = 1 if words[t + 1] in FUNC else 0   # 1 = closed class
            H.append(h.copy())
            Y.append(nxt)
    return np.asarray(H, dtype=np.float64), np.asarray(Y, dtype=np.int64)


Htr, Ytr = collect(train)
Hte, Yte = collect(test)
lam = 1.0
X = Htr
W = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]),
                    X.T @ np.eye(2)[Ytr])
pred = (Hte @ W).argmax(1)
acc = float((pred == Yte).mean())
maj = float((Yte == np.bincount(Ytr).argmax()).mean())

# bigram on the same labels
from collections import defaultdict
cnt = defaultdict(lambda: defaultdict(int))
for cond, ids, ws in train:
    seq = ["<bos>"] + ws + ["<eos>"]
    for t in range(len(seq) - 1):
        cnt[1 if seq[t] in FUNC else 0][1 if seq[t + 1] in FUNC else 0] += 1
ok = 0
for cond, ids, ws in test:
    seq = ["<bos>"] + ws + ["<eos>"]
    for t in range(len(seq) - 1):
        cur = 1 if seq[t] in FUNC else 0
        row = cnt.get(cur) or {0: 1, 1: 1}
        guess = max(row, key=row.get)
        if guess == (1 if seq[t + 1] in FUNC else 0):
            ok += 1
    n = sum(1 for _ in range(len(seq) - 1))
big_acc = ok / max(len(Yte), 1)

print(f"states: {Htr.shape} / {Hte.shape}")
print(f"linear role readout acc = {acc:.4f}")
print(f"majority-class  acc     = {maj:.4f}")
print(f"bigram-on-labels acc    = {big_acc:.4f}")
print(f"S1 bar (>= maj+0.10 and > bigram): "
      f"{'PASS' if (acc >= maj + 0.10 and acc > big_acc) else 'FAIL -> S2 mandatory'}")
