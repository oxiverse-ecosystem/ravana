"""S2 branch test, fair version: reservoir driven by WORD EMBEDDINGS, not one-hot.

The previous ESN (one-hot input) lost to a bigram. That was a handicap: the
corticostriatal model assumes structured cortical input, and the decoder gets
GloVe-derived vectors. Here the reservoir input is the projected word embedding
(same 75-D vectors the decoder uses), so the comparison is like-for-like.

Bars: next-word CE < bigram CE, and class acc > majority + 0.10.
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
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True, user_suffix="esnemb")
dw = eng._decoder_word_to_embed
D = len(next(iter(dw.values())))
print("embedding dim:", D, "words with vectors:", len(dw))

sentences = []
with open(P + "/data/corpora/grounded_descriptions.txt", encoding="utf-8") as fh:
    for line in fh:
        if "\t" not in line:
            continue
        c, d = line.rstrip("\n").split("\t", 1)
        ws = [w.lower().strip(".,!?").strip("'") for w in d.split() if len(w) >= 2]
        if len(ws) >= 3:
            sentences.append(ws)
        if len(sentences) >= 300:
            break

vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}
for ws in sentences:
    for w in ws:
        if w not in vocab:
            vocab[w] = len(vocab)
V = len(vocab)


def to_ids(ws):
    return [vocab.get(w, 3) for w in ws]


rng = np.random.RandomState(0)
order = rng.permutation(len(sentences))
train = [sentences[i] for i in order[:240]]
test = [sentences[i] for i in order[240:]]

# input matrix: random projection of the word embedding into the reservoir
r = np.random.RandomState(3)


def build(N=1000, k_rec=20, sr=0.9, seed=1):
    rng2 = np.random.RandomState(seed)
    W_in = rng2.randn(N, D) / np.sqrt(D)
    W = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        idx = rng2.choice(N, k_rec, replace=False)
        W[i, idx] = rng2.randn(k_rec)
    ev = np.max(np.abs(np.linalg.eigvals(W)))
    W *= (sr / ev) if ev > 0 else 1.0
    return W_in, W


def run(W_in, W, pairs, N):
    H, Y, Yc = [], [], []
    for ws in pairs:
        ids = to_ids(ws)
        seq = [1] + ids + [2]
        words = ["<bos>"] + ws + ["<eos>"]
        h = np.zeros(N, dtype=np.float32)
        for t in range(len(seq) - 1):
            tok = words[t]
            vec = dw.get(tok)
            x = np.asarray(vec, dtype=np.float32) if vec is not None \
                else np.zeros(D, dtype=np.float32)
            h = np.tanh(W_in @ x + W @ h)
            H.append(h.copy())
            Y.append(seq[t + 1])
            Yc.append(1 if words[t + 1] in FUNC else 0)
    return (np.asarray(H, dtype=np.float64), np.asarray(Y), np.asarray(Yc))


for N in (1000, 2000):
    W_in, W = build(N=N)
    Htr, Ytr, Ctr = run(W_in, W, train, N)
    Hte, Yte, Cte = run(W_in, W, test, N)
    lam = 1.0
    Y1 = np.zeros((len(Ytr), V))
    Y1[np.arange(len(Ytr)), Ytr] = 1.0
    Wr = np.linalg.solve(Htr.T @ Htr + lam * np.eye(N), Htr.T @ Y1)
    lg = Hte @ Wr
    mx = lg.max(1, keepdims=True)
    p = np.exp(lg - mx)
    p /= p.sum(1, keepdims=True)
    ce = float(-np.log(np.maximum(p[np.arange(len(Yte)), Yte], 1e-12)).mean())
    Wr2 = np.linalg.solve(Htr.T @ Htr + lam * np.eye(N), Htr.T @ np.eye(2)[Ctr])
    acc = float(((Hte @ Wr2).argmax(1) == Cte).mean())
    maj = float((Cte == np.bincount(Ctr).argmax()).mean())
    print(f"N={N}: next-word CE={ce:.3f} | class acc={acc:.3f} "
          f"majority={maj:.3f} (+{acc-maj:.3f})")

from collections import defaultdict
cnt = defaultdict(lambda: defaultdict(int))
for ws in train:
    seq = [1] + to_ids(ws) + [2]
    for t in range(len(seq) - 1):
        cnt[seq[t]][seq[t + 1]] += 1
tot, n = 0.0, 0
for ws in test:
    seq = [1] + to_ids(ws) + [2]
    for t in range(len(seq) - 1):
        row = cnt.get(seq[t]) or {}
        s = sum(row.values())
        pr = ((row.get(seq[t + 1], 0) + 0.5) / (s + 0.5 * V)) if s else 1.0 / V
        tot += -np.log(pr)
        n += 1
print(f"bigram CE={tot/max(n,1):.3f}")
