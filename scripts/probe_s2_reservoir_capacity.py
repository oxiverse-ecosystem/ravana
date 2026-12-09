"""S2 branch test: can ANY reservoir here beat a bigram on this corpus?

The shipped core is a 256-dim GRU that scores CE 9.70 against a bigram's
8.86 (DECODER_NEURO_BASIS_AUDIT.md §3). Before rebuilding anything, test
whether a genuine echo-state reservoir — larger, spectrally tuned, untrained,
the thing Dominey/Legenstein-Maass actually assume — clears the same bar.
Pure numpy: no engine, no CognitiveChatEngine boot.

Bars (pre-declared):
  B1  linear next-word readout CE < bigram CE on held-out sentences
  B2  linear closed/open-class readout accuracy > majority + 0.10
If B1/B2 pass -> S2a (build a real reservoir) is worth it.
If they fail -> S2b (decoder as reranker over realizer candidates) is the path.
"""
import sys

import numpy as np

P = "C:/Users/Likhith/Documents/projects/ravana"
sys.path.insert(0, P + "/ravana/src")

FUNC = set("""a an the is are was were be been being have has had do does did will
would could should may might shall can not no nor so if then than too very just
about also into over after before between through during because while which who
whom what when where why how all each every both few more most some any this that
these those it its they them their we our you your he she him her his i me my
myself am of to for with from at by as on in and but or""".split())

# ── corpus ────────────────────────────────────────────────────────────────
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
print(f"sentences={len(sentences)} vocab={V}")


def to_ids(ws):
    return [vocab.get(w, 3) for w in ws]


rng = np.random.RandomState(0)
order = rng.permutation(len(sentences))
train = [sentences[i] for i in order[:240]]
test = [sentences[i] for i in order[240:]]

# ── reservoir: sparse random ESN, spectral radius tuned to the edge ───────
def build_reservoir(N=1000, k_in=8, k_rec=20, sr=0.9, seed=1):
    r = np.random.RandomState(seed)
    W_in = np.zeros((N, V), dtype=np.float32)
    for i in range(N):
        idx = r.choice(V, k_in, replace=False)
        W_in[i, idx] = r.randn(k_in) / np.sqrt(k_in)
    W = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        idx = r.choice(N, k_rec, replace=False)
        W[i, idx] = r.randn(k_rec)
    # scale to the requested spectral radius
    ev = np.max(np.abs(np.linalg.eigvals(W)))
    W *= (sr / ev) if ev > 0 else 1.0
    return W_in, W


def run_states(W_in, W, pairs, N):
    H, Y, Yc, prev = [], [], [], []
    h = np.zeros(N, dtype=np.float32)
    for ws in pairs:
        ids = to_ids(ws)
        seq = [1] + ids + [2]            # bos ... eos
        words = ["<bos>"] + ws + ["<eos>"]
        h = np.zeros(N, dtype=np.float32)
        for t in range(len(seq) - 1):
            h = np.tanh(W_in[:, seq[t]] + W @ h)
            H.append(h.copy())
            Y.append(seq[t + 1])
            Yc.append(1 if words[t + 1] in FUNC else 0)
            prev.append(seq[t])
    return (np.asarray(H, dtype=np.float64), np.asarray(Y),
            np.asarray(Yc), np.asarray(prev))


for N in (1000, 2000):
    W_in, W = build_reservoir(N=N)
    Htr, Ytr, Ctr, Ptr = run_states(W_in, W, train, N)
    Hte, Yte, Cte, Pte = run_states(W_in, W, test, N)
    lam = 1.0
    # B1: next-word linear readout
    Y1 = np.zeros((len(Ytr), V))
    Y1[np.arange(len(Ytr)), Ytr] = 1.0
    Wr = np.linalg.solve(Htr.T @ Htr + lam * np.eye(N), Htr.T @ Y1)
    lg = Hte @ Wr
    mx = lg.max(1, keepdims=True)
    p = np.exp(lg - mx)
    p /= p.sum(1, keepdims=True)
    ce = float(-np.log(np.maximum(p[np.arange(len(Yte)), Yte], 1e-12)).mean())
    top1 = float((lg.argmax(1) == Yte).mean())
    # B2: class readout
    Wr2 = np.linalg.solve(Htr.T @ Htr + lam * np.eye(N), Htr.T @ np.eye(2)[Ctr])
    acc = float(((Hte @ Wr2).argmax(1) == Cte).mean())
    maj = float((Cte == np.bincount(Ctr).argmax()).mean())
    print(f"N={N}: next-word CE={ce:.3f} top1={top1:.3f} | class acc={acc:.3f} "
          f"majority={maj:.3f} (+{acc-maj:.3f})")

# ── bigram reference on the same split ───────────────────────────────────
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
