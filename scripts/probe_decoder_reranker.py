"""S2b probe: can the decoder RERANK realizer candidates?

Bars (preregistered in DECODER_NEURO_BASIS_AUDIT.md §9):
  B1 forced-choice top-1 >= 0.50, bootstrap CI excluding chance (0.25), n >= 200
  B2 must beat the same procedure driven by a bigram LM
  B3 promotion bars untouched, use_linggen stays False

Candidates are built from the SAME words, so surface length and vocabulary
cannot give the answer away.
"""
import contextlib
import io
import random
import sys

import numpy as np

P = "C:/Users/Likhith/Documents/projects/ravana"
for p in (P, P + "/ravana/src", P + "/ravana_ml/src", P + "/ravana-v2/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

from ravana.chat.engine import CognitiveChatEngine  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True, user_suffix="rerank")
nd = eng.neural_decoder
w2i = eng._decoder_word_to_idx
dw = eng._decoder_word_to_embed
bos = w2i.get("<bos>", 0)
eos = w2i.get("<eos>", 2)

FUNC = set("""a an the is are was were be been being have has had do does did will
would could should may might shall can not no nor so if then than too very just
about also into over after before between through during because while which who
whom what when where why how all each every both few more most some any this that
these those it its they them their we our you your he she him her his i me my
myself am of to for with from at by as on in and but or""".split())

pairs = []
with open(P + "/data/corpora/grounded_descriptions.txt", encoding="utf-8") as fh:
    for line in fh:
        if "\t" not in line:
            continue
        c, d = line.rstrip("\n").split("\t", 1)
        ws = [w.lower().strip(".,!?").strip("'") for w in d.split() if len(w) >= 2]
        gv = dw.get(c.strip().lower())
        if len(ws) >= 4 and gv is not None:
            pairs.append((c.strip(), ws, np.asarray(gv, dtype=np.float32)))
        if len(pairs) >= 300:
            break
print(f"items={len(pairs)}")

content_pool = sorted({w for _, ws, _ in pairs for w in ws if w not in FUNC})
rng = random.Random(0)


def perturb(ws):
    """Three same-vocabulary perturbations of one sentence."""
    out = []
    idx = [i for i, w in enumerate(ws) if w not in FUNC]
    # 1) swap two content words
    if len(idx) >= 2:
        a, b = rng.sample(idx, 2)
        p = list(ws)
        p[a], p[b] = p[b], p[a]
        out.append(p)
    # 2) replace one content word with another corpus content word
    if idx:
        i = rng.choice(idx)
        rep = rng.choice(content_pool)
        p = list(ws)
        p[i] = rep
        out.append(p)
    # 3) move the last content word to the front
    if idx:
        i = idx[-1]
        p = list(ws)
        w = p.pop(i)
        p.insert(0, w)
        out.append(p)
    return out


def score_decoder(ids, cond):
    """Mean token NLL of `ids` under the decoder, conditioned on `cond`."""
    seq = [bos] + ids + [eos]
    with contextlib.redirect_stdout(io.StringIO()):
        logits, _ = nd.forward(cond.reshape(1, -1),
                              np.asarray(seq[:-1], dtype=np.intp))
    lg = np.asarray(logits, dtype=np.float64)
    lg = lg - lg.max(1, keepdims=True)
    p = np.exp(lg)
    p /= p.sum(1, keepdims=True)
    nll = -np.log(np.maximum(p[np.arange(len(seq) - 1), np.asarray(seq[1:])],
                             1e-12))
    return float(nll.mean())


# ── bigram LM baseline, same ranking procedure ───────────────────────────
from collections import defaultdict
bcnt = defaultdict(lambda: defaultdict(int))
for _, ws, _ in pairs:
    seq = [bos] + [w2i.get(w, 1) for w in ws] + [eos]
    for t in range(len(seq) - 1):
        bcnt[seq[t]][seq[t + 1]] += 1
V = nd.vocab_size


def score_bigram(ids, cond):
    seq = [bos] + ids + [eos]
    tot = 0.0
    for t in range(len(seq) - 1):
        row = bcnt.get(seq[t]) or {}
        s = sum(row.values())
        pr = ((row.get(seq[t + 1], 0) + 0.5) / (s + 0.5 * V)) if s else 1.0 / V
        tot += -np.log(pr)
    return tot / (len(seq) - 1)


dec_hits = big_hits = 0
n = 0
dec_ranks = []
for concept, ws, gv in pairs:
    cands = [ws] + perturb(ws)
    if len(cands) != 4:
        continue
    ids_list = [[w2i.get(w, 1) for w in c] for c in cands]
    ds = [score_decoder(ids, gv) for ids in ids_list]
    bs = [score_bigram(ids, gv) for ids in ids_list]
    if min(ds) == ds[0] or ds.count(min(ds)) > 1:
        pass
    dec_hits += int(np.argmin(ds) == 0)
    big_hits += int(np.argmin(bs) == 0)
    dec_ranks.append(int(np.argsort(np.argsort(ds))[0]))  # 0 = best
    n += 1

acc_d = dec_hits / max(n, 1)
acc_b = big_hits / max(n, 1)
print(f"n={n}  decoder top-1={acc_d:.3f}  bigram top-1={acc_b:.3f}  "
      f"chance=0.250")
print(f"decoder mean gold rank={np.mean(dec_ranks):.2f} (0 best, 3 worst)")

# bootstrap CI over items
rng_np = np.random.RandomState(1)
vals = np.zeros(n)
idx = 0
for concept, ws, gv in pairs:
    cands = [ws] + perturb(ws)
    if len(cands) != 4:
        continue
    docs = [[w2i.get(w, 1) for w in c] for c in cands]
    vals[idx] = 1.0 if int(np.argmin([score_decoder(d, gv) for d in docs])) == 0 else 0.0
    idx += 1
boot = [vals[rng_np.randint(0, n, n)].mean() for _ in range(2000)]
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"decoder top-1 95% CI = [{lo:.3f}, {hi:.3f}]  "
      f"excludes_chance={lo > 0.25}")
print(f"B1 {'PASS' if (acc_d >= 0.50 and lo > 0.25) else 'FAIL'}; "
      f"B2 {'PASS' if acc_d > acc_b else 'FAIL'}")
